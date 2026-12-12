#include "tge/cpu/kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include <immintrin.h>

#include "tge/core/thread_pool.hpp"

namespace tge::cpu {
namespace {

// Transient Q8_K activation block. Same field order as ggml's block_q8_K
// (llama.cpp ggml/src/ggml-common.h at cd8427d); wdata only, never
// serialized, so no format-compat burden beyond this file.
struct Q8KBlock {
  float d = 0.0F;
  std::int8_t qs[256] = {};
  std::int16_t bsums[16] = {};
};
static_assert(sizeof(Q8KBlock) ==
              sizeof(float) + 256 + 16 * sizeof(std::int16_t));

// Q4_K super-block field order (d, dmin, 12 scale bytes, 128 nibble bytes).
struct Q4KBlock {
  std::uint16_t d_bits = 0;
  std::uint16_t dmin_bits = 0;
  std::uint8_t scales[12] = {};
  std::uint8_t qs[128] = {};
};
static_assert(sizeof(Q4KBlock) == 144);

// Q6_K super-block field order (128 low bytes, 64 high bytes, 16 int8
// scales, fp16 d).
struct Q6KBlock {
  std::uint8_t ql[128] = {};
  std::uint8_t qh[64] = {};
  std::int8_t scales[16] = {};
  std::uint16_t d_bits = 0;
};
static_assert(sizeof(Q6KBlock) == 210);

// Round-half-away-from-zero via the 2^23+2^22 mantissa trick (ggml
// nearest_int at cd8427d; valid for |fval| <= 2^22, far above any
// activation/scale ratio here).
inline int nearest_int(float fval) {
  float shifted = fval + 12582912.0F;
  int bits = 0;
  std::memcpy(&bits, &shifted, sizeof(bits));
  return (bits & 0x007FFFFF) - 0x00400000;
}

inline float first_max_q8k(const float* x, float& amax) {
  const __m256 signless = _mm256_set1_ps(-0.0F);
  const __m256 infinity =
      _mm256_set1_ps(std::numeric_limits<float>::infinity());
  const __m256i base_indices =
      _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  __m256 lane_abs = _mm256_setzero_ps();
  __m256i lane_indices = _mm256_setzero_si256();
  __m256 finite = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
  for (int j = 0; j < 256; j += 8) {
    const __m256 values = _mm256_loadu_ps(x + j);
    const __m256 absolute = _mm256_andnot_ps(signless, values);
    const __m256 greater = _mm256_cmp_ps(absolute, lane_abs, _CMP_GT_OQ);
    lane_abs = _mm256_max_ps(lane_abs, absolute);
    lane_indices = _mm256_blendv_epi8(
        lane_indices,
        _mm256_add_epi32(base_indices, _mm256_set1_epi32(j)),
        _mm256_castps_si256(greater));
    finite = _mm256_and_ps(
        finite, _mm256_cmp_ps(absolute, infinity, _CMP_LE_OQ));
  }
  if (_mm256_movemask_ps(finite) != 0xFF) {
    float max = 0.0F;
    amax = 0.0F;
    for (int j = 0; j < 256; ++j) {
      const float ax = std::fabs(x[j]);
      if (ax > amax) {
        amax = ax;
        max = x[j];
      }
    }
    return max;
  }
  alignas(32) float absolute_lanes[8];
  alignas(32) std::int32_t index_lanes[8];
  _mm256_store_ps(absolute_lanes, lane_abs);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(index_lanes), lane_indices);
  amax = 0.0F;
  int first = 256;
  for (int lane = 0; lane < 8; ++lane) {
    if (absolute_lanes[lane] > amax) {
      amax = absolute_lanes[lane];
      first = index_lanes[lane];
    } else if (absolute_lanes[lane] == amax && index_lanes[lane] < first) {
      first = index_lanes[lane];
    }
  }
  return first < 256 ? x[first] : 0.0F;
}

// Scalar per-row Q8_K activation quantizer. Semantics match llama.cpp
// quantize_row_q8_K_ref at cd8427d exactly (negated int8 quants via a
// negative iscale, bsums per 16, d = 1/iscale), including the zero-block
// path, whose block is cleared so bsums are deterministic even when d == 0
// kills their contribution anyway.
void quantize_row_q8k(const float* x, Q8KBlock* y, int count) {
  const int blocks = count / 256;
  for (int i = 0; i < blocks; ++i) {
    float amax = 0.0F;
    const float max = first_max_q8k(x, amax);
    if (amax == 0.0F) {
      // Value-init, not memset: the struct is non-trivial for the
      // -Wclass-memaccess gate (default member initializers), and the
      // static_assert above proves there is no padding to miss. Only the
      // zero block needs the clear: it skips the writes below, and bsums must
      // be deterministic even though d == 0 kills their contribution.
      y[i] = Q8KBlock{};
      x += 256;
      continue;
    }
    const float iscale = -127.0F / max;
    for (int j = 0; j < 256; ++j) {
      const int v = nearest_int(iscale * x[j]);
      y[i].qs[j] = static_cast<std::int8_t>(v < 127 ? v : 127);
    }
    for (int j = 0; j < 16; ++j) {
      int sum = 0;
      for (int k = 0; k < 16; ++k) {
        sum += y[i].qs[j * 16 + k];
      }
      y[i].bsums[j] = static_cast<std::int16_t>(sum);
    }
    y[i].d = 1.0F / iscale;
    x += 256;
  }
}

// Per-32 Q8 activation layout for the Q4_K decode path. One symmetric
// scale per 32-value chunk matches Q4_K's 6-bit per-32 weight scales;
// sums32 carries the activation sums its min term needs. Decode-only:
// the batch/prefill kernel keeps the per-256 Q8_K layout.
struct Q8K32Block {
  float d[8] = {};
  std::int8_t qs[256] = {};
  std::int16_t sums32[8] = {};
};
static_assert(sizeof(Q8K32Block) ==
              sizeof(float) * 8 + 256 + 8 * sizeof(std::int16_t));

void quantize_row_q8k32(const float* x, Q8K32Block* y, int count) {
  const int blocks = count / 256;
  for (int i = 0; i < blocks; ++i) {
    y[i] = Q8K32Block{};
    for (int g = 0; g < 8; ++g) {
      const float* chunk = x + g * 32;
      float amax = 0.0F;
      int first = 0;
      for (int j = 0; j < 32; ++j) {
        const float absolute = std::fabs(chunk[j]);
        if (absolute > amax) {
          amax = absolute;
          first = j;
        }
      }
      if (amax == 0.0F) {
        continue;
      }
      const float iscale = -127.0F / chunk[first];
      y[i].d[g] = 1.0F / iscale;
      std::int8_t* q = y[i].qs + g * 32;
      int sum32 = 0;
      for (int j = 0; j < 32; ++j) {
        const int v = nearest_int(iscale * chunk[j]);
        q[j] = static_cast<std::int8_t>(v < 127 ? v : 127);
        sum32 += q[j];
      }
      y[i].sums32[g] = static_cast<std::int16_t>(sum32);
    }
    x += 256;
  }
}

// Per-16 Q8 activation layout for the Q6_K decode path. Q6_K weights carry
// one 6-bit scale per 16 values, so a per-16 activation scale aligns the
// quantizer with the weight sub-block exactly. Decode-only.
struct Q8K16Block {
  float d[16] = {};
  std::int8_t qs[256] = {};
  std::int16_t sums16[16] = {};
};
static_assert(sizeof(Q8K16Block) ==
              sizeof(float) * 16 + 256 + 16 * sizeof(std::int16_t));

void quantize_row_q8k16(const float* x, Q8K16Block* y, int count) {
  const int blocks = count / 256;
  for (int i = 0; i < blocks; ++i) {
    y[i] = Q8K16Block{};
    for (int h = 0; h < 16; ++h) {
      const float* chunk = x + h * 16;
      float amax = 0.0F;
      int first = 0;
      for (int j = 0; j < 16; ++j) {
        const float absolute = std::fabs(chunk[j]);
        if (absolute > amax) {
          amax = absolute;
          first = j;
        }
      }
      if (amax == 0.0F) {
        continue;
      }
      const float iscale = -127.0F / chunk[first];
      y[i].d[h] = 1.0F / iscale;
      std::int8_t* q = y[i].qs + h * 16;
      int sum = 0;
      for (int j = 0; j < 16; ++j) {
        const int v = nearest_int(iscale * chunk[j]);
        q[j] = static_cast<std::int8_t>(v < 127 ? v : 127);
        sum += q[j];
      }
      y[i].sums16[h] = static_cast<std::int16_t>(sum);
    }
    x += 256;
  }
}

inline void unpack_q4k_scale_min(const std::uint8_t* scales, int index,
                                 std::uint8_t& sc, std::uint8_t& m) {
  if (index < 4) {
    sc = static_cast<std::uint8_t>(scales[index] & 63);
    m = static_cast<std::uint8_t>(scales[index + 4] & 63);
  } else {
    sc = static_cast<std::uint8_t>((scales[index + 4] & 0x0F) |
                                   (((scales[index - 4] >> 6) & 3) << 4));
    m = static_cast<std::uint8_t>((scales[index + 4] >> 4) |
                                  (((scales[index] >> 6) & 3) << 4));
  }
}

inline __m256i mm256_set_m128i(__m128i lo, __m128i hi) {
  return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

inline float hsum_float_8(__m256 value) {
  __m128 sum =
      _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
  sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
  sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
  return _mm_cvtss_f32(sum);
}

// Shuffle tables copied from ggml's get_scale_shuffle_k4 / get_scale_shuffle
// (arch/x86/quants.c at cd8427d): broadcast patterns for the K-quant scale
// bytes into 16-bit lanes.
inline __m256i k4_shuffle_mask(int i) {
  // Row i of ggml's get_scale_shuffle_k4 table (arch/x86/quants.c at
  // cd8427d) is 16x the byte pair (2i, 2i+1). This builds the mask
  // directly — it is the shuffle CONTROL, applied to the scales vector
  // below, never a scale value itself.
  const int lo = 2 * i;
  const int hi = 2 * i + 1;
  return _mm256_set1_epi16(static_cast<short>((hi << 8) | lo));
}

inline __m128i k_scale_shuffle(int i) {
  static const std::uint8_t table[128] = {
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
      2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
      4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
      6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
      8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
      10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
      12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
      14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15};
  return _mm_loadu_si128(reinterpret_cast<const __m128i*>(table) + i);
}

// Integer Q4_K x Q8_K dot, AVX2 path transcribed from
// ggml_vec_dot_q4_K_q8_K (arch/x86/quants.c at cd8427d): nibbles stay
// unsigned, two maddubs+madd per 64 weights, one float scale per
// 256-superblock, ±bias via precomputed bsums. The single hadd sits on
// the cold bias path; the hot loop is hadd-free.
float dot_q4k_q8k(const Q4KBlock* x, const Q8KBlock* y, int blocks) {
  static const std::uint32_t kmask1 = 0x3F3F3F3F;
  static const std::uint32_t kmask2 = 0x0F0F0F0F;
  static const std::uint32_t kmask3 = 0x03030303;

  const __m256i m4 = _mm256_set1_epi8(0x0F);
  __m256 acc = _mm256_setzero_ps();
  __m128 acc_m = _mm_setzero_ps();
  std::uint32_t utmp[4] = {};

  for (int i = 0; i < blocks; ++i) {
    const float d = y[i].d * half_to_float_fast(x[i].d_bits);
    const float dmin = -y[i].d * half_to_float_fast(x[i].dmin_bits);

    std::memcpy(utmp, x[i].scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const std::uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;

    const std::uint8_t* q4 = x[i].qs;
    const std::int8_t* q8 = y[i].qs;

    const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
        _mm_set_epi32(static_cast<int>(utmp[3]), static_cast<int>(utmp[2]),
                      static_cast<int>(utmp[1]), static_cast<int>(utmp[0])));

    const __m256i q8sums =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].bsums));
    const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                      _mm256_extracti128_si256(q8sums, 1));
    const __m128i prod = _mm_madd_epi16(
        _mm256_extracti128_si256(mins_and_scales, 1), q8s);
    acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

    const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
    const __m256i scales = mm256_set_m128i(sc128, sc128);

    __m256i sumi = _mm256_setzero_si256();
    for (int j = 0; j < 4; ++j) {
      const __m256i scale_l = _mm256_shuffle_epi8(scales, k4_shuffle_mask(2 * j));
      const __m256i scale_h =
          _mm256_shuffle_epi8(scales, k4_shuffle_mask(2 * j + 1));

      const __m256i q4bits =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
      q4 += 32;
      const __m256i q4l = _mm256_and_si256(q4bits, m4);
      const __m256i q4h =
          _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

      const __m256i q8l =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
      q8 += 32;
      __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
      p16l = _mm256_madd_epi16(scale_l, p16l);

      const __m256i q8h =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
      q8 += 32;
      __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
      p16h = _mm256_madd_epi16(scale_h, p16h);

      sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
    }

    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
  }

  acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
  acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
  return hsum_float_8(acc) + _mm_cvtss_f32(acc_m);
}

// Two activation rows against one Q4_K weight row. Every per-token op keeps the
// single-row sequence above (same shuffle masks, same maddubs/madd pair, same
// FMA order), so each output is bit-identical; the block's d/dmin decode, the
// six-bit scale unpack and the nibble loads are shared. Weight bytes dominate
// this kernel's traffic roughly 37:1 over activation bytes, so sharing one
// weight pass across two tokens is the point.
void dot_q4k_q8k_x2(const Q4KBlock* x, const Q8KBlock* y0, const Q8KBlock* y1,
                    int blocks, float& out0, float& out1) {
  static const std::uint32_t kmask1 = 0x3F3F3F3F;
  static const std::uint32_t kmask2 = 0x0F0F0F0F;
  static const std::uint32_t kmask3 = 0x03030303;

  const __m256i m4 = _mm256_set1_epi8(0x0F);
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m128 acc_m0 = _mm_setzero_ps();
  __m128 acc_m1 = _mm_setzero_ps();
  std::uint32_t utmp[4] = {};

  for (int i = 0; i < blocks; ++i) {
    const float d = y0[i].d * half_to_float_fast(x[i].d_bits);
    const float dmin = -y0[i].d * half_to_float_fast(x[i].dmin_bits);
    const float d1 = y1[i].d * half_to_float_fast(x[i].d_bits);
    const float dmin1 = -y1[i].d * half_to_float_fast(x[i].dmin_bits);

    std::memcpy(utmp, x[i].scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const std::uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;

    const std::uint8_t* q4 = x[i].qs;
    const std::int8_t* q8_0 = y0[i].qs;
    const std::int8_t* q8_1 = y1[i].qs;

    const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
        _mm_set_epi32(static_cast<int>(utmp[3]), static_cast<int>(utmp[2]),
                      static_cast<int>(utmp[1]), static_cast<int>(utmp[0])));
    const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);

    const __m256i q8sums0 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0[i].bsums));
    const __m128i q8s0 = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums0, 0),
                                        _mm256_extracti128_si256(q8sums0, 1));
    acc_m0 = _mm_fmadd_ps(_mm_set1_ps(dmin),
                          _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s0)), acc_m0);
    const __m256i q8sums1 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1[i].bsums));
    const __m128i q8s1 = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums1, 0),
                                        _mm256_extracti128_si256(q8sums1, 1));
    acc_m1 = _mm_fmadd_ps(_mm_set1_ps(dmin1),
                          _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s1)), acc_m1);

    const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
    const __m256i scales = mm256_set_m128i(sc128, sc128);

    __m256i sumi0 = _mm256_setzero_si256();
    __m256i sumi1 = _mm256_setzero_si256();
    for (int j = 0; j < 4; ++j) {
      const __m256i scale_l = _mm256_shuffle_epi8(scales, k4_shuffle_mask(2 * j));
      const __m256i scale_h =
          _mm256_shuffle_epi8(scales, k4_shuffle_mask(2 * j + 1));

      const __m256i q4bits =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
      q4 += 32;
      const __m256i q4l = _mm256_and_si256(q4bits, m4);
      const __m256i q4h =
          _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

      const __m256i q8l0 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_0));
      q8_0 += 32;
      __m256i p16l = _mm256_maddubs_epi16(q4l, q8l0);
      p16l = _mm256_madd_epi16(scale_l, p16l);
      const __m256i q8h0 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_0));
      q8_0 += 32;
      __m256i p16h = _mm256_maddubs_epi16(q4h, q8h0);
      p16h = _mm256_madd_epi16(scale_h, p16h);
      sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p16l, p16h));

      const __m256i q8l1 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_1));
      q8_1 += 32;
      __m256i p16l1 = _mm256_maddubs_epi16(q4l, q8l1);
      p16l1 = _mm256_madd_epi16(scale_l, p16l1);
      const __m256i q8h1 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_1));
      q8_1 += 32;
      __m256i p16h1 = _mm256_maddubs_epi16(q4h, q8h1);
      p16h1 = _mm256_madd_epi16(scale_h, p16h1);
      sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p16l1, p16h1));
    }

    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi0), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
  }

  acc_m0 = _mm_add_ps(acc_m0, _mm_movehl_ps(acc_m0, acc_m0));
  acc_m0 = _mm_add_ss(acc_m0, _mm_movehdup_ps(acc_m0));
  acc_m1 = _mm_add_ps(acc_m1, _mm_movehl_ps(acc_m1, acc_m1));
  acc_m1 = _mm_add_ss(acc_m1, _mm_movehdup_ps(acc_m1));
  out0 = hsum_float_8(acc0) + _mm_cvtss_f32(acc_m0);
  out1 = hsum_float_8(acc1) + _mm_cvtss_f32(acc_m1);
}

// Four activation rows against one Q4_K weight row. The weight block decode,
// nibble split and scale unpack happen once; each token's maddubs/madd order is
// the same as in the single and two-token dots, so all four outputs are
// bit-identical to four separate calls.
void dot_q4k_q8k_x4(const Q4KBlock* x, const Q8KBlock* y0, const Q8KBlock* y1,
                    const Q8KBlock* y2, const Q8KBlock* y3, int blocks,
                    float& out0, float& out1, float& out2, float& out3) {
  static const std::uint32_t kmask1 = 0x3F3F3F3F;
  static const std::uint32_t kmask2 = 0x0F0F0F0F;
  static const std::uint32_t kmask3 = 0x03030303;

  const __m256i m4 = _mm256_set1_epi8(0x0F);
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  __m128 acc_m0 = _mm_setzero_ps();
  __m128 acc_m1 = _mm_setzero_ps();
  __m128 acc_m2 = _mm_setzero_ps();
  __m128 acc_m3 = _mm_setzero_ps();
  std::uint32_t utmp[4] = {};

  for (int i = 0; i < blocks; ++i) {
    const float d0 = y0[i].d * half_to_float_fast(x[i].d_bits);
    const float d1 = y1[i].d * half_to_float_fast(x[i].d_bits);
    const float d2 = y2[i].d * half_to_float_fast(x[i].d_bits);
    const float d3 = y3[i].d * half_to_float_fast(x[i].d_bits);
    const float dmin0 = -y0[i].d * half_to_float_fast(x[i].dmin_bits);
    const float dmin1 = -y1[i].d * half_to_float_fast(x[i].dmin_bits);
    const float dmin2 = -y2[i].d * half_to_float_fast(x[i].dmin_bits);
    const float dmin3 = -y3[i].d * half_to_float_fast(x[i].dmin_bits);

    std::memcpy(utmp, x[i].scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const std::uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;

    const std::uint8_t* q4 = x[i].qs;
    const std::int8_t* q8_0 = y0[i].qs;
    const std::int8_t* q8_1 = y1[i].qs;
    const std::int8_t* q8_2 = y2[i].qs;
    const std::int8_t* q8_3 = y3[i].qs;

    const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
        _mm_set_epi32(static_cast<int>(utmp[3]), static_cast<int>(utmp[2]),
                      static_cast<int>(utmp[1]), static_cast<int>(utmp[0])));
    const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);

    const auto bias_term = [&](const Q8KBlock& y, float dmin, __m128& acc_m) {
      const __m256i q8sums =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.bsums));
      const __m128i q8s = _mm_hadd_epi16(
          _mm256_extracti128_si256(q8sums, 0),
          _mm256_extracti128_si256(q8sums, 1));
      acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin),
                           _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s)), acc_m);
    };
    bias_term(y0[i], dmin0, acc_m0);
    bias_term(y1[i], dmin1, acc_m1);
    bias_term(y2[i], dmin2, acc_m2);
    bias_term(y3[i], dmin3, acc_m3);

    const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
    const __m256i scales = mm256_set_m128i(sc128, sc128);

    __m256i sumi0 = _mm256_setzero_si256();
    __m256i sumi1 = _mm256_setzero_si256();
    __m256i sumi2 = _mm256_setzero_si256();
    __m256i sumi3 = _mm256_setzero_si256();

    const auto token_term = [&](const __m256i q4l, const __m256i q4h,
                                const __m256i scale_l, const __m256i scale_h,
                                const std::int8_t*& q8, __m256i& sumi) {
      const __m256i q8l =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
      q8 += 32;
      __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
      p16l = _mm256_madd_epi16(scale_l, p16l);
      const __m256i q8h =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
      q8 += 32;
      __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
      p16h = _mm256_madd_epi16(scale_h, p16h);
      sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
    };

    for (int j = 0; j < 4; ++j) {
      const __m256i scale_l = _mm256_shuffle_epi8(scales, k4_shuffle_mask(2 * j));
      const __m256i scale_h =
          _mm256_shuffle_epi8(scales, k4_shuffle_mask(2 * j + 1));

      const __m256i q4bits =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
      q4 += 32;
      const __m256i q4l = _mm256_and_si256(q4bits, m4);
      const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

      token_term(q4l, q4h, scale_l, scale_h, q8_0, sumi0);
      token_term(q4l, q4h, scale_l, scale_h, q8_1, sumi1);
      token_term(q4l, q4h, scale_l, scale_h, q8_2, sumi2);
      token_term(q4l, q4h, scale_l, scale_h, q8_3, sumi3);
    }

    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), _mm256_cvtepi32_ps(sumi2), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), _mm256_cvtepi32_ps(sumi3), acc3);
  }

  const auto finish = [](__m128 acc_m, __m256 acc) {
    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    return hsum_float_8(acc) + _mm_cvtss_f32(acc_m);
  };
  out0 = finish(acc_m0, acc0);
  out1 = finish(acc_m1, acc1);
  out2 = finish(acc_m2, acc2);
  out3 = finish(acc_m3, acc3);
}

// Integer Q6_K x Q8_K dot, AVX2 path transcribed from
// ggml_vec_dot_q6_K_q8_K (arch/x86/quants.c at cd8427d): the -32 offset
// is handled once per superblock via precomputed bsums
// (q8sclsub << 5); no horizontal reduction in the hot loop.
float dot_q6k_q8k(const Q6KBlock* x, const Q8KBlock* y, int blocks) {
  const __m256i m3 = _mm256_set1_epi8(3);
  const __m256i m15 = _mm256_set1_epi8(15);

  __m256 acc = _mm256_setzero_ps();

  for (int i = 0; i < blocks; ++i) {
    const float d = y[i].d * half_to_float_fast(x[i].d_bits);

    const std::uint8_t* q4 = x[i].ql;
    const std::uint8_t* qh = x[i].qh;
    const std::int8_t* q8 = y[i].qs;

    const __m256i q8sums =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].bsums));
    const __m128i scales =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].scales));
    const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
    const __m256i q8sclsub =
        _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

    __m256i sumi = _mm256_setzero_si256();
    int is = 0;
    for (int j = 0; j < 2; ++j) {
      const __m256i q4bits1 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
      q4 += 32;
      const __m256i q4bits2 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
      q4 += 32;
      const __m256i q4bitsH =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
      qh += 32;

      const __m256i q4h_0 =
          _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
      const __m256i q4h_1 = _mm256_slli_epi16(
          _mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
      const __m256i q4h_2 =
          _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
      const __m256i q4h_3 = _mm256_srli_epi16(
          _mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);

      const __m256i q4_0 =
          _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
      const __m256i q4_1 =
          _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
      const __m256i q4_2 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
      const __m256i q4_3 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

      const __m256i q8_0 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
      q8 += 32;
      const __m256i q8_1 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
      q8 += 32;
      const __m256i q8_2 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
      q8 += 32;
      const __m256i q8_3 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8));
      q8 += 32;

      __m256i p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
      __m256i p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
      __m256i p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
      __m256i p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

      const __m128i scale_0 = _mm_shuffle_epi8(scales, k_scale_shuffle(is));
      const __m128i scale_1 = _mm_shuffle_epi8(scales, k_scale_shuffle(is + 1));
      const __m128i scale_2 = _mm_shuffle_epi8(scales, k_scale_shuffle(is + 2));
      const __m128i scale_3 = _mm_shuffle_epi8(scales, k_scale_shuffle(is + 3));
      is += 4;

      p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
      p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
      p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
      p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

      sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
      sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
    }

    sumi = _mm256_sub_epi32(sumi, q8sclsub);
    acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi),
                          acc);
  }

  return hsum_float_8(acc);
}

// Per-32 Q4_K x Q8 dot: each 32-value chunk carries its own activation
// scale, so the weight's per-32 scale/min pair stays matched end to end.
float dot_q4k_q8k32(const Q4KBlock* x, const Q8K32Block* y, int blocks) {
  const __m256i m4 = _mm256_set1_epi8(0x0F);
  const __m256i ones = _mm256_set1_epi16(1);
  __m256 acc = _mm256_setzero_ps();
  float min_term = 0.0F;

  for (int i = 0; i < blocks; ++i) {
    const float dw = half_to_float_fast(x[i].d_bits);
    const float dminw = half_to_float_fast(x[i].dmin_bits);
    const std::uint8_t* q4 = x[i].qs;
    const std::int8_t* q8 = y[i].qs;

    for (int g = 0; g < 8; ++g) {
      std::uint8_t sc = 0;
      std::uint8_t mn = 0;
      unpack_q4k_scale_min(x[i].scales, g, sc, mn);

      const __m256i q4bits = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(q4 + (g / 2) * 32));
      const __m256i nibbles =
          (g & 1) != 0
              ? _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4)
              : _mm256_and_si256(q4bits, m4);
      const __m256i q8v = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(q8 + g * 32));

      const __m256i p16 = _mm256_maddubs_epi16(nibbles, q8v);
      const __m256i p32 = _mm256_madd_epi16(ones, p16);
      acc = _mm256_fmadd_ps(
          _mm256_cvtepi32_ps(p32),
          _mm256_set1_ps(y[i].d[g] * dw * static_cast<float>(sc)), acc);
      min_term += y[i].d[g] * dminw * static_cast<float>(mn) *
                  static_cast<float>(y[i].sums32[g]);
    }
  }

  return hsum_float_8(acc) - min_term;
}

// Per-16 Q6_K x Q8 dot: the decode and weight-scale shuffle match the
// per-256 Q8_K entry, but each 16-value half carries its own activation
// scale, matching Q6_K's per-16 weight scales exactly.
float dot_q6k_q8k16(const Q6KBlock* x, const Q8K16Block* y, int blocks) {
  const __m256i m3 = _mm256_set1_epi8(3);
  const __m256i m15 = _mm256_set1_epi8(15);
  const __m256i m12 = _mm256_set1_epi8(12);
  const __m256i m48 = _mm256_set1_epi8(48);
  const __m256i mneg64 = _mm256_set1_epi8(-64);

  __m256 acc = _mm256_setzero_ps();
  float offset = 0.0F;

  for (int i = 0; i < blocks; ++i) {
    const float dw = half_to_float_fast(x[i].d_bits);
    const std::uint8_t* q4 = x[i].ql;
    const std::uint8_t* qh = x[i].qh;
    const std::int8_t* q8 = y[i].qs;
    const __m128i scales =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].scales));

    int g = 0;
    for (int j = 0; j < 2; ++j) {
      const __m256i q4bits1 = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(q4));
      q4 += 32;
      const __m256i q4bits2 = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(q4));
      q4 += 32;
      const __m256i q4bitsH = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(qh));
      qh += 32;

      const __m256i q4h_0 =
          _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
      const __m256i q4h_1 =
          _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2);
      const __m256i q4h_2 = _mm256_and_si256(q4bitsH, m48);
      const __m256i q4h_3 =
          _mm256_srli_epi16(_mm256_and_si256(q4bitsH, mneg64), 2);

      const __m256i q4_0 =
          _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
      const __m256i q4_1 =
          _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
      const __m256i q4_2 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
      const __m256i q4_3 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);
      const __m256i q4v[4] = {q4_0, q4_1, q4_2, q4_3};
      for (int k = 0; k < 4; ++k, ++g) {
        const __m256i q8v = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(q8 + k * 32));
        const __m256i p16 = _mm256_maddubs_epi16(q4v[k], q8v);
        const __m128i scale = _mm_shuffle_epi8(scales, k_scale_shuffle(g));
        const __m256i p32 =
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale), p16);
        const float d_lo = y[i].d[2 * g] * dw;
        const float d_hi = y[i].d[2 * g + 1] * dw;
        const __m256 dvec = _mm256_insertf128_ps(
            _mm256_castps128_ps256(_mm_set1_ps(d_lo)),
            _mm_set1_ps(d_hi), 1);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), dvec, acc);
        offset += 32.0F * dw *
                  (static_cast<float>(x[i].scales[2 * g]) * y[i].d[2 * g] *
                       static_cast<float>(y[i].sums16[2 * g]) +
                   static_cast<float>(x[i].scales[2 * g + 1]) *
                       y[i].d[2 * g + 1] *
                       static_cast<float>(y[i].sums16[2 * g + 1]));
      }
      q8 += 128;
    }
  }

  return hsum_float_8(acc) - offset;
}

// Two activation rows against one Q6_K weight row. Same per-token op order as
// dot_q6k_q8k, so each output is bit-identical; the ql/qh loads, the six-bit
// decode and the 16 scale shuffles are shared, as are the two float constants
// constants.
void dot_q6k_q8k_x2(const Q6KBlock* x, const Q8KBlock* y0, const Q8KBlock* y1,
                    int blocks, float& out0, float& out1) {
  const __m256i m3 = _mm256_set1_epi8(3);
  const __m256i m15 = _mm256_set1_epi8(15);
  const __m256i m12 = _mm256_set1_epi8(12);
  const __m256i m48 = _mm256_set1_epi8(48);
  const __m256i mneg64 = _mm256_set1_epi8(-64);

  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();

  for (int i = 0; i < blocks; ++i) {
    const float d_weight = half_to_float_fast(x[i].d_bits);
    const float d0 = y0[i].d * d_weight;
    const float d1 = y1[i].d * d_weight;

    const std::uint8_t* q4 = x[i].ql;
    const std::uint8_t* qh = x[i].qh;
    const std::int8_t* q8_0 = y0[i].qs;
    const std::int8_t* q8_1 = y1[i].qs;

    const __m128i scales =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].scales));
    const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
    const __m256i q8sums0 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0[i].bsums));
    const __m256i q8sclsub0 =
        _mm256_slli_epi32(_mm256_madd_epi16(q8sums0, scales_16), 5);
    const __m256i q8sums1 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1[i].bsums));
    const __m256i q8sclsub1 =
        _mm256_slli_epi32(_mm256_madd_epi16(q8sums1, scales_16), 5);

    __m256i sumi0 = _mm256_setzero_si256();
    __m256i sumi1 = _mm256_setzero_si256();
    int is = 0;
    for (int j = 0; j < 2; ++j) {
      const __m256i q4bits1 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
      q4 += 32;
      const __m256i q4bits2 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
      q4 += 32;
      const __m256i q4bitsH =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
      qh += 32;

      const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
      const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2);
      const __m256i q4h_2 = _mm256_and_si256(q4bitsH, m48);
      const __m256i q4h_3 =
          _mm256_srli_epi16(_mm256_and_si256(q4bitsH, mneg64), 2);

      const __m256i q4_0 =
          _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
      const __m256i q4_1 =
          _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
      const __m256i q4_2 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
      const __m256i q4_3 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

      const __m128i scale_0 = _mm_shuffle_epi8(scales, k_scale_shuffle(is));
      const __m128i scale_1 = _mm_shuffle_epi8(scales, k_scale_shuffle(is + 1));
      const __m128i scale_2 = _mm_shuffle_epi8(scales, k_scale_shuffle(is + 2));
      const __m128i scale_3 = _mm_shuffle_epi8(scales, k_scale_shuffle(is + 3));
      const __m256i scale_16_0 = _mm256_cvtepi8_epi16(scale_0);
      const __m256i scale_16_1 = _mm256_cvtepi8_epi16(scale_1);
      const __m256i scale_16_2 = _mm256_cvtepi8_epi16(scale_2);
      const __m256i scale_16_3 = _mm256_cvtepi8_epi16(scale_3);
      is += 4;

      {
        const __m256i a0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_0));
        const __m256i a1 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_0 + 32));
        const __m256i a2 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_0 + 64));
        const __m256i a3 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_0 + 96));
        q8_0 += 128;
        __m256i p16_0 = _mm256_maddubs_epi16(q4_0, a0);
        __m256i p16_1 = _mm256_maddubs_epi16(q4_1, a1);
        __m256i p16_2 = _mm256_maddubs_epi16(q4_2, a2);
        __m256i p16_3 = _mm256_maddubs_epi16(q4_3, a3);
        p16_0 = _mm256_madd_epi16(scale_16_0, p16_0);
        p16_1 = _mm256_madd_epi16(scale_16_1, p16_1);
        p16_2 = _mm256_madd_epi16(scale_16_2, p16_2);
        p16_3 = _mm256_madd_epi16(scale_16_3, p16_3);
        sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p16_0, p16_1));
        sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p16_2, p16_3));
      }
      {
        const __m256i a0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_1));
        const __m256i a1 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_1 + 32));
        const __m256i a2 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_1 + 64));
        const __m256i a3 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_1 + 96));
        q8_1 += 128;
        __m256i p16_0 = _mm256_maddubs_epi16(q4_0, a0);
        __m256i p16_1 = _mm256_maddubs_epi16(q4_1, a1);
        __m256i p16_2 = _mm256_maddubs_epi16(q4_2, a2);
        __m256i p16_3 = _mm256_maddubs_epi16(q4_3, a3);
        p16_0 = _mm256_madd_epi16(scale_16_0, p16_0);
        p16_1 = _mm256_madd_epi16(scale_16_1, p16_1);
        p16_2 = _mm256_madd_epi16(scale_16_2, p16_2);
        p16_3 = _mm256_madd_epi16(scale_16_3, p16_3);
        sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p16_0, p16_1));
        sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p16_2, p16_3));
      }
    }

    sumi0 = _mm256_sub_epi32(sumi0, q8sclsub0);
    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
    sumi1 = _mm256_sub_epi32(sumi1, q8sclsub1);
    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
  }

  out0 = hsum_float_8(acc0);
  out1 = hsum_float_8(acc1);
}

void dot_q6k_q8k_x4(const Q6KBlock* x, const Q8KBlock* y0, const Q8KBlock* y1,
                    const Q8KBlock* y2, const Q8KBlock* y3, int blocks,
                    float& out0, float& out1, float& out2, float& out3) {
  const __m256i m3 = _mm256_set1_epi8(3);
  const __m256i m15 = _mm256_set1_epi8(15);
  const __m256i m12 = _mm256_set1_epi8(12);
  const __m256i m48 = _mm256_set1_epi8(48);
  const __m256i mneg64 = _mm256_set1_epi8(-64);

  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();

  for (int i = 0; i < blocks; ++i) {
    const float d_weight = half_to_float_fast(x[i].d_bits);
    const float d0 = y0[i].d * d_weight;
    const float d1 = y1[i].d * d_weight;
    const float d2 = y2[i].d * d_weight;
    const float d3 = y3[i].d * d_weight;

    const std::uint8_t* q4 = x[i].ql;
    const std::uint8_t* qh = x[i].qh;
    const std::int8_t* q8_0 = y0[i].qs;
    const std::int8_t* q8_1 = y1[i].qs;
    const std::int8_t* q8_2 = y2[i].qs;
    const std::int8_t* q8_3 = y3[i].qs;

    const __m128i scales =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].scales));
    const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
    const __m256i q8sums0 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y0[i].bsums));
    const __m256i q8sclsub0 =
        _mm256_slli_epi32(_mm256_madd_epi16(q8sums0, scales_16), 5);
    const __m256i q8sums1 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y1[i].bsums));
    const __m256i q8sclsub1 =
        _mm256_slli_epi32(_mm256_madd_epi16(q8sums1, scales_16), 5);
    const __m256i q8sums2 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y2[i].bsums));
    const __m256i q8sclsub2 =
        _mm256_slli_epi32(_mm256_madd_epi16(q8sums2, scales_16), 5);
    const __m256i q8sums3 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y3[i].bsums));
    const __m256i q8sclsub3 =
        _mm256_slli_epi32(_mm256_madd_epi16(q8sums3, scales_16), 5);

    __m256i sumi0 = _mm256_setzero_si256();
    __m256i sumi1 = _mm256_setzero_si256();
    __m256i sumi2 = _mm256_setzero_si256();
    __m256i sumi3 = _mm256_setzero_si256();
    int is = 0;
    for (int j = 0; j < 2; ++j) {
      const __m256i q4bits1 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
      q4 += 32;
      const __m256i q4bits2 =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4));
      q4 += 32;
      const __m256i q4bitsH =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
      qh += 32;

      const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
      const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2);
      const __m256i q4h_2 = _mm256_and_si256(q4bitsH, m48);
      const __m256i q4h_3 =
          _mm256_srli_epi16(_mm256_and_si256(q4bitsH, mneg64), 2);

      const __m256i q4_0 =
          _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
      const __m256i q4_1 =
          _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
      const __m256i q4_2 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
      const __m256i q4_3 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

      const __m128i scale_0 = _mm_shuffle_epi8(scales, k_scale_shuffle(is));
      const __m128i scale_1 = _mm_shuffle_epi8(scales, k_scale_shuffle(is + 1));
      const __m128i scale_2 = _mm_shuffle_epi8(scales, k_scale_shuffle(is + 2));
      const __m128i scale_3 = _mm_shuffle_epi8(scales, k_scale_shuffle(is + 3));
      const __m256i scale_16_0 = _mm256_cvtepi8_epi16(scale_0);
      const __m256i scale_16_1 = _mm256_cvtepi8_epi16(scale_1);
      const __m256i scale_16_2 = _mm256_cvtepi8_epi16(scale_2);
      const __m256i scale_16_3 = _mm256_cvtepi8_epi16(scale_3);
      is += 4;

      {
        const __m256i a0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_0));
        const __m256i a1 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_0 + 32));
        const __m256i a2 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_0 + 64));
        const __m256i a3 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_0 + 96));
        q8_0 += 128;
        __m256i p16_0 = _mm256_maddubs_epi16(q4_0, a0);
        __m256i p16_1 = _mm256_maddubs_epi16(q4_1, a1);
        __m256i p16_2 = _mm256_maddubs_epi16(q4_2, a2);
        __m256i p16_3 = _mm256_maddubs_epi16(q4_3, a3);
        p16_0 = _mm256_madd_epi16(scale_16_0, p16_0);
        p16_1 = _mm256_madd_epi16(scale_16_1, p16_1);
        p16_2 = _mm256_madd_epi16(scale_16_2, p16_2);
        p16_3 = _mm256_madd_epi16(scale_16_3, p16_3);
        sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p16_0, p16_1));
        sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p16_2, p16_3));
      }
      {
        const __m256i a0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_1));
        const __m256i a1 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_1 + 32));
        const __m256i a2 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_1 + 64));
        const __m256i a3 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_1 + 96));
        q8_1 += 128;
        __m256i p16_0 = _mm256_maddubs_epi16(q4_0, a0);
        __m256i p16_1 = _mm256_maddubs_epi16(q4_1, a1);
        __m256i p16_2 = _mm256_maddubs_epi16(q4_2, a2);
        __m256i p16_3 = _mm256_maddubs_epi16(q4_3, a3);
        p16_0 = _mm256_madd_epi16(scale_16_0, p16_0);
        p16_1 = _mm256_madd_epi16(scale_16_1, p16_1);
        p16_2 = _mm256_madd_epi16(scale_16_2, p16_2);
        p16_3 = _mm256_madd_epi16(scale_16_3, p16_3);
        sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p16_0, p16_1));
        sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p16_2, p16_3));
      }
      {
        const __m256i a0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_2));
        const __m256i a1 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_2 + 32));
        const __m256i a2 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_2 + 64));
        const __m256i a3 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_2 + 96));
        q8_2 += 128;
        __m256i p16_0 = _mm256_maddubs_epi16(q4_0, a0);
        __m256i p16_1 = _mm256_maddubs_epi16(q4_1, a1);
        __m256i p16_2 = _mm256_maddubs_epi16(q4_2, a2);
        __m256i p16_3 = _mm256_maddubs_epi16(q4_3, a3);
        p16_0 = _mm256_madd_epi16(scale_16_0, p16_0);
        p16_1 = _mm256_madd_epi16(scale_16_1, p16_1);
        p16_2 = _mm256_madd_epi16(scale_16_2, p16_2);
        p16_3 = _mm256_madd_epi16(scale_16_3, p16_3);
        sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(p16_0, p16_1));
        sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(p16_2, p16_3));
      }
      {
        const __m256i a0 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_3));
        const __m256i a1 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_3 + 32));
        const __m256i a2 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_3 + 64));
        const __m256i a3 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_3 + 96));
        q8_3 += 128;
        __m256i p16_0 = _mm256_maddubs_epi16(q4_0, a0);
        __m256i p16_1 = _mm256_maddubs_epi16(q4_1, a1);
        __m256i p16_2 = _mm256_maddubs_epi16(q4_2, a2);
        __m256i p16_3 = _mm256_maddubs_epi16(q4_3, a3);
        p16_0 = _mm256_madd_epi16(scale_16_0, p16_0);
        p16_1 = _mm256_madd_epi16(scale_16_1, p16_1);
        p16_2 = _mm256_madd_epi16(scale_16_2, p16_2);
        p16_3 = _mm256_madd_epi16(scale_16_3, p16_3);
        sumi3 = _mm256_add_epi32(sumi3, _mm256_add_epi32(p16_0, p16_1));
        sumi3 = _mm256_add_epi32(sumi3, _mm256_add_epi32(p16_2, p16_3));
      }
    }

    sumi0 = _mm256_sub_epi32(sumi0, q8sclsub0);
    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
    sumi1 = _mm256_sub_epi32(sumi1, q8sclsub1);
    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
    sumi2 = _mm256_sub_epi32(sumi2, q8sclsub2);
    acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), _mm256_cvtepi32_ps(sumi2), acc2);
    sumi3 = _mm256_sub_epi32(sumi3, q8sclsub3);
    acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), _mm256_cvtepi32_ps(sumi3), acc3);
  }

  out0 = hsum_float_8(acc0);
  out1 = hsum_float_8(acc1);
  out2 = hsum_float_8(acc2);
  out3 = hsum_float_8(acc3);
}

}  // namespace

// Integer Q4_K/Q6_K x Q8_K batch prototype behind
// `bench batch --kernel kq8` (see measurement-log §57). Same banding and
// worker discipline as gemv_dequant_batch_avx2, but each token row is
// quantized to Q8_K once per call (scalar, matching upstream cost) and
// every (row, token) dot runs the integer maddubs path above. tokens == 1
// takes the integer path too — unlike the float batch kernel — so the x1
// guard compares paths, not identical loops.
void gemv_dequant_batch_kq8_avx2(const DequantBatchArgs& args,
                                 const GemvConfig& config) {
  if (args.rows <= 0 || args.cols <= 0 || args.tokens <= 0) {
    return;
  }
  if (args.data == nullptr || args.input == nullptr || args.out == nullptr) {
    throw std::invalid_argument("gemv_dequant_batch_kq8: null data/input/out");
  }
  if ((args.kind != QuantKind::Q4_K && args.kind != QuantKind::Q6_K) ||
      args.cols % 256 != 0) {
    gemv_dequant_batch_avx2(args, config);
    return;
  }

  const std::size_t row_bytes = quant_row_bytes(args.kind, args.cols);
  const int rows = args.rows;
  const int cols = args.cols;
  const int tokens = args.tokens;
  const int blocks = cols / 256;

  // Activation quant is per token row and independent of the weight rows,
  // so it runs once per call, shared read-only across bands. At 64x8192
  // this is ~600 KB: L3-resident, amortized over every weight row. The
  // scratch is thread-local for the same reason as the single-row entry
  // below: a fresh vector per matvec paid a heap round trip and a
  // value-initialised the whole buffer before the quantizer overwrote it.
  thread_local std::vector<Q8KBlock> quantized;
  const std::size_t quantized_blocks =
      static_cast<std::size_t>(tokens) * static_cast<std::size_t>(blocks);
  if (quantized.size() < quantized_blocks) {
    quantized.resize(quantized_blocks);
  }
  for (int token = 0; token < tokens; ++token) {
    quantize_row_q8k(
        args.input + static_cast<std::size_t>(token) * cols,
        quantized.data() + static_cast<std::size_t>(token) * blocks, cols);
  }
  // The bands run on pool threads, where the thread_local name would resolve
  // to a worker's own empty scratch; hand them the filled buffer's pointer.
  const Q8KBlock* quantized_rows = quantized.data();

  const int threads = resolve_thread_count(config.threads);
  core::ThreadPool& pool =
      config.pool != nullptr ? *config.pool : core::acquire_pool(threads);

  int band_rows = rows / (threads * 4);
  if (band_rows < 1) {
    band_rows = 1;
  }
  const int bands = (rows + band_rows - 1) / band_rows;
  const bool is_q4k = args.kind == QuantKind::Q4_K;

  pool.parallel_for(bands, 1, [&](int band) {
    const int begin = band * band_rows;
    const int end = std::min(rows, begin + band_rows);
    const std::uint8_t* row =
        args.data + static_cast<std::size_t>(begin) * row_bytes;

    for (int index = begin; index < end; ++index) {
      for (int token = 0; token < tokens; ++token) {
        const Q8KBlock* q8 =
            quantized_rows + static_cast<std::size_t>(token) * blocks;
        const float dot =
            is_q4k
                ? dot_q4k_q8k(reinterpret_cast<const Q4KBlock*>(row), q8,
                              blocks)
                : dot_q6k_q8k(reinterpret_cast<const Q6KBlock*>(row), q8,
                              blocks);
        args.out[static_cast<std::size_t>(token) * rows + index] = dot;
      }
      row += row_bytes;
    }
  });
}

// Single-row integer Q4_K/Q6_K x Q8_K decode prototype behind
// `bench batch --kernel kq8d` (see measurement-log §58). Same dots and
// scalar quantizer as the batch entry above, but decode-appropriate
// scaffolding: the activation row is quantized once into a thread-local
// scratch buffer (never heap-allocated per call — see q8_batch_vnni.cpp
// on why per-matvec allocation showed up), and output is written
// directly with no token loop. Contract is tokens == 1; anything else
// falls back to the batch entry, non-K-quants to the float path.
void gemv_dequant_kq8_row_avx2(const DequantBatchArgs& args,
                               const GemvConfig& config) {
  if (args.rows <= 0 || args.cols <= 0 || args.tokens <= 0) {
    return;
  }
  if (args.data == nullptr || args.input == nullptr || args.out == nullptr) {
    throw std::invalid_argument("gemv_dequant_kq8_row: null data/input/out");
  }
  if (args.tokens != 1 ||
      (args.kind != QuantKind::Q4_K && args.kind != QuantKind::Q6_K) ||
      args.cols % 256 != 0) {
    if (args.tokens == 1 && (args.kind == QuantKind::Q4_K ||
                             args.kind == QuantKind::Q6_K) &&
        args.cols % 256 != 0) {
      gemv_dequant_batch_avx2(args, config);
    } else {
      gemv_dequant_batch_kq8_avx2(args, config);
    }
    return;
  }

  const std::size_t row_bytes = quant_row_bytes(args.kind, args.cols);
  const int rows = args.rows;
  const int cols = args.cols;
  const int blocks = cols / 256;

  // Per-32 Q8 activation layout for Q4_K decode rows and per-16 for Q6_K,
  // whose weight sub-blocks carry one scale per 16 values. The scratch is a
  // plain call-local buffer: parallel_for joins before returning, so it
  // outlives every worker read. A reused thread_local buffer passed to the
  // pool corrupted the heap under four concurrent 1.5B sessions (wave 174).
  const bool is_q4k = args.kind == QuantKind::Q4_K;
  std::vector<Q8K32Block> quantized32;
  std::vector<Q8K16Block> quantized16;
  const Q8K32Block* q8_32 = nullptr;
  const Q8K16Block* q8_16 = nullptr;
  if (is_q4k) {
    if (quantized32.size() < static_cast<std::size_t>(blocks)) {
      quantized32.resize(static_cast<std::size_t>(blocks));
    }
    quantize_row_q8k32(args.input, quantized32.data(), cols);
    q8_32 = quantized32.data();
  } else {
    if (quantized16.size() < static_cast<std::size_t>(blocks)) {
      quantized16.resize(static_cast<std::size_t>(blocks));
    }
    quantize_row_q8k16(args.input, quantized16.data(), cols);
    q8_16 = quantized16.data();
  }

  const int threads = resolve_thread_count(config.threads);
  core::ThreadPool& pool =
      config.pool != nullptr ? *config.pool : core::acquire_pool(threads);

  int band_rows = rows / (threads * 4);
  if (band_rows < 1) {
    band_rows = 1;
  }
  const int bands = (rows + band_rows - 1) / band_rows;

  pool.parallel_for(bands, 1, [&](int band) {
    const int begin = band * band_rows;
    const int end = std::min(rows, begin + band_rows);
    const std::uint8_t* row =
        args.data + static_cast<std::size_t>(begin) * row_bytes;

    for (int index = begin; index < end; ++index) {
      args.out[index] =
          is_q4k ? dot_q4k_q8k32(reinterpret_cast<const Q4KBlock*>(row), q8_32,
                                 blocks)
                 : dot_q6k_q8k16(reinterpret_cast<const Q6KBlock*>(row), q8_16,
                                 blocks);
      row += row_bytes;
    }
  });
}

// Grouped single-row decode: one fork-join and one activation quantize for
// several same-input matrices. Task list mirrors gemv_q8_0_group_avx2 (stack
// array, heap fallback); each row runs the exact gemv_dequant_kq8_row_avx2
// dot, so outputs are bit-identical to per-matrix calls.
void gemv_dequant_kq8_row_grouped_avx2(const DequantBatchArgs* args,
                                       std::size_t count,
                                       const GemvConfig& config) {
  if (count == 0) {
    return;
  }
  if (args == nullptr) {
    throw std::invalid_argument("gemv_dequant_kq8_row_grouped: null arguments");
  }
  const float* input = nullptr;
  int blocks = 0;
  for (std::size_t group = 0; group < count; ++group) {
    const DequantBatchArgs& item = args[group];
    if (item.rows <= 0 || item.cols <= 0) {
      continue;
    }
    if (item.kind != QuantKind::Q4_K && item.kind != QuantKind::Q6_K) {
      throw std::invalid_argument(
          "gemv_dequant_kq8_row_grouped: kind needs Q4_K/Q6_K");
    }
    if (item.tokens != 1) {
      throw std::invalid_argument("gemv_dequant_kq8_row_grouped: tokens != 1");
    }
    if (item.data == nullptr || item.out == nullptr) {
      throw std::invalid_argument(
          "gemv_dequant_kq8_row_grouped: null data/out");
    }
    if (input == nullptr) {
      input = item.input;
      blocks = item.cols / 256;
    } else if (item.input != input || item.cols / 256 != blocks) {
      throw std::invalid_argument(
          "gemv_dequant_kq8_row_grouped: groups must share one input");
    }
  }
  if (input == nullptr) {
    return;
  }

  const int threads = resolve_thread_count(config.threads);
  core::ThreadPool& pool =
      config.pool != nullptr ? *config.pool : core::acquire_pool(threads);

  // One quantize per layout for the whole group; every dot below reads the
  // same scratch the per-matrix entry would have built. A mixed group pays
  // both quantizers only when both kinds are present.
  bool need_q4k = false;
  bool need_q6k = false;
  for (std::size_t group = 0; group < count; ++group) {
    const DequantBatchArgs& item = args[group];
    if (item.rows <= 0 || item.cols <= 0) {
      continue;
    }
    if (item.kind == QuantKind::Q4_K) {
      need_q4k = true;
    } else {
      need_q6k = true;
    }
  }
  std::vector<Q8K32Block> quantized32;
  std::vector<Q8K16Block> quantized16;
  const Q8K32Block* q8_32 = nullptr;
  const Q8K16Block* q8_16 = nullptr;
  if (need_q4k) {
    if (quantized32.size() < static_cast<std::size_t>(blocks)) {
      quantized32.resize(static_cast<std::size_t>(blocks));
    }
    quantize_row_q8k32(input, quantized32.data(), blocks * 256);
    q8_32 = quantized32.data();
  }
  if (need_q6k) {
    if (quantized16.size() < static_cast<std::size_t>(blocks)) {
      quantized16.resize(static_cast<std::size_t>(blocks));
    }
    quantize_row_q8k16(input, quantized16.data(), blocks * 256);
    q8_16 = quantized16.data();
  }

  struct Task {
    const std::uint8_t* row;
    float* out;
    std::size_t row_bytes;
    int rows;
    QuantKind kind;
  };
  constexpr std::size_t kStackTasks = 512;
  std::array<Task, kStackTasks> stack_tasks;
  std::vector<Task> heap_tasks;
  bool use_stack = true;
  std::size_t task_count = 0;
  auto append_task = [&](const Task& task) {
    if (use_stack && task_count < kStackTasks) {
      stack_tasks[task_count] = task;
      ++task_count;
      return;
    }
    if (use_stack) {
      heap_tasks.assign(stack_tasks.begin(),
                        stack_tasks.begin() +
                            static_cast<std::ptrdiff_t>(task_count));
      use_stack = false;
    }
    heap_tasks.push_back(task);
    ++task_count;
  };

  for (std::size_t group = 0; group < count; ++group) {
    const DequantBatchArgs& item = args[group];
    if (item.rows <= 0 || item.cols <= 0) {
      continue;
    }
    const int rows = item.rows;
    int band_rows = rows / (threads * 4);
    if (band_rows < 1) {
      band_rows = 1;
    }
    const std::size_t row_bytes = quant_row_bytes(item.kind, item.cols);
    const std::uint8_t* row = item.data;
    for (int begin = 0; begin < rows; begin += band_rows) {
      const int end = std::min(rows, begin + band_rows);
      const int span = end - begin;
      append_task(Task{row, item.out + begin, row_bytes, span, item.kind});
      row += static_cast<std::size_t>(span) * row_bytes;
    }
  }
  if (task_count == 0) {
    return;
  }

  const Task* tasks = stack_tasks.data();
  if (!use_stack) {
    tasks = heap_tasks.data();
  }
  pool.parallel_for(static_cast<int>(task_count), 1, [&](int task) {
    const Task& t = tasks[task];
    const std::uint8_t* row = t.row;
    const int band_rows = t.rows;
    if (t.kind == QuantKind::Q4_K) {
      for (int r = 0; r < band_rows; ++r) {
        t.out[r] = dot_q4k_q8k32(
            reinterpret_cast<const Q4KBlock*>(row), q8_32, blocks);
        row += t.row_bytes;
      }
    } else {
      for (int r = 0; r < band_rows; ++r) {
        t.out[r] = dot_q6k_q8k16(
            reinterpret_cast<const Q6KBlock*>(row), q8_16, blocks);
        row += t.row_bytes;
      }
    }
  });
}

// One band of the x2 prefill: rows [begin, end) of one matrix against all
// tokens, written to out[token][row]. Shared by the single-matrix and grouped
// entries so both run byte-identical loops.
void run_x2_band(const DequantBatchArgs& args, int begin, int end,
                 const Q8KBlock* quantized_rows, int tokens, int blocks,
                 bool is_q4k);

// Two-token variant of the integer prefill kernel: same math and same
// partitioning, but each weight row's block decode and nibble loads are shared
// by an activation pair (dot_q4k_q8k_x2 and dot_q6k_q8k_x2). The tail token of
// an odd count uses the single-token dot.
void gemv_dequant_batch_kq8_x2_avx2(const DequantBatchArgs& args,
                                    const GemvConfig& config) {
  if (args.rows <= 0 || args.cols <= 0 || args.tokens <= 0) {
    return;
  }
  if (args.kind != QuantKind::Q4_K && args.kind != QuantKind::Q6_K) {
    gemv_dequant_batch_kq8_avx2(args, config);
    return;
  }

  const int rows = args.rows;
  const int cols = args.cols;
  const int tokens = args.tokens;
  const int blocks = cols / 256;
  const bool is_q4k = args.kind == QuantKind::Q4_K;

  thread_local std::vector<Q8KBlock> quantized;
  const std::size_t quantized_blocks =
      static_cast<std::size_t>(tokens) * static_cast<std::size_t>(blocks);
  if (quantized.size() < quantized_blocks) {
    quantized.resize(quantized_blocks);
  }
  for (int token = 0; token < tokens; ++token) {
    quantize_row_q8k(
        args.input + static_cast<std::size_t>(token) * cols,
        quantized.data() + static_cast<std::size_t>(token) * blocks, cols);
  }
  const Q8KBlock* const quantized_rows = quantized.data();

  const int threads = resolve_thread_count(config.threads);
  core::ThreadPool& pool =
      config.pool != nullptr ? *config.pool : core::acquire_pool(threads);

  int band_rows = rows / (threads * 4);
  if (band_rows < 1) {
    band_rows = 1;
  }
  const int bands = (rows + band_rows - 1) / band_rows;

  pool.parallel_for(bands, 1, [&](int band) {
    const int begin = band * band_rows;
    const int end = std::min(rows, begin + band_rows);
    run_x2_band(args, begin, end, quantized_rows, tokens, blocks, is_q4k);
  });
}

// One band of the x2 prefill: rows [begin, end) of one matrix against all
// tokens, written to out[token][row]. Shared by the single-matrix entry and
// the grouped entry so both run byte-identical loops.
void run_x2_band(const DequantBatchArgs& args, int begin, int end,
                 const Q8KBlock* quantized_rows, int tokens, int blocks,
                 bool is_q4k) {
  const std::size_t row_bytes = quant_row_bytes(args.kind, args.cols);
  const int rows = args.rows;
  // Q4_K and Q6_K share one weight pass across four tokens (wave 126:
  // Q6_K's six-bit decode is the heavier of the two and was pair-only).
  const int quads = tokens / 4;
  const int pairs = (tokens - 4 * quads) / 2;
  const std::uint8_t* row =
      args.data + static_cast<std::size_t>(begin) * row_bytes;

  for (int index = begin; index < end; ++index) {
    int quad = 0;
    for (; quad < quads; ++quad) {
      const int base = 4 * quad;
      const Q8KBlock* y0 =
          quantized_rows + static_cast<std::size_t>(base) * blocks;
      float out0 = 0.0F;
      float out1 = 0.0F;
      float out2 = 0.0F;
      float out3 = 0.0F;
      if (is_q4k) {
        dot_q4k_q8k_x4(reinterpret_cast<const Q4KBlock*>(row), y0,
                       y0 + blocks, y0 + 2 * blocks, y0 + 3 * blocks, blocks,
                       out0, out1, out2, out3);
      } else {
        dot_q6k_q8k_x4(reinterpret_cast<const Q6KBlock*>(row), y0,
                       y0 + blocks, y0 + 2 * blocks, y0 + 3 * blocks, blocks,
                       out0, out1, out2, out3);
      }
      args.out[static_cast<std::size_t>(base) * rows + index] = out0;
      args.out[static_cast<std::size_t>(base + 1) * rows + index] = out1;
      args.out[static_cast<std::size_t>(base + 2) * rows + index] = out2;
      args.out[static_cast<std::size_t>(base + 3) * rows + index] = out3;
    }
    int pair = 0;
    for (; pair < pairs; ++pair) {
      const int base = 4 * quads + 2 * pair;
      const Q8KBlock* y0 =
          quantized_rows + static_cast<std::size_t>(base) * blocks;
      const Q8KBlock* y1 = y0 + blocks;
      float out0 = 0.0F;
      float out1 = 0.0F;
      if (is_q4k) {
        dot_q4k_q8k_x2(reinterpret_cast<const Q4KBlock*>(row), y0, y1, blocks,
                       out0, out1);
      } else {
        dot_q6k_q8k_x2(reinterpret_cast<const Q6KBlock*>(row), y0, y1, blocks,
                       out0, out1);
      }
      args.out[static_cast<std::size_t>(base) * rows + index] = out0;
      args.out[static_cast<std::size_t>(base + 1) * rows + index] = out1;
    }
    for (int token = 4 * quads + 2 * pairs; token < tokens; ++token) {
      const Q8KBlock* y =
          quantized_rows + static_cast<std::size_t>(token) * blocks;
      args.out[static_cast<std::size_t>(token) * rows + index] =
          is_q4k ? dot_q4k_q8k(reinterpret_cast<const Q4KBlock*>(row), y,
                               blocks)
                 : dot_q6k_q8k(reinterpret_cast<const Q6KBlock*>(row), y,
                               blocks);
    }
    row += row_bytes;
  }
}

// Grouped x2 prefill: one activation quantize and one fork-join for several
// same-input matrices (prefill wq/wk/wv share the hidden state). Tasks are
// per-matrix bands; every band runs the exact run_x2_band body, so outputs
// are bit-identical to per-matrix x2 calls.
void gemv_dequant_batch_kq8_x2_grouped_avx2(const DequantBatchArgs* args,
                                            std::size_t count,
                                            const GemvConfig& config) {
  if (count == 0) {
    return;
  }
  if (args == nullptr) {
    throw std::invalid_argument(
        "gemv_dequant_batch_kq8_x2_grouped: null arguments");
  }
  const float* input = nullptr;
  int tokens = 0;
  int blocks = 0;
  for (std::size_t group = 0; group < count; ++group) {
    const DequantBatchArgs& item = args[group];
    if (item.rows <= 0 || item.cols <= 0 || item.tokens <= 0) {
      continue;
    }
    if (item.kind != QuantKind::Q4_K && item.kind != QuantKind::Q6_K) {
      throw std::invalid_argument(
          "gemv_dequant_batch_kq8_x2_grouped: kind needs Q4_K/Q6_K");
    }
    if (item.data == nullptr || item.out == nullptr) {
      throw std::invalid_argument(
          "gemv_dequant_batch_kq8_x2_grouped: null data/out");
    }
    if (input == nullptr) {
      input = item.input;
      tokens = item.tokens;
      blocks = item.cols / 256;
    } else if (item.input != input || item.tokens != tokens ||
               item.cols / 256 != blocks) {
      throw std::invalid_argument(
          "gemv_dequant_batch_kq8_x2_grouped: groups must share one input");
    }
  }
  if (input == nullptr) {
    return;
  }

  const int threads = resolve_thread_count(config.threads);
  core::ThreadPool& pool =
      config.pool != nullptr ? *config.pool : core::acquire_pool(threads);

  thread_local std::vector<Q8KBlock> quantized;
  const std::size_t quantized_blocks =
      static_cast<std::size_t>(tokens) * static_cast<std::size_t>(blocks);
  if (quantized.size() < quantized_blocks) {
    quantized.resize(quantized_blocks);
  }
  for (int token = 0; token < tokens; ++token) {
    quantize_row_q8k(
        input + static_cast<std::size_t>(token) * (blocks * 256),
        quantized.data() + static_cast<std::size_t>(token) * blocks,
        blocks * 256);
  }
  const Q8KBlock* const quantized_rows = quantized.data();

  struct Task {
    const DequantBatchArgs* group;
    int begin;
    int end;
  };
  constexpr std::size_t kStackTasks = 512;
  std::array<Task, kStackTasks> stack_tasks;
  std::vector<Task> heap_tasks;
  bool use_stack = true;
  std::size_t task_count = 0;
  auto append_task = [&](const Task& task) {
    if (use_stack && task_count < kStackTasks) {
      stack_tasks[task_count] = task;
      ++task_count;
      return;
    }
    if (use_stack) {
      heap_tasks.assign(stack_tasks.begin(),
                        stack_tasks.begin() +
                            static_cast<std::ptrdiff_t>(task_count));
      use_stack = false;
    }
    heap_tasks.push_back(task);
    ++task_count;
  };
  for (std::size_t group = 0; group < count; ++group) {
    const DequantBatchArgs& item = args[group];
    if (item.rows <= 0 || item.cols <= 0 || item.tokens <= 0) {
      continue;
    }
    int band_rows = item.rows / (threads * 4);
    if (band_rows < 1) {
      band_rows = 1;
    }
    for (int begin = 0; begin < item.rows; begin += band_rows) {
      const int end = std::min(item.rows, begin + band_rows);
      append_task(Task{&item, begin, end});
    }
  }
  if (task_count == 0) {
    return;
  }
  const Task* tasks = stack_tasks.data();
  if (!use_stack) {
    tasks = heap_tasks.data();
  }
  pool.parallel_for(static_cast<int>(task_count), 1, [&](int task) {
    const Task& t = tasks[task];
    run_x2_band(*t.group, t.begin, t.end, quantized_rows, tokens, blocks,
                t.group->kind == QuantKind::Q4_K);
  });
}

}  // namespace tge::cpu
