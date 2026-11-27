#include "tge/cpu/kernels.hpp"

#include <cstddef>
#include <cstring>
#include <stdexcept>

#include <immintrin.h>

namespace tge::cpu {
namespace {

constexpr int kKBlockElements = 256;
constexpr std::size_t kQ4_KBlockBytes = 144;
constexpr std::size_t kQ5_KBlockBytes = 176;
constexpr std::size_t kQ6_KBlockBytes = 210;
constexpr std::size_t kQ5_0BlockBytes = 22;

/// Unpacks one 6-bit scale and its 6-bit minimum from the 12-byte scale table.
/// Mirrors the scalar path exactly; see `dequantize_q4_k` for the derivation.
inline void unpack_scale_min(int index, const std::uint8_t* scales,
                             std::uint8_t& scale, std::uint8_t& minimum) {
  if (index < 4) {
    scale = scales[index] & 63u;
    minimum = scales[index + 4] & 63u;
  } else {
    scale = static_cast<std::uint8_t>((scales[index + 4] & 0x0Fu) |
                                      ((scales[index - 4] >> 6) << 4));
    minimum = static_cast<std::uint8_t>((scales[index + 4] >> 4) |
                                        ((scales[index] >> 6) << 4));
  }
}

/// Writes 32 floats from 32 packed bytes, one nibble each.
///
/// Multiply then subtract, never fused, so the result matches the scalar path
/// bit for bit and token parity survives.
inline void write32(const std::uint8_t* quants, bool high_nibble, float scale,
                    float offset, float* out) {
  const __m256i bytes =
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(quants));
  const __m256i nibbles =
      high_nibble
          ? _mm256_and_si256(_mm256_srli_epi16(bytes, 4), _mm256_set1_epi8(0x0F))
          : _mm256_and_si256(bytes, _mm256_set1_epi8(0x0F));

  const __m256 factor = _mm256_set1_ps(scale);
  const __m256 base = _mm256_set1_ps(offset);

  const __m128i first = _mm256_castsi256_si128(nibbles);
  const __m128i second = _mm256_extracti128_si256(nibbles, 1);

  const __m256 lanes[4] = {
      _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(first)),
      _mm256_cvtepi32_ps(
          _mm256_cvtepi8_epi32(_mm_srli_si128(first, 8))),
      _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(second)),
      _mm256_cvtepi32_ps(
          _mm256_cvtepi8_epi32(_mm_srli_si128(second, 8))),
  };
  for (int lane = 0; lane < 4; ++lane) {
    _mm256_storeu_ps(out + lane * 8,
                     _mm256_sub_ps(_mm256_mul_ps(lanes[lane], factor), base));
  }
}

/// Two 32-value groups sharing the same 32 packed bytes: the low nibbles
/// (scale `scale_low`) then the high nibbles (scale `scale_high`). Each 8-byte
/// slice is widened once with vpmovzxbd and both nibbles are taken in the
/// 32-bit domain, so the integers, the multiply-then-subtract dequant and the
/// per-accumulator FMA order (low group, then high group) are exactly those of
/// the stored path; only the byte shuffles are halved.
inline void fma64(const std::uint8_t* quants, __m256 factor_low,
                  __m256 base_low, __m256 factor_high, __m256 base_high,
                  const float* input_low, const float* input_high,
                  __m256* accumulators) {
  const __m256i mask = _mm256_set1_epi32(0x0F);
  for (int lane = 0; lane < 4; ++lane) {
    const __m256i wide = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
        reinterpret_cast<const __m128i*>(quants + lane * 8)));
    const __m256 low = _mm256_cvtepi32_ps(_mm256_and_si256(wide, mask));
    const __m256 high = _mm256_cvtepi32_ps(_mm256_srli_epi32(wide, 4));
    accumulators[lane] = _mm256_fmadd_ps(
        _mm256_sub_ps(_mm256_mul_ps(low, factor_low), base_low),
        _mm256_loadu_ps(input_low + lane * 8), accumulators[lane]);
    accumulators[lane] = _mm256_fmadd_ps(
        _mm256_sub_ps(_mm256_mul_ps(high, factor_high), base_high),
        _mm256_loadu_ps(input_high + lane * 8), accumulators[lane]);
  }
}

/// The eight 6-bit scales and eight 6-bit minimums of a Q4_K/Q5_K super-block
/// as floats `d * scale[i]` and `dmin * minimum[i]`, written to `factors` and
/// `bases`. The 12 packed bytes are unpacked with four 32-bit integer
/// expressions that select exactly the bits `unpack_scale_min` does (scales 0-3
/// and minimums 0-3 are the low six bits of bytes 0-3 and 4-7; entries 4-7 join
/// the low or high nibble of bytes 8-11 with the top two bits of bytes 0-3 or
/// 4-7). Each float is the same single multiply of two exact values as the
/// scalar `d * sc`, so every factor is bit-identical.
inline void k_scale_min_factors(const std::uint8_t* scales, float d,
                                float dmin, float* factors, float* bases) {
  std::uint32_t word0 = 0;
  std::uint32_t word1 = 0;
  std::uint32_t word2 = 0;
  std::memcpy(&word0, scales, sizeof(word0));
  std::memcpy(&word1, scales + 4, sizeof(word1));
  std::memcpy(&word2, scales + 8, sizeof(word2));
  constexpr std::uint32_t kSix = 0x3F3F3F3Fu;
  constexpr std::uint32_t kLowNibble = 0x0F0F0F0Fu;
  constexpr std::uint32_t kTwoBits = 0x03030303u;
  const std::uint32_t scale_low = word0 & kSix;
  const std::uint32_t scale_high =
      (word2 & kLowNibble) | (((word0 >> 6) & kTwoBits) << 4);
  const std::uint32_t minimum_low = word1 & kSix;
  const std::uint32_t minimum_high =
      ((word2 >> 4) & kLowNibble) | (((word1 >> 6) & kTwoBits) << 4);
  const __m128i scale_bytes = _mm_set_epi32(
      0, 0, static_cast<int>(scale_high), static_cast<int>(scale_low));
  const __m128i minimum_bytes = _mm_set_epi32(
      0, 0, static_cast<int>(minimum_high), static_cast<int>(minimum_low));
  _mm256_storeu_ps(factors,
                   _mm256_mul_ps(_mm256_set1_ps(d),
                                 _mm256_cvtepi32_ps(
                                     _mm256_cvtepu8_epi32(scale_bytes))));
  _mm256_storeu_ps(bases,
                   _mm256_mul_ps(_mm256_set1_ps(dmin),
                                 _mm256_cvtepi32_ps(
                                     _mm256_cvtepu8_epi32(minimum_bytes))));
}

/// Reduces four 8-lane accumulators exactly like `dot_f32`.
inline float reduce_accumulators(const __m256* accumulators) {
  const __m256 sum01 = _mm256_add_ps(accumulators[0], accumulators[1]);
  const __m256 sum23 = _mm256_add_ps(accumulators[2], accumulators[3]);
  const __m256 sum = _mm256_add_ps(sum01, sum23);
  __m128 total = _mm_add_ps(_mm256_castps256_ps128(sum),
                            _mm256_extractf128_ps(sum, 1));
  total = _mm_add_ps(total, _mm_movehl_ps(total, total));
  total = _mm_add_ss(total, _mm_shuffle_ps(total, total, 1));
  return _mm_cvtss_f32(total);
}

void dequantize_q4_k_avx2(const std::uint8_t* source, float* destination,
                          int cols) {
  const int blocks = cols / kKBlockElements;
  for (int block = 0; block < blocks; ++block) {
    const std::uint8_t* entry = source + block * kQ4_KBlockBytes;
    std::uint16_t scale_bits = 0;
    std::uint16_t minimum_bits = 0;
    std::memcpy(&scale_bits, entry, sizeof(scale_bits));
    std::memcpy(&minimum_bits, entry + 2, sizeof(minimum_bits));
    const float d = half_to_float_fast(scale_bits);
    const float dmin = half_to_float_fast(minimum_bits);

    const std::uint8_t* scales = entry + 4;
    const std::uint8_t* quants = entry + 16;
    float* out = destination + block * kKBlockElements;

    int scale_index = 0;
    for (int chunk = 0; chunk < kKBlockElements; chunk += 64) {
      std::uint8_t sc = 0;
      std::uint8_t m = 0;
      unpack_scale_min(scale_index + 0, scales, sc, m);
      const float d1 = d * sc;
      const float m1 = dmin * m;
      unpack_scale_min(scale_index + 1, scales, sc, m);
      const float d2 = d * sc;
      const float m2 = dmin * m;

      // All 32 bytes hold the low nibbles of the first 32 values, then the same
      // 32 bytes hold the high nibbles of the next 32. Splitting the byte range
      // between the two halves instead produces plausible but wrong values.
      write32(quants, /*high_nibble=*/false, d1, m1, out);
      write32(quants, /*high_nibble=*/true, d2, m2, out + 32);
      out += 64;
      quants += 32;
      scale_index += 2;
    }
  }
}

}  // namespace

/// Fused Q4_K single-row dot: dequantise each 32-value group in registers and
/// FMA it with the activation immediately. The nibble extraction, lane map,
/// multiply-then-subtract and four-accumulator reduction are exactly the
/// stored path's, so the result is bit-identical to dequantise-then-dot.
float dot_q4k_row_avx2(const std::uint8_t* source, const float* input,
                       int cols) {
  const int blocks = cols / kKBlockElements;
  __m256 accumulators[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                            _mm256_setzero_ps(), _mm256_setzero_ps()};
  for (int block = 0; block < blocks; ++block) {
    const std::uint8_t* entry = source + block * kQ4_KBlockBytes;
    std::uint16_t scale_bits = 0;
    std::uint16_t minimum_bits = 0;
    std::memcpy(&scale_bits, entry, sizeof(scale_bits));
    std::memcpy(&minimum_bits, entry + 2, sizeof(minimum_bits));
    const float d = half_to_float_fast(scale_bits);
    const float dmin = half_to_float_fast(minimum_bits);

    const std::uint8_t* scales = entry + 4;
    const std::uint8_t* quants = entry + 16;
    const float* in = input + block * kKBlockElements;

    alignas(32) float factors[8];
    alignas(32) float bases[8];
    k_scale_min_factors(scales, d, dmin, factors, bases);
    int scale_index = 0;
    for (int chunk = 0; chunk < kKBlockElements; chunk += 64) {
      fma64(quants, _mm256_broadcast_ss(factors + scale_index),
            _mm256_broadcast_ss(bases + scale_index),
            _mm256_broadcast_ss(factors + scale_index + 1),
            _mm256_broadcast_ss(bases + scale_index + 1), in + chunk,
            in + chunk + 32, accumulators);
      quants += 32;
      scale_index += 2;
    }
  }
  return reduce_accumulators(accumulators);
}

/// Q6_K super-block: 128 low bytes + 64 high bytes + 16 int8 scales + fp16 d.
/// Each 6-bit weight is 4 bits from `low` plus 2 bits from `high`, minus 32,
/// times d * the int8 scale. All arithmetic is multiply-only in scalar order
/// (d*sc)*q with no FMA, so the result is bit-identical to the scalar oracle.
/// Loads are explicitly unaligned: model buffers are only 16-byte aligned
/// (see §28i), so no vector pointer is ever formed over them. The 16-bit
/// shifts are exact per byte: srli pairs bytes (2i, 2i+1) and the 0x0F/0x03
/// masks keep only the wanted bits; the and-before-shift order keeps the
/// slli spill-free (values < 4 never carry into the next byte).
inline void dequantize_group_q6_k(const std::uint8_t* low,
                                  const std::uint8_t* high, int low_shift,
                                  int high_shift, float factor, float* out) {
  const __m128i low8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(low));
  const __m128i high8 =
      _mm_loadl_epi64(reinterpret_cast<const __m128i*>(high));
  const __m128i lo_nibbles = _mm_and_si128(
      _mm_srli_epi16(low8, low_shift), _mm_set1_epi8(0x0F));
  const __m128i hi_bits = _mm_slli_epi16(
      _mm_and_si128(_mm_srli_epi16(high8, high_shift),
                    _mm_set1_epi8(0x03)),
      4);
  const __m128i combined =
      _mm_sub_epi8(_mm_or_si128(lo_nibbles, hi_bits), _mm_set1_epi8(32));
  const __m256 values =
      _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(combined));
  _mm256_storeu_ps(out, _mm256_mul_ps(_mm256_set1_ps(factor), values));
}

void dequantize_q6_k_avx2(const std::uint8_t* source, float* destination,
                          int cols) {
  const int blocks = cols / kKBlockElements;
  for (int block = 0; block < blocks; ++block) {
    const std::uint8_t* entry = source + block * kQ6_KBlockBytes;
    const std::uint8_t* low = entry;
    const std::uint8_t* high = entry + 128;
    const auto* scales = reinterpret_cast<const std::int8_t*>(entry + 192);
    std::uint16_t scale_bits = 0;
    std::memcpy(&scale_bits, entry + 208, sizeof(scale_bits));
    const float d = half_to_float_fast(scale_bits);

    float* out = destination + block * kKBlockElements;
    for (int half = 0; half < kKBlockElements; half += 128) {
      for (int index = 0; index < 32; index += 8) {
        const int within = index / 16;
        // The scalar path writes out[index], [+32], [+64], [+96]: low nibbles
        // of low[index] and low[index+32], then the high nibbles of the same
        // bytes, with high bits shifting 0, 2, 4, 6.
        const float f1 = d * static_cast<float>(scales[within + 0]);
        const float f2 = d * static_cast<float>(scales[within + 2]);
        const float f3 = d * static_cast<float>(scales[within + 4]);
        const float f4 = d * static_cast<float>(scales[within + 6]);
        dequantize_group_q6_k(low + index, high + index, 0, 0, f1,
                              out + index);
        dequantize_group_q6_k(low + index + 32, high + index, 0, 2, f2,
                              out + index + 32);
        dequantize_group_q6_k(low + index, high + index, 4, 4, f3,
                              out + index + 64);
        dequantize_group_q6_k(low + index + 32, high + index, 4, 6, f4,
                              out + index + 96);
      }
      out += 128;
      low += 64;
      high += 32;
      scales += 8;
    }
  }
}

/// Fused Q6_K single-row dot: the same decode and multiply-only dequant as
/// `dequantize_q6_k_avx2`, with each 8-value group FMA'd straight into the
/// accumulator `dot_f32` would have used. Bit-identical to the stored path.
float dot_q6k_row_avx2(const std::uint8_t* source, const float* input,
                       int cols) {
  const int blocks = cols / kKBlockElements;
  __m256 accumulators[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                            _mm256_setzero_ps(), _mm256_setzero_ps()};
  for (int block = 0; block < blocks; ++block) {
    const std::uint8_t* entry = source + block * kQ6_KBlockBytes;
    const std::uint8_t* low = entry;
    const std::uint8_t* high = entry + 128;
    const auto* scales = reinterpret_cast<const std::int8_t*>(entry + 192);
    std::uint16_t scale_bits = 0;
    std::memcpy(&scale_bits, entry + 208, sizeof(scale_bits));
    const float d = half_to_float_fast(scale_bits);
    const float* in = input + block * kKBlockElements;

    for (int half = 0; half < kKBlockElements; half += 128) {
      // Same 6-bit decode as `dequantize_group_q6_k`, 32 values per op: group
      // g (0..3) is the low or high nibble of low[0..31] (g 0,2) or
      // low[32..63] (g 1,3) plus the 2-bit field g of high[0..31], minus 32.
      const __m256i nibble = _mm256_set1_epi8(0x0F);
      const __m256i two_bits = _mm256_set1_epi8(0x03);
      const __m256i bias = _mm256_set1_epi8(32);
      const __m256i low_a =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(low));
      const __m256i low_b =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(low + 32));
      const __m256i top =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(high));
      const __m256i groups[4] = {
          _mm256_sub_epi8(
              _mm256_or_si256(
                  _mm256_and_si256(low_a, nibble),
                  _mm256_slli_epi16(_mm256_and_si256(top, two_bits), 4)),
              bias),
          _mm256_sub_epi8(
              _mm256_or_si256(
                  _mm256_and_si256(low_b, nibble),
                  _mm256_slli_epi16(
                      _mm256_and_si256(_mm256_srli_epi16(top, 2), two_bits),
                      4)),
              bias),
          _mm256_sub_epi8(
              _mm256_or_si256(
                  _mm256_and_si256(_mm256_srli_epi16(low_a, 4), nibble),
                  _mm256_slli_epi16(
                      _mm256_and_si256(_mm256_srli_epi16(top, 4), two_bits),
                      4)),
              bias),
          _mm256_sub_epi8(
              _mm256_or_si256(
                  _mm256_and_si256(_mm256_srli_epi16(low_b, 4), nibble),
                  _mm256_slli_epi16(
                      _mm256_and_si256(_mm256_srli_epi16(top, 6), two_bits),
                      4)),
              bias),
      };
      // Scale factor of group g over values 0..15 (c = 0) and 16..31 (c = 1),
      // computed as `d * (float)scale` exactly like the stored path.
      alignas(32) float scale_factors[8];
      _mm256_storeu_ps(
          scale_factors,
          _mm256_mul_ps(_mm256_set1_ps(d),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            reinterpret_cast<const __m128i*>(scales))))));
      // Accumulator j sees groups 0..3 in order for values 8j..8j+7, the same
      // lane map and FMA order as the 8-value loop it replaces.
      for (int slice = 0; slice < 4; ++slice) {
        for (int group = 0; group < 4; ++group) {
          const __m128i lanes =
              slice < 2 ? _mm256_castsi256_si128(groups[group])
                        : _mm256_extracti128_si256(groups[group], 1);
          const __m128i eight = (slice & 1) != 0
                                    ? _mm_srli_si128(lanes, 8)
                                    : lanes;
          const __m256 scaled = _mm256_mul_ps(
              _mm256_broadcast_ss(scale_factors + (slice >> 1) + 2 * group),
              _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(eight)));
          accumulators[slice] = _mm256_fmadd_ps(
              scaled,
              _mm256_loadu_ps(in + half + slice * 8 + group * 32),
              accumulators[slice]);
        }
      }
      low += 64;
      high += 32;
      scales += 8;
    }
  }
  return reduce_accumulators(accumulators);
}

/// Q5_0 legacy block: fp16 d + 32 high bits + 16 quant bytes. Each weight is
/// a nibble plus bit ((hb >> i) & 1) << 4, minus 16, times d. The bit spread
/// comes from a 256-entry LUT (byte k of entry b is ((b >> k) & 1) << 4), so
/// no variable per-element shift exists. Multiply-only in scalar order d*q,
/// no FMA: bit-identical to the scalar oracle. All loads explicitly
/// unaligned (§28i: model buffers are 16-byte aligned, never form a vector
/// pointer over them).
inline const std::uint64_t* q5_0_bit_spread_lut() {
  static const std::uint64_t* table = [] {
    static std::uint64_t entries[256];
    for (int byte = 0; byte < 256; ++byte) {
      std::uint64_t packed = 0;
      for (int bit = 0; bit < 8; ++bit) {
        if ((byte >> bit) & 1) {
          packed |= static_cast<std::uint64_t>(0x10) << (bit * 8);
        }
      }
      entries[byte] = packed;
    }
    return entries;
  }();
  return table;
}

inline void dequantize_group_q5_0(const std::uint8_t* quants,
                                  const std::uint64_t* lut, std::uint32_t bits_lo,
                                  std::uint32_t bits_hi, float factor,
                                  float* out_lo, float* out_hi) {
  const __m128i bytes =
      _mm_loadl_epi64(reinterpret_cast<const __m128i*>(quants));
  const __m128i nibble_mask = _mm_set1_epi8(0x0F);
  const __m128i bias = _mm_set1_epi8(16);
  const __m256 scale = _mm256_set1_ps(factor);
  std::uint64_t spread_lo = 0;
  std::uint64_t spread_hi = 0;
  std::memcpy(&spread_lo, lut + (bits_lo & 0xFFu), sizeof(spread_lo));
  std::memcpy(&spread_hi, lut + (bits_hi & 0xFFu), sizeof(spread_hi));
  const __m128i lo = _mm_sub_epi8(
      _mm_or_si128(_mm_and_si128(bytes, nibble_mask),
                   _mm_set_epi64x(0, static_cast<long long>(spread_lo))),
      bias);
  const __m128i hi = _mm_sub_epi8(
      _mm_or_si128(
          _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble_mask),
          _mm_set_epi64x(0, static_cast<long long>(spread_hi))),
      bias);
  const __m256 lo_values =
      _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
  const __m256 hi_values =
      _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
  _mm256_storeu_ps(out_lo, _mm256_mul_ps(scale, lo_values));
  _mm256_storeu_ps(out_hi, _mm256_mul_ps(scale, hi_values));
}

void dequantize_q5_0_avx2(const std::uint8_t* source, float* destination,
                          int cols) {
  constexpr int kLegacyElements = 32;
  const int blocks = cols / kLegacyElements;
  const std::uint64_t* lut = q5_0_bit_spread_lut();
  for (int block = 0; block < blocks; ++block) {
    const std::uint8_t* entry = source + block * kQ5_0BlockBytes;
    std::uint16_t scale_bits = 0;
    std::memcpy(&scale_bits, entry, sizeof(scale_bits));
    const float d = half_to_float_fast(scale_bits);
    std::uint32_t high_bits = 0;
    std::memcpy(&high_bits, entry + 2, sizeof(high_bits));
    const std::uint8_t* quants = entry + 6;
    float* out = destination + block * kLegacyElements;
    // The scalar path pairs low bit (hb >> i) with high bit (hb >> (i + 16)):
    // bit_high = (hb >> (i + 12)) & 0x10 selects bit 4 of (hb >> (i + 12)),
    // i.e. source bit i + 16. The LUT index is the 8-bit window directly.
    dequantize_group_q5_0(quants, lut, high_bits >> 0, high_bits >> 16, d,
                          out, out + 16);
  dequantize_group_q5_0(quants + 8, lut, high_bits >> 8, high_bits >> 24, d,
                        out + 8, out + 24);
  }
}

/// Q5_1 legacy block: fp16 d + fp16 m + 32 high bits + 16 quant bytes.
/// Same nibble/bit extraction as Q5_0 (shared LUT), but the combination is
/// d * q + m with NO bias subtraction: mul-then-add in scalar order, no
/// FMA, so the result is bit-identical to the scalar oracle.
inline void dequantize_group_q5_1(const std::uint8_t* quants,
                                  const std::uint64_t* lut, std::uint32_t bits_lo,
                                  std::uint32_t bits_hi, float d, float m,
                                  float* out_lo, float* out_hi) {
  const __m128i bytes =
      _mm_loadl_epi64(reinterpret_cast<const __m128i*>(quants));
  const __m128i nibble_mask = _mm_set1_epi8(0x0F);
  const __m256 scale = _mm256_set1_ps(d);
  const __m256 minimum = _mm256_set1_ps(m);
  std::uint64_t spread_lo = 0;
  std::uint64_t spread_hi = 0;
  std::memcpy(&spread_lo, lut + (bits_lo & 0xFFu), sizeof(spread_lo));
  std::memcpy(&spread_hi, lut + (bits_hi & 0xFFu), sizeof(spread_hi));
  const __m128i lo = _mm_or_si128(
      _mm_and_si128(bytes, nibble_mask),
      _mm_set_epi64x(0, static_cast<long long>(spread_lo)));
  const __m128i hi = _mm_or_si128(
      _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble_mask),
      _mm_set_epi64x(0, static_cast<long long>(spread_hi)));
  const __m256 lo_values =
      _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
  const __m256 hi_values =
      _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
  // (d * q) + m, in this order, no FMA: matches the scalar exactly.
  _mm256_storeu_ps(out_lo,
                   _mm256_add_ps(_mm256_mul_ps(scale, lo_values), minimum));
  _mm256_storeu_ps(out_hi,
                   _mm256_add_ps(_mm256_mul_ps(scale, hi_values), minimum));
}

void dequantize_q5_1_avx2(const std::uint8_t* source, float* destination,
                          int cols) {
  constexpr int kLegacyElements = 32;
  constexpr std::size_t kQ5_1BlockBytes = 24;
  const int blocks = cols / kLegacyElements;
  const std::uint64_t* lut = q5_0_bit_spread_lut();
  for (int block = 0; block < blocks; ++block) {
    const std::uint8_t* entry = source + block * kQ5_1BlockBytes;
    std::uint16_t scale_bits = 0;
    std::uint16_t minimum_bits = 0;
    std::memcpy(&scale_bits, entry, sizeof(scale_bits));
    std::memcpy(&minimum_bits, entry + 2, sizeof(minimum_bits));
    const float d = half_to_float_fast(scale_bits);
    const float m = half_to_float_fast(minimum_bits);
    std::uint32_t high_bits = 0;
    std::memcpy(&high_bits, entry + 4, sizeof(high_bits));
    const std::uint8_t* quants = entry + 8;
    float* out = destination + block * kLegacyElements;
    // Same bit pairing as Q5_0 (low bit hb >> i, high bit hb >> (i + 16)).
  dequantize_group_q5_1(quants, lut, high_bits >> 0, high_bits >> 16, d, m,
                        out, out + 16);
  dequantize_group_q5_1(quants + 8, lut, high_bits >> 8, high_bits >> 24, d,
                        m, out + 8, out + 24);
  }
}

/// Q5_K super-block: fp16 d + fp16 dmin + 12 scale bytes + 64 high bytes +
/// 128 low bytes. Four 64-weight chunks; each chunk reads one 32-byte low
/// row twice (low nibbles, then high nibbles of the same bytes) plus one
/// high bit per weight from a shared 32-byte row: bit (2c) for the low
/// half, bit (2c + 1) for the high half, chunk c. Multiply then subtract,
/// never fused, so the result matches the scalar path bit for bit.
inline void dequantize_group_q5_k(const std::uint8_t* quants,
                                  const std::uint8_t* high, int nibble_shift,
                                  int bit, float scale, float minimum,
                                  float* out) {
  const __m256i bytes =
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(quants));
  const __m256i nibbles =
      _mm256_and_si256(_mm256_srli_epi16(bytes, nibble_shift),
                       _mm256_set1_epi8(0x0F));

  // One high bit per weight from the shared row: (high[i] >> bit) & 1,
  // shifted into the 0x10 position. cmpeq yields 0xFF/0x00 bytes, masked
  // down and ORed with the nibbles before widening. All loads unaligned
  // (§28i: model buffers are 16-byte aligned, never form a vector pointer).
  const __m256i high_bytes =
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(high));
  const __m256i bit_mask = _mm256_set1_epi8(static_cast<char>(1 << bit));
  const __m256i present =
      _mm256_cmpeq_epi8(_mm256_and_si256(high_bytes, bit_mask), bit_mask);
  const __m256i combined = _mm256_or_si256(
      nibbles, _mm256_and_si256(present, _mm256_set1_epi8(0x10)));

  const __m256 factor = _mm256_set1_ps(scale);
  const __m256 base = _mm256_set1_ps(minimum);
  const __m128i first = _mm256_castsi256_si128(combined);
  const __m128i second = _mm256_extracti128_si256(combined, 1);
  const __m256 lanes[4] = {
      _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(first)),
      _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(first, 8))),
      _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(second)),
      _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(second, 8))),
  };
  for (int lane = 0; lane < 4; ++lane) {
    _mm256_storeu_ps(out + lane * 8,
                     _mm256_sub_ps(_mm256_mul_ps(lanes[lane], factor), base));
  }
}

void dequantize_q5_k_avx2(const std::uint8_t* source, float* destination,
                          int cols) {
  const int blocks = cols / kKBlockElements;
  for (int block = 0; block < blocks; ++block) {
    const std::uint8_t* entry = source + block * kQ5_KBlockBytes;
    std::uint16_t scale_bits = 0;
    std::uint16_t minimum_bits = 0;
    std::memcpy(&scale_bits, entry, sizeof(scale_bits));
    std::memcpy(&minimum_bits, entry + 2, sizeof(minimum_bits));
    const float d = half_to_float_fast(scale_bits);
    const float dmin = half_to_float_fast(minimum_bits);

    const std::uint8_t* scales = entry + 4;
    const std::uint8_t* high = entry + 16;
    const std::uint8_t* low = entry + 48;
    float* out = destination + block * kKBlockElements;

    int scale_index = 0;
    int bit = 0;
    for (int chunk = 0; chunk < kKBlockElements; chunk += 64) {
      std::uint8_t sc = 0;
      std::uint8_t m = 0;
      unpack_scale_min(scale_index + 0, scales, sc, m);
      const float d1 = d * sc;
      const float m1 = dmin * m;
      unpack_scale_min(scale_index + 1, scales, sc, m);
      const float d2 = d * sc;
      const float m2 = dmin * m;

      // Same 32 low bytes feed both halves (low nibbles, then high nibbles);
      // the high-bit row is shared across all four chunks, one bit pair per
      // chunk. Matches dequantize_q5_k's lo += 32 with a stationary high row.
      dequantize_group_q5_k(low, high, 0, bit, d1, m1, out);
      dequantize_group_q5_k(low, high, 4, bit + 1, d2, m2, out + 32);
      out += 64;
      low += 32;
      scale_index += 2;
      bit += 2;
    }
  }
}

namespace {

/// Eight consecutive int8 values of a 32-value vector, widened to float.
/// Slice `s` holds elements 8s..8s+7, which `dot_f32` would have accumulated
/// in accumulator `s` of each 32-element stride.
inline __m256 widen_slice(const __m256i values, int slice) {
  const __m128i half = slice < 2 ? _mm256_castsi256_si128(values)
                                 : _mm256_extracti128_si256(values, 1);
  const __m128i eight = (slice & 1) != 0 ? _mm_srli_si128(half, 8) : half;
  return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(eight));
}

/// 0x10 in every byte whose bit of `bits` is set, byte k testing bit k.
inline __m256i spread_bits_to_0x10(std::uint32_t bits) {
  const __m256i selected = _mm256_shuffle_epi8(
      _mm256_set1_epi32(static_cast<int>(bits)),
      _mm256_setr_epi64x(0x0000000000000000LL, 0x0101010101010101LL,
                         0x0202020202020202LL, 0x0303030303030303LL));
  const __m256i mask = _mm256_set1_epi64x(
      static_cast<long long>(0x8040201008040201ULL));
  const __m256i present =
      _mm256_cmpeq_epi8(_mm256_and_si256(selected, mask), mask);
  return _mm256_and_si256(present, _mm256_set1_epi8(0x10));
}

/// The 32 weights of one Q5_0/Q5_1 block as 5-bit values 0..31: elements
/// 0..15 are the low nibbles of the 16 quant bytes, 16..31 the high nibbles,
/// each with its own bit of `high_bits` as bit 4 (the layout of
/// `dequantize_group_q5_0`).
inline __m256i legacy_q5_values(const std::uint8_t* quants,
                                std::uint32_t high_bits) {
  const __m128i bytes =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(quants));
  const __m256i both = _mm256_set_m128i(_mm_srli_epi16(bytes, 4), bytes);
  return _mm256_or_si256(_mm256_and_si256(both, _mm256_set1_epi8(0x0F)),
                         spread_bits_to_0x10(high_bits));
}

}  // namespace

/// Fused Q5_0 single-row dot: `(q - 16) * d` per weight, multiply only, each
/// 8-value slice FMA'd into the accumulator `dot_f32` uses for that lane.
float dot_q5_0_row_avx2(const std::uint8_t* source, const float* input,
                        int cols) {
  constexpr int kLegacyElements = 32;
  const int blocks = cols / kLegacyElements;
  __m256 accumulators[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                            _mm256_setzero_ps(), _mm256_setzero_ps()};
  for (int block = 0; block < blocks; ++block) {
    const std::uint8_t* entry = source + block * kQ5_0BlockBytes;
    std::uint16_t scale_bits = 0;
    std::uint32_t high_bits = 0;
    std::memcpy(&scale_bits, entry, sizeof(scale_bits));
    std::memcpy(&high_bits, entry + 2, sizeof(high_bits));
    const __m256 scale = _mm256_set1_ps(half_to_float_fast(scale_bits));
    const __m256i values = _mm256_sub_epi8(
        legacy_q5_values(entry + 6, high_bits), _mm256_set1_epi8(16));
    const float* in = input + block * kLegacyElements;
    for (int slice = 0; slice < 4; ++slice) {
      accumulators[slice] = _mm256_fmadd_ps(
          _mm256_mul_ps(scale, widen_slice(values, slice)),
          _mm256_loadu_ps(in + slice * 8), accumulators[slice]);
    }
  }
  return reduce_accumulators(accumulators);
}

/// Fused Q5_1 single-row dot: `d * q + m` per weight, multiply then add (no
/// FMA), matching `dequantize_group_q5_1`.
float dot_q5_1_row_avx2(const std::uint8_t* source, const float* input,
                        int cols) {
  constexpr int kLegacyElements = 32;
  constexpr std::size_t kQ5_1BlockBytes = 24;
  const int blocks = cols / kLegacyElements;
  __m256 accumulators[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                            _mm256_setzero_ps(), _mm256_setzero_ps()};
  for (int block = 0; block < blocks; ++block) {
    const std::uint8_t* entry = source + block * kQ5_1BlockBytes;
    std::uint16_t scale_bits = 0;
    std::uint16_t minimum_bits = 0;
    std::uint32_t high_bits = 0;
    std::memcpy(&scale_bits, entry, sizeof(scale_bits));
    std::memcpy(&minimum_bits, entry + 2, sizeof(minimum_bits));
    std::memcpy(&high_bits, entry + 4, sizeof(high_bits));
    const __m256 scale = _mm256_set1_ps(half_to_float_fast(scale_bits));
    const __m256 minimum = _mm256_set1_ps(half_to_float_fast(minimum_bits));
    const __m256i values = legacy_q5_values(entry + 8, high_bits);
    const float* in = input + block * kLegacyElements;
    for (int slice = 0; slice < 4; ++slice) {
      accumulators[slice] = _mm256_fmadd_ps(
          _mm256_add_ps(_mm256_mul_ps(scale, widen_slice(values, slice)),
                        minimum),
          _mm256_loadu_ps(in + slice * 8), accumulators[slice]);
    }
  }
  return reduce_accumulators(accumulators);
}

/// Fused Q5_K single-row dot: the chunk/scale/bit structure of
/// `dequantize_q5_k_avx2` with multiply-then-subtract dequant, each 8-value
/// slice FMA'd into its `dot_f32` accumulator (low-nibble group, then
/// high-nibble group, per 64-weight chunk).
float dot_q5k_row_avx2(const std::uint8_t* source, const float* input,
                       int cols) {
  const int blocks = cols / kKBlockElements;
  __m256 accumulators[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                            _mm256_setzero_ps(), _mm256_setzero_ps()};
  const __m256i nibble = _mm256_set1_epi8(0x0F);
  for (int block = 0; block < blocks; ++block) {
    const std::uint8_t* entry = source + block * kQ5_KBlockBytes;
    std::uint16_t scale_bits = 0;
    std::uint16_t minimum_bits = 0;
    std::memcpy(&scale_bits, entry, sizeof(scale_bits));
    std::memcpy(&minimum_bits, entry + 2, sizeof(minimum_bits));
    const float d = half_to_float_fast(scale_bits);
    const float dmin = half_to_float_fast(minimum_bits);
    const std::uint8_t* scales = entry + 4;
    const __m256i high = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(entry + 16));
    const std::uint8_t* low = entry + 48;
    const float* in = input + block * kKBlockElements;

    alignas(32) float factors[8];
    alignas(32) float bases[8];
    k_scale_min_factors(scales, d, dmin, factors, bases);
    int scale_index = 0;
    int bit = 0;
    for (int chunk = 0; chunk < kKBlockElements; chunk += 64) {
      const __m256 factor_low = _mm256_broadcast_ss(factors + scale_index);
      const __m256 base_low = _mm256_broadcast_ss(bases + scale_index);
      const __m256 factor_high =
          _mm256_broadcast_ss(factors + scale_index + 1);
      const __m256 base_high = _mm256_broadcast_ss(bases + scale_index + 1);

      const __m256i bytes =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(low));
      const __m256i high_mask = _mm256_set1_epi16(0x1010);
      __m256i top_low = _mm256_setzero_si256();
      __m256i top_high = _mm256_setzero_si256();
      // Each high bit is already in the byte; shift it into bit 4 and mask.
      // Fixed immediates avoid the compare/blend sequence and its port-5 cost.
      switch (bit) {
        case 0:
          top_low = _mm256_and_si256(_mm256_slli_epi16(high, 4), high_mask);
          top_high = _mm256_and_si256(_mm256_slli_epi16(high, 3), high_mask);
          break;
        case 2:
          top_low = _mm256_and_si256(_mm256_slli_epi16(high, 2), high_mask);
          top_high = _mm256_and_si256(_mm256_slli_epi16(high, 1), high_mask);
          break;
        case 4:
          top_low = _mm256_and_si256(high, high_mask);
          top_high = _mm256_and_si256(_mm256_srli_epi16(high, 1), high_mask);
          break;
        case 6:
          top_low = _mm256_and_si256(_mm256_srli_epi16(high, 2), high_mask);
          top_high = _mm256_and_si256(_mm256_srli_epi16(high, 3), high_mask);
          break;
        default:
          break;
      }
      const __m256i low_values =
          _mm256_or_si256(_mm256_and_si256(bytes, nibble), top_low);
      const __m256i high_values = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nibble), top_high);

      for (int slice = 0; slice < 4; ++slice) {
        accumulators[slice] = _mm256_fmadd_ps(
            _mm256_sub_ps(
                _mm256_mul_ps(widen_slice(low_values, slice), factor_low),
                base_low),
            _mm256_loadu_ps(in + chunk + slice * 8), accumulators[slice]);
        accumulators[slice] = _mm256_fmadd_ps(
            _mm256_sub_ps(
                _mm256_mul_ps(widen_slice(high_values, slice), factor_high),
                base_high),
            _mm256_loadu_ps(in + chunk + 32 + slice * 8),
            accumulators[slice]);
      }
      low += 32;
      scale_index += 2;
      bit += 2;
    }
  }
  return reduce_accumulators(accumulators);
}

void dequantize_row_avx2(QuantKind kind, const std::uint8_t* source,
                         float* destination, int cols) {
  const bool k_quant = kind == QuantKind::Q4_K || kind == QuantKind::Q6_K ||
                       kind == QuantKind::Q5_K;
  const bool legacy = kind == QuantKind::Q4_0 || kind == QuantKind::Q5_0 ||
                      kind == QuantKind::Q5_1 || kind == QuantKind::Q8_0;
  if (!k_quant && !legacy) {
    // Matches the scalar fallback below, which throws on unknown kinds
    // instead of decoding them as Q8_0.
    throw std::invalid_argument("dequantize_row: unknown QuantKind");
  }
  const int block = k_quant ? kKBlockElements : kQ8BlockElements;
  if (source == nullptr || destination == nullptr) {
    throw std::invalid_argument("dequantize_row: null buffer");
  }
  if (cols <= 0 || cols % block != 0) {
    throw std::invalid_argument("dequantize_row: cols not a whole block");
  }
  if (kind == QuantKind::Q4_K) {
    dequantize_q4_k_avx2(source, destination, cols);
    return;
  }
  if (kind == QuantKind::Q6_K) {
    dequantize_q6_k_avx2(source, destination, cols);
    return;
  }
  if (kind == QuantKind::Q5_0) {
    dequantize_q5_0_avx2(source, destination, cols);
    return;
  }
  if (kind == QuantKind::Q5_1) {
    dequantize_q5_1_avx2(source, destination, cols);
    return;
  }
  if (kind == QuantKind::Q5_K) {
    dequantize_q5_k_avx2(source, destination, cols);
    return;
  }
  // The other formats are not hot yet; the scalar path stays authoritative.
  dequantize_row(kind, source, destination, cols);
}

}  // namespace tge::cpu
