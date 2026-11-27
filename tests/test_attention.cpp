#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "harness.hpp"
#include "tge/cpu/kernels.hpp"
#include "tge/models/qwen2.hpp"

namespace {

std::vector<float> make_values(int count, std::uint32_t seed) {
  std::vector<float> values(static_cast<std::size_t>(count));
  std::uint32_t state = seed | 1u;
  for (int index = 0; index < count; ++index) {
    state = state * 1664525u + 1013904223u;
    values[static_cast<std::size_t>(index)] =
        (static_cast<float>((state >> 8) & 0xFFFFu) / 32768.0F - 1.0F) * 0.25F;
  }
  return values;
}

/// Quantizes one 32-value row slice to int8, mirroring the model store path
/// (max / 127, clamped to [-127, 127]).
float quantize_q8_values(const float* source, std::int8_t* destination) {
  float maximum = 0.0F;
  for (int index = 0; index < 32; ++index) {
    const float value = source[index] >= 0.0F ? source[index] : -source[index];
    maximum = maximum > value ? maximum : value;
  }
  const float scale = maximum / 127.0F;
  const float inverse = scale != 0.0F ? 1.0F / scale : 0.0F;
  for (int index = 0; index < 32; ++index) {
    const float scaled = source[index] * inverse;
    const float rounded = scaled >= 0.0F ? scaled + 0.5F : scaled - 0.5F;
    const int value = static_cast<int>(rounded);
    destination[index] = static_cast<std::int8_t>(
        value > 127 ? 127 : (value < -127 ? -127 : value));
  }
  return scale;
}

void quantize_q8_rows(const std::vector<float>& source, int stride,
                      std::vector<std::int8_t>& values,
                      std::vector<float>& scales) {
  const int rows = static_cast<int>(source.size() / stride);
  const int blocks = stride / 32;
  values.resize(source.size());
  scales.resize(static_cast<std::size_t>(rows) * blocks);
  for (int row = 0; row < rows; ++row) {
    for (int block = 0; block < blocks; ++block) {
      scales[static_cast<std::size_t>(row) * blocks + block] =
          quantize_q8_values(
              source.data() + static_cast<std::size_t>(row) * stride +
                  block * 32,
              values.data() + static_cast<std::size_t>(row) * stride +
                  block * 32);
    }
  }
}

}  // namespace

TGE_TEST(attention_avx2_matches_scalar) {
  // The vectorised path changes summation order and fuses multiply-add, so the
  // test is a differential against the scalar oracle, not an equality check.
  for (const int span : {1, 7, 64, 257}) {
    for (const int head_dim : {64, 96, 128}) {
      const int stride = head_dim;
      const std::vector<float> query = make_values(head_dim, 1u);
      const std::vector<float> keys = make_values(span * stride, 2u);
      const std::vector<float> values = make_values(span * stride, 3u);

      std::vector<float> scalar_scores(static_cast<std::size_t>(span));
      std::vector<float> vector_scores(static_cast<std::size_t>(span));
      std::vector<float> scalar_out(static_cast<std::size_t>(head_dim));
      std::vector<float> vector_out(static_cast<std::size_t>(head_dim));

      tge::cpu::AttentionArgs scalar_args;
      scalar_args.query = query.data();
      scalar_args.keys = keys.data();
      scalar_args.values = values.data();
      scalar_args.kv_stride = stride;
      scalar_args.span = span;
      scalar_args.head_dim = head_dim;
      scalar_args.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
      scalar_args.scores = scalar_scores.data();
      scalar_args.out = scalar_out.data();

      tge::cpu::AttentionArgs vector_args = scalar_args;
      vector_args.scores = vector_scores.data();
      vector_args.out = vector_out.data();

      tge::cpu::attention_head_scalar(scalar_args);
      tge::cpu::attention_head_avx2(vector_args);

      for (int index = 0; index < span; ++index) {
        TGE_CHECK_NEAR(scalar_scores[index], vector_scores[index], 1e-4);
      }
      for (int index = 0; index < head_dim; ++index) {
        TGE_CHECK_NEAR(scalar_out[index], vector_out[index], 1e-4);
      }
    }
  }
}

TGE_TEST(half_round_trip) {
  const float values[] = {0.0F, 1.0F, -1.0F, 0.5F, 2.0F, 1024.0F, 65504.0F};
  for (const float value : values) {
    const std::uint16_t half = tge::cpu::float_to_half(value);
    const float back = tge::cpu::half_to_float(half);
    TGE_CHECK_NEAR(value, back, std::max(std::fabs(value) * 0.001F, 1e-6F));
  }
  TGE_CHECK(tge::cpu::float_to_half(INFINITY) == 0x7C00u);
}

TGE_TEST(attention_half_matches_float) {
  for (const int span : {1, 7, 64, 257}) {
    for (const int head_dim : {64, 96, 128}) {
      const int stride = head_dim;
      const std::vector<float> query = make_values(head_dim, 7u);
      const std::vector<float> keys = make_values(span * stride, 8u);
      const std::vector<float> values = make_values(span * stride, 9u);
      std::vector<std::uint16_t> half_keys(keys.size());
      std::vector<std::uint16_t> half_values(values.size());
      for (std::size_t index = 0; index < keys.size(); ++index) {
        half_keys[index] = tge::cpu::float_to_half(keys[index]);
        half_values[index] = tge::cpu::float_to_half(values[index]);
      }

      std::vector<float> float_scores(static_cast<std::size_t>(span));
      std::vector<float> half_scores(static_cast<std::size_t>(span));
      std::vector<float> avx_scores(static_cast<std::size_t>(span));
      std::vector<float> float_out(static_cast<std::size_t>(head_dim));
      std::vector<float> half_out(static_cast<std::size_t>(head_dim));
      std::vector<float> avx_out(static_cast<std::size_t>(head_dim));

      tge::cpu::AttentionArgs base;
      base.query = query.data();
      base.kv_stride = stride;
      base.span = span;
      base.head_dim = head_dim;
      base.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));

      tge::cpu::AttentionArgs f32 = base;
      f32.keys = keys.data();
      f32.values = values.data();
      f32.scores = float_scores.data();
      f32.out = float_out.data();

      tge::cpu::AttentionArgs f16 = base;
      f16.half = true;
      f16.keys_half = half_keys.data();
      f16.values_half = half_values.data();
      f16.scores = half_scores.data();
      f16.out = half_out.data();

      tge::cpu::AttentionArgs avx = f16;
      avx.scores = avx_scores.data();
      avx.out = avx_out.data();

      tge::cpu::attention_head_scalar(f32);
      tge::cpu::attention_head_scalar(f16);
      tge::cpu::attention_head_avx2(avx);

      for (int index = 0; index < span; ++index) {
        TGE_CHECK_NEAR(half_scores[index], avx_scores[index], 1e-4);
        TGE_CHECK_NEAR(float_scores[index], half_scores[index], 5e-2);
      }
      for (int index = 0; index < head_dim; ++index) {
        TGE_CHECK_NEAR(half_out[index], avx_out[index], 1e-4);
        TGE_CHECK_NEAR(float_out[index], half_out[index], 5e-2);
      }
    }
  }
}
TGE_TEST(attention_group_avx2_matches_scalar) {
  for (const int count : {1, 7, 64, 257}) {
    for (const int group_heads : {1, 7}) {
      for (const int head_dim : {64, 96, 128}) {
        const int stride = head_dim;
        const std::vector<float> queries =
            make_values(group_heads * head_dim, 4u);
        const std::vector<float> keys = make_values(count * stride, 5u);
        const std::vector<float> values = make_values(count * stride, 6u);

        std::vector<float> scalar_maxima(static_cast<std::size_t>(group_heads));
        std::vector<float> vector_maxima(static_cast<std::size_t>(group_heads));
        std::vector<float> scalar_sums(static_cast<std::size_t>(group_heads));
        std::vector<float> vector_sums(static_cast<std::size_t>(group_heads));
        const std::size_t accumulators =
            static_cast<std::size_t>(group_heads) * head_dim;
        std::vector<float> scalar_acc(accumulators);
        std::vector<float> vector_acc(accumulators);

        tge::cpu::AttentionGroupArgs scalar_args;
        scalar_args.queries = queries.data();
        scalar_args.keys = keys.data();
        scalar_args.values = values.data();
        scalar_args.kv_stride = stride;
        scalar_args.count = count;
        scalar_args.head_dim = head_dim;
        scalar_args.group_heads = group_heads;
        scalar_args.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
        scalar_args.maxima = scalar_maxima.data();
        scalar_args.sums = scalar_sums.data();
        scalar_args.accumulators = scalar_acc.data();

        tge::cpu::AttentionGroupArgs vector_args = scalar_args;
        vector_args.maxima = vector_maxima.data();
        vector_args.sums = vector_sums.data();
        vector_args.accumulators = vector_acc.data();

        tge::cpu::attention_group_scalar(scalar_args);
        tge::cpu::attention_group_avx2(vector_args);

        for (int head = 0; head < group_heads; ++head) {
          TGE_CHECK_NEAR(scalar_maxima[head], vector_maxima[head], 1e-4);
          TGE_CHECK_NEAR(scalar_sums[head], vector_sums[head], 1e-4);
        }
        for (std::size_t index = 0; index < accumulators; ++index) {
          TGE_CHECK_NEAR(scalar_acc[index], vector_acc[index], 1e-4);
        }
      }
    }
  }
}

TGE_TEST(attention_group_half_matches_scalar_and_float) {
  // Coverage for the f16 KV branches of attention_group_scalar/avx2. The
  // existing group differential uses float KV only; attention_half_matches_float
  // covers only the single-head path. Here the group half branches are exercised
  // directly: scalar-half vs avx2-half must agree tightly, and both must track
  // the float result within the f16 quantization price.
  for (const int count : {1, 7, 64}) {
    for (const int group_heads : {1, 7}) {
      for (const int head_dim : {64, 96, 128}) {
        const int stride = head_dim;
        const std::vector<float> queries =
            make_values(group_heads * head_dim, 14u);
        const std::vector<float> keys = make_values(count * stride, 15u);
        const std::vector<float> values = make_values(count * stride, 16u);
        std::vector<std::uint16_t> half_keys(keys.size());
        std::vector<std::uint16_t> half_values(values.size());
        for (std::size_t i = 0; i < keys.size(); ++i) {
          half_keys[i] = tge::cpu::float_to_half(keys[i]);
          half_values[i] = tge::cpu::float_to_half(values[i]);
        }

        const std::size_t states = static_cast<std::size_t>(group_heads);
        const std::size_t accumulators =
            static_cast<std::size_t>(group_heads) * static_cast<std::size_t>(head_dim);
        std::vector<float> scalar_max(states), scalar_sum(states);
        std::vector<float> avx_max(states), avx_sum(states);
        std::vector<float> float_max(states), float_sum(states);
        std::vector<float> scalar_acc(accumulators), avx_acc(accumulators),
            float_acc(accumulators);

        tge::cpu::AttentionGroupArgs base;
        base.queries = queries.data();
        base.kv_stride = stride;
        base.count = count;
        base.head_dim = head_dim;
        base.group_heads = group_heads;
        base.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));

        tge::cpu::AttentionGroupArgs f32 = base;
        f32.keys = keys.data();
        f32.values = values.data();
        f32.maxima = float_max.data();
        f32.sums = float_sum.data();
        f32.accumulators = float_acc.data();

        tge::cpu::AttentionGroupArgs scalar_half = base;
        scalar_half.half = true;
        scalar_half.keys_half = half_keys.data();
        scalar_half.values_half = half_values.data();
        scalar_half.maxima = scalar_max.data();
        scalar_half.sums = scalar_sum.data();
        scalar_half.accumulators = scalar_acc.data();

        tge::cpu::AttentionGroupArgs avx_half = scalar_half;
        avx_half.maxima = avx_max.data();
        avx_half.sums = avx_sum.data();
        avx_half.accumulators = avx_acc.data();

        tge::cpu::attention_group_scalar(f32);
        tge::cpu::attention_group_scalar(scalar_half);
        tge::cpu::attention_group_avx2(avx_half);

        for (std::size_t h = 0; h < states; ++h) {
          // scalar-half vs avx2-half: same arithmetic, tight tolerance.
          TGE_CHECK_NEAR(scalar_max[h], avx_max[h], 1e-4);
          TGE_CHECK_NEAR(scalar_sum[h], avx_sum[h], 1e-4);
          // half vs float: f16 quantization price.
          TGE_CHECK_NEAR(float_max[h], scalar_max[h], 5e-2);
          TGE_CHECK_NEAR(float_sum[h], scalar_sum[h], 5e-2);
        }
        for (std::size_t i = 0; i < accumulators; ++i) {
          TGE_CHECK_NEAR(scalar_acc[i], avx_acc[i], 1e-4);
          TGE_CHECK_NEAR(float_acc[i], scalar_acc[i], 5e-2);
        }
      }
    }
  }
}

TGE_TEST(attention_i8_matches_float) {
  // Int8 KV prices a quantization (like --kv f16), so scalar-int8 agrees
  // with scalar-float loosely while the AVX2 int8 path must track its own
  // scalar oracle tightly.
  for (const int span : {1, 7, 64}) {
    for (const int head_dim : {64, 96, 128}) {
      const int stride = head_dim;
      const std::vector<float> query = make_values(head_dim, 10u);
      const std::vector<float> keys = make_values(span * stride, 11u);
      const std::vector<float> values = make_values(span * stride, 12u);
      std::vector<std::int8_t> q8_keys;
      std::vector<std::int8_t> q8_values;
      std::vector<float> key_scales;
      std::vector<float> value_scales;
      quantize_q8_rows(keys, stride, q8_keys, key_scales);
      quantize_q8_rows(values, stride, q8_values, value_scales);

      std::vector<float> float_scores(static_cast<std::size_t>(span));
      std::vector<float> int_scores(static_cast<std::size_t>(span));
      std::vector<float> avx_scores(static_cast<std::size_t>(span));
      std::vector<float> float_out(static_cast<std::size_t>(head_dim));
      std::vector<float> int_out(static_cast<std::size_t>(head_dim));
      std::vector<float> avx_out(static_cast<std::size_t>(head_dim));

      tge::cpu::AttentionArgs base;
      base.query = query.data();
      base.kv_stride = stride;
      base.span = span;
      base.head_dim = head_dim;
      base.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));

      tge::cpu::AttentionArgs f32 = base;
      f32.keys = keys.data();
      f32.values = values.data();
      f32.scores = float_scores.data();
      f32.out = float_out.data();

      tge::cpu::AttentionArgs i8 = base;
      i8.q8 = true;
      i8.keys_q8 = q8_keys.data();
      i8.values_q8 = q8_values.data();
      i8.keys_q8_scales = key_scales.data();
      i8.values_q8_scales = value_scales.data();
      i8.scores = int_scores.data();
      i8.out = int_out.data();

      tge::cpu::AttentionArgs avx = i8;
      avx.scores = avx_scores.data();
      avx.out = avx_out.data();

      tge::cpu::attention_head_scalar(f32);
      tge::cpu::attention_head_scalar(i8);
      tge::cpu::attention_head_avx2(avx);

      for (int index = 0; index < span; ++index) {
        TGE_CHECK_NEAR(int_scores[index], avx_scores[index], 1e-4);
        TGE_CHECK_NEAR(float_scores[index], int_scores[index], 5e-2);
      }
      for (int index = 0; index < head_dim; ++index) {
        TGE_CHECK_NEAR(int_out[index], avx_out[index], 1e-4);
        TGE_CHECK_NEAR(float_out[index], int_out[index], 5e-2);
      }
    }
  }
}

TGE_TEST(attention_group_i8_matches_float) {
  for (const int count : {1, 7, 64}) {
    for (const int group_heads : {1, 3}) {
      for (const int head_dim : {64, 96, 128}) {
        const int stride = head_dim;
        const std::vector<float> queries =
            make_values(group_heads * head_dim, 13u);
        const std::vector<float> keys = make_values(count * stride, 14u);
        const std::vector<float> values = make_values(count * stride, 15u);
        std::vector<std::int8_t> q8_keys;
        std::vector<std::int8_t> q8_values;
        std::vector<float> key_scales;
        std::vector<float> value_scales;
        quantize_q8_rows(keys, stride, q8_keys, key_scales);
        quantize_q8_rows(values, stride, q8_values, value_scales);

        std::vector<float> scalar_maxima(static_cast<std::size_t>(group_heads));
        std::vector<float> vector_maxima(static_cast<std::size_t>(group_heads));
        std::vector<float> scalar_sums(static_cast<std::size_t>(group_heads));
        std::vector<float> vector_sums(static_cast<std::size_t>(group_heads));
        std::vector<float> ref_sums(static_cast<std::size_t>(group_heads));
        const std::size_t accumulators =
            static_cast<std::size_t>(group_heads) * head_dim;
        std::vector<float> scalar_acc(accumulators);
        std::vector<float> vector_acc(accumulators);
        std::vector<float> ref_acc(accumulators);

        tge::cpu::AttentionGroupArgs base;
        base.queries = queries.data();
        base.kv_stride = stride;
        base.count = count;
        base.head_dim = head_dim;
        base.group_heads = group_heads;
        base.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));

        tge::cpu::AttentionGroupArgs f32 = base;
        f32.keys = keys.data();
        f32.values = values.data();
        f32.maxima = scalar_maxima.data();
        f32.sums = ref_sums.data();
        f32.accumulators = ref_acc.data();

        tge::cpu::AttentionGroupArgs i8 = base;
        i8.q8 = true;
        i8.keys_q8 = q8_keys.data();
        i8.values_q8 = q8_values.data();
        i8.keys_q8_scales = key_scales.data();
        i8.values_q8_scales = value_scales.data();
        i8.maxima = vector_maxima.data();
        i8.sums = vector_sums.data();
        i8.accumulators = vector_acc.data();

        tge::cpu::AttentionGroupArgs avx = i8;
        avx.maxima = scalar_maxima.data();
        avx.sums = scalar_sums.data();
        avx.accumulators = scalar_acc.data();

        tge::cpu::attention_group_scalar(f32);
        tge::cpu::attention_group_scalar(i8);
        tge::cpu::attention_group_avx2(avx);

        for (int head = 0; head < group_heads; ++head) {
          TGE_CHECK_NEAR(scalar_maxima[head], vector_maxima[head], 1e-4);
          TGE_CHECK_NEAR(ref_sums[head], vector_sums[head], 5e-2);
        }
        for (std::size_t index = 0; index < accumulators; ++index) {
          TGE_CHECK_NEAR(scalar_acc[index], vector_acc[index], 1e-4);
          TGE_CHECK_NEAR(ref_acc[index], vector_acc[index], 5e-2);
        }
      }
    }
  }
}

TGE_TEST(sparse_index_dense_when_short) {
  // At or below sink + window the builder returns the full range, so the
  // model keeps the exact dense path instead of a gathered copy.
  const tge::models::SparseConfig config{true, 4, 512, 4};
  for (const int span : {1, 7, 64, 516}) {
    const std::vector<int> kept = tge::models::build_sparse_index(span, config);
    TGE_CHECK(static_cast<int>(kept.size()) == span);
    for (int position = 0; position < span; ++position) {
      TGE_CHECK(kept[static_cast<std::size_t>(position)] == position);
    }
  }
  // Disabled config is always dense.
  const tge::models::SparseConfig off{false, 4, 512, 4};
  const std::vector<int> kept = tge::models::build_sparse_index(2048, off);
  TGE_CHECK(static_cast<int>(kept.size()) == 2048);
}

TGE_TEST(sparse_index_selects_sink_stride_window) {
  const tge::models::SparseConfig config{true, 4, 512, 4};
  for (const int span : {1024, 2048, 8192}) {
    const std::vector<int> kept = tge::models::build_sparse_index(span, config);
    TGE_CHECK(!kept.empty());
    // Sorted and strictly increasing (unique).
    for (std::size_t index = 1; index < kept.size(); ++index) {
      TGE_CHECK(kept[index] > kept[index - 1]);
    }
    TGE_CHECK(kept.front() == 0);
    TGE_CHECK(kept.back() == span - 1);
    // Sink head is identity.
    for (int position = 0; position < 4; ++position) {
      TGE_CHECK(kept[static_cast<std::size_t>(position)] == position);
    }
    // Window tail is identity.
    for (int position = 0; position < 512; ++position) {
      TGE_CHECK(kept[kept.size() - 512 + position] == span - 512 + position);
    }
    // Middle is every 4th position starting at the sink end.
    const int middle = span - 4 - 512;
    const int middle_kept = (middle + 4 - 1) / 4;
    TGE_CHECK(static_cast<int>(kept.size()) == 4 + middle_kept + 512);
    for (int index = 0; index < middle_kept; ++index) {
      TGE_CHECK(kept[static_cast<std::size_t>(4 + index)] == 4 + index * 4);
    }
  }
}

TGE_TEST(sparse_gather_matches_subset_reference) {
  // The model's sparse path gathers kept rows into compact buffers and runs
  // the unchanged scalar kernel over them. The reference below computes the
  // same subset attention directly, so the test catches gather offset bugs.
  const tge::models::SparseConfig config{true, 4, 64, 4};
  const int span = 600;
  const int head_dim = 64;
  const std::vector<float> query = make_values(head_dim, 21u);
  const std::vector<float> keys = make_values(span * head_dim, 22u);
  const std::vector<float> values = make_values(span * head_dim, 23u);
  const std::vector<int> kept = tge::models::build_sparse_index(span, config);
  TGE_CHECK(static_cast<int>(kept.size()) < span);

  std::vector<float> compact_keys(kept.size() * head_dim);
  std::vector<float> compact_values(kept.size() * head_dim);
  for (std::size_t index = 0; index < kept.size(); ++index) {
    const std::size_t row = static_cast<std::size_t>(kept[index]) * head_dim;
    std::copy(keys.begin() + row, keys.begin() + row + head_dim,
              compact_keys.begin() + index * head_dim);
    std::copy(values.begin() + row, values.begin() + row + head_dim,
              compact_values.begin() + index * head_dim);
  }

  std::vector<float> scores(kept.size());
  std::vector<float> out(head_dim);
  tge::cpu::AttentionArgs args;
  args.query = query.data();
  args.keys = compact_keys.data();
  args.values = compact_values.data();
  args.kv_stride = head_dim;
  args.span = static_cast<int>(kept.size());
  args.head_dim = head_dim;
  args.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
  args.scores = scores.data();
  args.out = out.data();
  tge::cpu::attention_head_scalar(args);

  // Direct reference over the same kept positions.
  float maximum = -INFINITY;
  std::vector<float> raw(kept.size());
  for (std::size_t index = 0; index < kept.size(); ++index) {
    const std::size_t row = static_cast<std::size_t>(kept[index]) * head_dim;
    float product = 0.0F;
    for (int axis = 0; axis < head_dim; ++axis) {
      product += query[axis] * keys[row + axis];
    }
    raw[index] = product * args.scale;
    maximum = std::max(maximum, raw[index]);
  }
  float total = 0.0F;
  for (float value : raw) {
    total += std::exp(value - maximum);
  }
  for (int axis = 0; axis < head_dim; ++axis) {
    float expected = 0.0F;
    for (std::size_t index = 0; index < kept.size(); ++index) {
      const std::size_t row = static_cast<std::size_t>(kept[index]) * head_dim;
      expected += std::exp(raw[index] - maximum) / total *
                  values[row + axis];
    }
    TGE_CHECK_NEAR(out[axis], expected, 1e-4);
  }
}

TGE_TEST(static_sparse_matches_gather_bit_exact) {
  // The no-gather kernel reads kept rows in place with the native stride
  // instead of memcpys into compact buffers. Arithmetic and kept order are
  // identical to gather+dense, so outputs must match bit-for-bit (exact
  // equality, not tolerance) on engaged spans.
  const tge::models::SparseConfig config{true, 16, 512, 4};
  for (const int span : {600, 1024, 2048}) {
    const int head_dim = 128;
    const std::vector<float> query = make_values(head_dim, 31u);
    const std::vector<float> keys =
        make_values(span * head_dim, 32u + static_cast<std::uint32_t>(span));
    const std::vector<float> values =
        make_values(span * head_dim, 33u + static_cast<std::uint32_t>(span));
    const std::vector<int> kept =
        tge::models::build_sparse_index(span, config);

    // Reference arm: gather + dense AVX2 kernel (today's production path).
    std::vector<float> compact_keys(kept.size() * head_dim);
    std::vector<float> compact_values(kept.size() * head_dim);
    for (std::size_t index = 0; index < kept.size(); ++index) {
      const std::size_t row = static_cast<std::size_t>(kept[index]) * head_dim;
      std::copy(keys.begin() + row, keys.begin() + row + head_dim,
                compact_keys.begin() + index * head_dim);
      std::copy(values.begin() + row, values.begin() + row + head_dim,
                compact_values.begin() + index * head_dim);
    }
    std::vector<float> gather_scores(kept.size());
    std::vector<float> gather_out(head_dim);
    tge::cpu::AttentionArgs gather_args;
    gather_args.query = query.data();
    gather_args.keys = compact_keys.data();
    gather_args.values = compact_values.data();
    gather_args.kv_stride = head_dim;
    gather_args.span = static_cast<int>(kept.size());
    gather_args.head_dim = head_dim;
    gather_args.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    gather_args.scores = gather_scores.data();
    gather_args.out = gather_out.data();
    tge::cpu::attention_head_avx2(gather_args);

    // Strided arm: native stride, full span, same kept order.
    std::vector<float> strided_scores(kept.size());
    std::vector<float> strided_out(head_dim);
    tge::cpu::AttentionArgs strided_args;
    strided_args.query = query.data();
    strided_args.keys = keys.data();
    strided_args.values = values.data();
    strided_args.kv_stride = head_dim;
    strided_args.span = span;
    strided_args.head_dim = head_dim;
    strided_args.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    strided_args.scores = strided_scores.data();
    strided_args.out = strided_out.data();
    tge::cpu::attention_head_static_sparse_avx2(
        strided_args, config.sink, config.window, config.stride);

    for (int axis = 0; axis < head_dim; ++axis) {
      if (gather_out[axis] != strided_out[axis]) {
        std::fprintf(stderr,
                     "    static sparse mismatch: span=%d axis=%d "
                     "gather=%a strided=%a\n",
                     span, axis, static_cast<double>(gather_out[axis]),
                     static_cast<double>(strided_out[axis]));
        tgetest::fail("static sparse bit-exact", __FILE__, __LINE__);
      }
    }
  }
}

TGE_TEST(auto_kv_half_threshold) {
  static_assert(tge::models::Qwen2::kAutoKvHalfContext == 512,
                "auto tier boundary moved; update the ladder test");
  TGE_CHECK(tge::models::Qwen2::auto_kv_half(0));
  TGE_CHECK(!tge::models::Qwen2::auto_kv_half(1));
  TGE_CHECK(!tge::models::Qwen2::auto_kv_half(511));
  TGE_CHECK(!tge::models::Qwen2::auto_kv_half(512));
  TGE_CHECK(tge::models::Qwen2::auto_kv_half(513));
  TGE_CHECK(tge::models::Qwen2::auto_kv_half(1024));
  TGE_CHECK(tge::models::Qwen2::auto_kv_half(4096));
  TGE_CHECK(tge::models::Qwen2::auto_kv_half(32768));
}

TGE_TEST(static_sparse_fp16_matches_gather_bit_exact) {
  // f16-KV twin of the no-gather differential: strided reads with on-load
  // cvt must equal gather+dense-half bit-for-bit on the same kept set.
  // Patterns are normals via float_to_half (production weight range).
  const tge::models::SparseConfig config{true, 16, 512, 4};
  for (const int span : {600, 1024, 2048}) {
    const int head_dim = 128;
    const std::vector<float> query = make_values(head_dim, 41u);
    const std::vector<float> keys_f =
        make_values(span * head_dim, 42u + static_cast<std::uint32_t>(span));
    const std::vector<float> values_f =
        make_values(span * head_dim, 43u + static_cast<std::uint32_t>(span));
    std::vector<std::uint16_t> keys(span * head_dim);
    std::vector<std::uint16_t> values(span * head_dim);
    for (std::size_t i = 0; i < keys.size(); ++i) {
      keys[i] = tge::cpu::float_to_half(keys_f[i]);
      values[i] = tge::cpu::float_to_half(values_f[i]);
    }
    const std::vector<int> kept =
        tge::models::build_sparse_index(span, config);

    std::vector<std::uint16_t> compact_keys(kept.size() * head_dim);
    std::vector<std::uint16_t> compact_values(kept.size() * head_dim);
    for (std::size_t index = 0; index < kept.size(); ++index) {
      const std::size_t row = static_cast<std::size_t>(kept[index]) * head_dim;
      std::copy(keys.begin() + row, keys.begin() + row + head_dim,
                compact_keys.begin() + index * head_dim);
      std::copy(values.begin() + row, values.begin() + row + head_dim,
                compact_values.begin() + index * head_dim);
    }
    std::vector<float> gather_scores(kept.size());
    std::vector<float> gather_out(head_dim);
    tge::cpu::AttentionArgs gather_args;
    gather_args.query = query.data();
    gather_args.half = true;
    gather_args.keys_half = compact_keys.data();
    gather_args.values_half = compact_values.data();
    gather_args.kv_stride = head_dim;
    gather_args.span = static_cast<int>(kept.size());
    gather_args.head_dim = head_dim;
    gather_args.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    gather_args.scores = gather_scores.data();
    gather_args.out = gather_out.data();
    tge::cpu::attention_head_avx2(gather_args);

    std::vector<float> strided_scores(kept.size());
    std::vector<float> strided_out(head_dim);
    tge::cpu::AttentionArgs strided_args;
    strided_args.query = query.data();
    strided_args.half = true;
    strided_args.keys_half = keys.data();
    strided_args.values_half = values.data();
    strided_args.kv_stride = head_dim;
    strided_args.span = span;
    strided_args.head_dim = head_dim;
    strided_args.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    strided_args.scores = strided_scores.data();
    strided_args.out = strided_out.data();
    tge::cpu::attention_head_static_sparse_fp16_avx2(
        strided_args, config.sink, config.window, config.stride);

    for (int axis = 0; axis < head_dim; ++axis) {
      if (gather_out[axis] != strided_out[axis]) {
        std::fprintf(stderr,
                     "    static sparse f16: span=%d axis=%d "
                     "gather=%a strided=%a\n",
                     span, axis, static_cast<double>(gather_out[axis]),
                     static_cast<double>(strided_out[axis]));
        tgetest::fail("static sparse f16 bit-exact", __FILE__, __LINE__);
      }
    }
  }
}

TGE_TEST(attention_rejects_bad_shapes) {
  // Regression: stride<head_dim read overlapping rows, half+q8 was
  // ambiguous, and q8 with a ragged width read the wrong scale row —
  // all silently. Both ISAs must fail loudly instead.
  const int head_dim = 64;
  const int stride = 64;
  const int span = 4;
  const std::vector<float> query = make_values(head_dim, 1u);
  const std::vector<float> keys = make_values(span * stride, 2u);
  const std::vector<float> values = make_values(span * stride, 3u);
  std::vector<float> scores(static_cast<std::size_t>(span));
  std::vector<float> out(static_cast<std::size_t>(head_dim));
  auto valid = [&]() {
    tge::cpu::AttentionArgs args;
    args.query = query.data();
    args.keys = keys.data();
    args.values = values.data();
    args.kv_stride = stride;
    args.span = span;
    args.head_dim = head_dim;
    args.scores = scores.data();
    args.out = out.data();
    return args;
  };
  auto throws_both = [&](tge::cpu::AttentionArgs args) {
    bool threw_scalar = false;
    try {
      tge::cpu::attention_head_scalar(args);
    } catch (...) {
      threw_scalar = true;
    }
    bool threw_avx2 = false;
    try {
      tge::cpu::attention_head_avx2(args);
    } catch (...) {
      threw_avx2 = true;
    }
    return threw_scalar && threw_avx2;
  };
  {  // span 0: softmax over nothing (1/0) is not a defined result.
    auto args = valid();
    args.span = 0;
    TGE_CHECK(throws_both(args));
  }
  {  // stride below head_dim: rows overlap.
    auto args = valid();
    args.kv_stride = head_dim - 1;
    TGE_CHECK(throws_both(args));
  }
  {  // null query.
    auto args = valid();
    args.query = nullptr;
    TGE_CHECK(throws_both(args));
  }
  {  // half and q8 together: which buffer wins is undefined.
    auto args = valid();
    args.half = true;
    args.q8 = true;
    TGE_CHECK(throws_both(args));
  }
  {  // q8 with a ragged width: scale blocks misalign.
    auto args = valid();
    args.q8 = true;
    args.head_dim = 48;
    TGE_CHECK(throws_both(args));
  }
}

TGE_TEST(attention_block_matches_head_path) {
  constexpr int kTokens = 4;
  constexpr int kStart = 4;
  constexpr int kContext = 16;
  constexpr int kHeads = 2;
  constexpr int kDim = 32;
  constexpr int kQueryStride = kHeads * kDim;
  constexpr int kScoreStride = kHeads * kContext;
  std::uint32_t state = 777u;
  const auto next = [&]() {
    state = state * 1664525u + 1013904223u;
    return (static_cast<float>((state >> 8) & 0xFFFFu) / 32768.0F - 1.0F) * 0.5F;
  };
  std::vector<float> queries(static_cast<std::size_t>(kTokens) * kQueryStride);
  std::vector<float> keys(static_cast<std::size_t>(kContext) * kDim);
  std::vector<float> values(static_cast<std::size_t>(kContext) * kDim);
  for (float& value : queries) value = next();
  for (float& value : keys) value = next();
  for (float& value : values) value = next();
  std::vector<std::uint16_t> keys_half(keys.size());
  std::vector<std::uint16_t> values_half(values.size());
  for (std::size_t index = 0; index < keys.size(); ++index) {
    keys_half[index] = tge::cpu::float_to_half(keys[index]);
    values_half[index] = tge::cpu::float_to_half(values[index]);
  }

  const auto run_case = [&](bool half) {
    std::vector<float> ref_scores(
        static_cast<std::size_t>(kTokens) * kHeads * kContext, 0.0F);
    std::vector<float> ref_out(
        static_cast<std::size_t>(kTokens) * kQueryStride, 0.0F);
    for (int token = 0; token < kTokens; ++token) {
      for (int head = 0; head < kHeads; ++head) {
        tge::cpu::AttentionArgs args;
        args.query = queries.data() +
                     static_cast<std::size_t>(token) * kQueryStride +
                     static_cast<std::size_t>(head) * kDim;
        args.kv_stride = kDim;
        args.span = kStart + token + 1;
        args.head_dim = kDim;
        args.scale = 1.0F / std::sqrt(static_cast<float>(kDim));
        args.scores = ref_scores.data() +
                      static_cast<std::size_t>(token * kHeads + head) *
                          kContext;
        args.out = ref_out.data() +
                   static_cast<std::size_t>(token) * kQueryStride +
                   static_cast<std::size_t>(head) * kDim;
        if (half) {
          args.half = true;
          args.keys_half = keys_half.data();
          args.values_half = values_half.data();
        } else {
          args.keys = keys.data();
          args.values = values.data();
        }
        tge::cpu::attention_head_avx2(args);
      }
    }

    std::vector<float> blk_scores(
        static_cast<std::size_t>(kTokens) * kHeads * kContext, 0.0F);
    std::vector<float> blk_out(
        static_cast<std::size_t>(kTokens) * kQueryStride, 0.0F);
    tge::cpu::AttentionBlockArgs block;
    block.queries = queries.data();
    if (half) {
      block.half = true;
      block.keys_half = keys_half.data();
      block.values_half = values_half.data();
    } else {
      block.keys = keys.data();
      block.values = values.data();
    }
    block.tokens = kTokens;
    block.start_position = kStart;
    block.head_dim = kDim;
    block.kv_stride = kDim;
    block.kv_head_offset = 0;
    block.query_stride = kQueryStride;
    block.score_stride = kScoreStride;
    block.context = kContext;
    block.scale = 1.0F / std::sqrt(static_cast<float>(kDim));
    block.scores = blk_scores.data();
    block.out = blk_out.data();
    for (int head = 0; head < kHeads; ++head) {
      tge::cpu::AttentionBlockArgs per_head = block;
      per_head.scores =
          block.scores + static_cast<std::size_t>(head) * kContext;
      tge::cpu::attention_block_head_avx2(per_head, head);
    }

    for (int token = 0; token < kTokens; ++token) {
      const int span = kStart + token + 1;
      for (int head = 0; head < kHeads; ++head) {
        const std::size_t score_base =
            static_cast<std::size_t>(token * kHeads + head) * kContext;
        float ref_sum = 0.0F;
        for (int index = 0; index < span; ++index) {
          ref_sum += ref_scores[score_base + index];
        }
        TGE_CHECK(ref_sum > 0.0F);
        for (int index = 0; index < span; ++index) {
          TGE_CHECK_NEAR(blk_scores[score_base + index],
                         ref_scores[score_base + index] / ref_sum, 1e-4F);
        }
        const std::size_t out_base =
            static_cast<std::size_t>(token) * kQueryStride +
            static_cast<std::size_t>(head) * kDim;
        for (int index = 0; index < kDim; ++index) {
          TGE_CHECK_NEAR(blk_out[out_base + index], ref_out[out_base + index],
                         1e-4F);
        }
      }
    }
  };

  run_case(false);
  run_case(true);
}