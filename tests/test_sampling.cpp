#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "harness.hpp"
#include "tge/cpu/kernels.hpp"
#include "tge/models/qwen2.hpp"
#include "tge/models/sampling.hpp"

namespace {

struct Scratch {
  std::vector<float> scores;
  std::vector<int> order;
  std::uint32_t state = 12345u;
};

int draw(Scratch& scratch, const float* logits, int count,
         const tge::models::SamplingParams& params,
         const std::vector<int>& history = {}) {
  return tge::models::sample_token(logits, count, params, history.data(),
                                   static_cast<int>(history.size()),
                                   scratch.scores, scratch.order,
                                   scratch.state);
}

}  // namespace

TGE_TEST(sampling_temperature_zero_is_greedy) {
  const float logits[4] = {0.5F, 3.25F, -1.0F, 2.0F};
  tge::models::SamplingParams params;  // defaults: greedy
  Scratch scratch;
  for (int attempt = 0; attempt < 8; ++attempt) {
    TGE_CHECK(draw(scratch, logits, 4, params) == 1);
  }
}

TGE_TEST(sampling_top_k_one_is_greedy_at_any_temperature) {
  const float logits[4] = {0.5F, 3.25F, -1.0F, 2.0F};
  tge::models::SamplingParams params;
  params.temperature = 1.0F;
  params.top_k = 1;
  Scratch scratch;
  for (int attempt = 0; attempt < 8; ++attempt) {
    TGE_CHECK(draw(scratch, logits, 4, params) == 1);
  }
}

TGE_TEST(sampling_is_deterministic_for_a_seed) {
  const float logits[5] = {1.0F, 1.0F, 1.0F, 1.0F, 1.0F};
  tge::models::SamplingParams params;
  params.temperature = 1.0F;

  Scratch first;
  Scratch second;
  first.state = 987654321u;
  second.state = 987654321u;
  for (int step = 0; step < 32; ++step) {
    TGE_CHECK(draw(first, logits, 5, params) == draw(second, logits, 5, params));
  }
}

TGE_TEST(sampling_top_p_keeps_the_dominant_token) {
  // One token holds almost all of the mass, so a 0.5 nucleus must always
  // return it regardless of the random draw.
  const float logits[3] = {8.0F, 0.0F, 0.0F};
  tge::models::SamplingParams params;
  params.temperature = 1.0F;
  params.top_p = 0.5F;
  Scratch scratch;
  for (int attempt = 0; attempt < 64; ++attempt) {
    TGE_CHECK(draw(scratch, logits, 3, params) == 0);
  }
}

TGE_TEST(sampling_min_p_drops_the_tail) {
  const float logits[3] = {8.0F, 0.0F, 0.0F};
  tge::models::SamplingParams params;
  params.temperature = 1.0F;
  params.min_p = 0.5F;
  Scratch scratch;
  for (int attempt = 0; attempt < 64; ++attempt) {
    TGE_CHECK(draw(scratch, logits, 3, params) == 0);
  }
}

TGE_TEST(repetition_penalty_pushes_down_seen_tokens) {
  const float logits[3] = {5.0F, 4.0F, 0.0F};
  tge::models::SamplingParams params;
  params.repeat_penalty = 2.0F;

  Scratch scratch;
  TGE_CHECK(draw(scratch, logits, 3, params) == 0);

  // 5.0 / 2.0 = 2.5, which is now below 4.0.
  const std::vector<int> history = {0};
  TGE_CHECK(draw(scratch, logits, 3, params, history) == 1);
}

TGE_TEST(sampling_handles_a_single_token_vocabulary) {
  const float logits[1] = {-12.0F};
  tge::models::SamplingParams params;
  params.temperature = 0.7F;
  Scratch scratch;
  TGE_CHECK(draw(scratch, logits, 1, params) == 0);
}

TGE_TEST(sampling_top_p_does_not_reward_the_excluded_tail) {
  // p = (0.50, 0.30, 0.15, 0.05); top-p 0.9 keeps the first three, whose
  // renormalised masses are (0.5263, 0.3158, 0.1579, 0). The excluded tail must
  // get zero, not be handed to the weakest kept token.
  const float logits[4] = {std::log(0.50F), std::log(0.30F),
                           std::log(0.15F), std::log(0.05F)};
  tge::models::SamplingParams params;
  params.temperature = 1.0F;
  params.top_p = 0.9F;

  Scratch scratch;
  const int draws = 50000;
  int counts[4] = {0, 0, 0, 0};
  for (int attempt = 0; attempt < draws; ++attempt) {
    counts[draw(scratch, logits, 4, params)] += 1;
  }

  TGE_CHECK(counts[3] == 0);
  TGE_CHECK_NEAR(static_cast<double>(counts[0]) / draws, 0.5263, 0.02);
  TGE_CHECK_NEAR(static_cast<double>(counts[2]) / draws, 0.1579, 0.02);
}

TGE_TEST(repetition_penalty_applies_once_per_distinct_token) {
  const float logits[2] = {2.0F, 0.0F};
  tge::models::SamplingParams params;
  params.repeat_penalty = 1.1F;

  const std::vector<int> history(10, 0);
  Scratch scratch;
  // One penalty leaves 2.0 / 1.1 = 1.82, still above zero. Compounding per
  // occurrence would leave 0.77 and pick the other token.
  TGE_CHECK(draw(scratch, logits, 2, params, history) == 0);
}

TGE_TEST(repetition_penalty_uses_one_recent_occurrence) {
  const float logits[2] = {2.0F, 1.9F};
  tge::models::SamplingParams params;
  params.repeat_penalty = 1.05F;
  params.penalty_window = 1;

  const std::vector<int> history(10, 0);
  Scratch scratch;
  // Only the newest occurrence is in the window and it is penalised once:
  // 2.0 / 1.05 = 1.905 > 1.9. Compounding over the history would pick token 1.
  TGE_CHECK(draw(scratch, logits, 2, params, history) == 0);
}

TGE_TEST(repetition_penalty_matches_distinct_history_reference) {
  constexpr int count = 257;
  std::vector<int> history(270);
  for (int i = 0; i < static_cast<int>(history.size()); ++i) {
    // Repeated valid ids, plus negative and out-of-range ids.
    history[static_cast<std::size_t>(i)] =
        i % 11 == 0 ? -1 : (i % 13 == 0 ? count : (i * 97 % 29));
  }
  for (const int window : {0, 1, 4, 63, 64, 65, 256, 400}) {
    for (const float penalty : {0.5F, 1.0F, 1.1F}) {
      tge::models::SamplingParams params;
      params.penalty_window = window;
      params.repeat_penalty = penalty;
      std::vector<float> expected(count);
      for (int i = 0; i < count; ++i) {
        expected[static_cast<std::size_t>(i)] = (i % 9 - 4) * 0.25F;
      }
      expected[0] = -0.0F;
      auto actual = expected;
      const int begin = window > 0
                            ? std::max(0, static_cast<int>(history.size()) - window)
                            : 0;
      if (penalty != 1.0F) {
        std::vector<int> visited;
        for (int i = static_cast<int>(history.size()) - 1; i >= begin; --i) {
          const int token = history[static_cast<std::size_t>(i)];
          if (token < 0 || token >= count ||
              std::find(visited.begin(), visited.end(), token) != visited.end()) {
            continue;
          }
          visited.push_back(token);
          float& value = expected[static_cast<std::size_t>(token)];
          value = value > 0.0F ? value / penalty : value * penalty;
        }
      }
      tge::models::apply_repeat_penalty(actual, count, params, history.data(),
                                        static_cast<int>(history.size()));
      TGE_CHECK(std::memcmp(actual.data(), expected.data(),
                            count * sizeof(float)) == 0);
    }
  }
}

TGE_TEST(repetition_penalty_handles_colliding_token_ids) {
  constexpr int count = 16384;
  std::vector<int> history;
  for (int token = 0; token < count && history.size() < 64; ++token) {
    if ((static_cast<std::uint32_t>(token) * 2654435769u >> 25) == 0) {
      history.push_back(token);
    }
  }
  TGE_REQUIRE(history.size() == 64);
  tge::models::SamplingParams params;
  params.repeat_penalty = 2.0F;
  std::vector<float> scores(count, 4.0F);
  tge::models::apply_repeat_penalty(scores, count, params, history.data(),
                                    static_cast<int>(history.size()));
  for (int token = 0; token < count; ++token) {
    const bool present = std::find(history.begin(), history.end(), token) != history.end();
    TGE_CHECK(scores[static_cast<std::size_t>(token)] == (present ? 2.0F : 4.0F));
  }
}

TGE_TEST(sampling_top_p_lowers_the_floor_for_its_nucleus) {
  // The 1 - top_p floor holds only 80% of the mass here, so the nucleus reaches
  // below it. The candidate floor must be lowered; a full sort would also be
  // correct, but this covers the lowering path.
  const float probabilities[9] = {0.20F, 0.18F, 0.16F, 0.14F, 0.12F,
                                  0.08F, 0.06F, 0.04F, 0.02F};
  float logits[9];
  for (int index = 0; index < 9; ++index) {
    logits[index] = std::log(probabilities[index]);
  }

  tge::models::SamplingParams params;
  params.temperature = 1.0F;
  params.top_p = 0.9F;

  Scratch scratch;
  const int draws = 100000;
  int counts[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int attempt = 0; attempt < draws; ++attempt) {
    counts[draw(scratch, logits, 9, params)] += 1;
  }

  // The nucleus is the first seven entries, renormalised to 0.94.
  TGE_CHECK(counts[7] == 0);
  TGE_CHECK(counts[8] == 0);
  TGE_CHECK_NEAR(static_cast<double>(counts[0]) / draws, 0.20 / 0.94, 0.01);
  TGE_CHECK_NEAR(static_cast<double>(counts[6]) / draws, 0.06 / 0.94, 0.01);
}

TGE_TEST(softmax_helper_matches_hand_computation) {
  // Engine convention (shared with the no-cut path): out holds the raw
  // exp((v - max) / T) values and the return is their sum; callers
  // normalize by the sum instead of paying a second pass.
  const float logits[3] = {1.0F, 2.0F, 3.0F};
  float probs[3] = {0.0F, 0.0F, 0.0F};
  const float total = tge::models::softmax_probabilities(logits, 3, 1.0F, probs);
  const double e0 = std::exp(-2.0);
  const double e1 = std::exp(-1.0);
  const double e2 = 1.0;
  const double sum = e0 + e1 + e2;
  TGE_CHECK_NEAR(probs[0], e0, 1e-6);
  TGE_CHECK_NEAR(probs[1], e1, 1e-6);
  TGE_CHECK_NEAR(probs[2], e2, 1e-6);
  TGE_CHECK_NEAR(total, sum, 1e-5);
}

TGE_TEST(categorical_sample_matches_no_cut_scan) {
  // Same probabilities through both doors, same seed: identical draws, so
  // the extraction did not disturb the no-cut path it shares code with.
  const float logits[4] = {0.5F, 3.25F, -1.0F, 2.0F};
  tge::models::SamplingParams params;
  params.temperature = 1.0F;

  Scratch via_sampler;
  via_sampler.state = 424242u;
  float probs[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  tge::models::softmax_probabilities(logits, 4, 1.0F, probs);
  std::uint32_t direct_state = 424242u;
  for (int step = 0; step < 32; ++step) {
    const int expected = draw(via_sampler, logits, 4, params);
    const int direct =
        tge::models::categorical_sample(probs, 4, direct_state);
    TGE_CHECK(direct == expected);
  }
}

TGE_TEST(speculative_accept_rate_matches_draft_probability) {
  // q[draft] = 0.35: about 35% of trials accept, within statistical noise.
  const float probs[4] = {0.35F, 0.30F, 0.25F, 0.10F};
  std::uint32_t state = 0x12345678u;
  const int trials = 20000;
  int accepted = 0;
  for (int trial = 0; trial < trials; ++trial) {
    if (tge::models::speculative_accept(probs, 4, 0, state).accepted) {
      ++accepted;
    }
  }
  TGE_CHECK_NEAR(static_cast<double>(accepted) / trials, 0.35, 0.02);
}

TGE_TEST(speculative_rejection_resamples_the_renormalised_tail) {
  // Draft token 0 holds q = 0.2; conditional on rejection the resample must
  // follow (0.3, 0.5) over tokens 1..2 renormalised to (0.375, 0.625) and
  // never return the draft token itself.
  const float probs[3] = {0.2F, 0.3F, 0.5F};
  std::uint32_t state = 0x87654321u;
  const int trials = 40000;
  int resamples[3] = {0, 0, 0};
  int rejections = 0;
  for (int trial = 0; trial < trials; ++trial) {
    const tge::models::SpeculativeVerdict verdict =
        tge::models::speculative_accept(probs, 3, 0, state);
    if (!verdict.accepted) {
      ++rejections;
      resamples[verdict.token] += 1;
    }
  }
  TGE_CHECK(rejections > 0);
  TGE_CHECK(resamples[0] == 0);
  TGE_CHECK_NEAR(static_cast<double>(resamples[1]) / rejections, 0.375, 0.02);
  TGE_CHECK_NEAR(static_cast<double>(resamples[2]) / rejections, 0.625, 0.02);
}

TGE_TEST(speculative_accept_rejects_bad_arguments_safely) {
  const float probs[2] = {0.5F, 0.5F};
  std::uint32_t state = 1u;
  TGE_CHECK(!tge::models::speculative_accept(nullptr, 2, 0, state).accepted);
  TGE_CHECK(!tge::models::speculative_accept(probs, 0, 0, state).accepted);
  TGE_CHECK(!tge::models::speculative_accept(probs, 2, -1, state).accepted);
  TGE_CHECK(!tge::models::speculative_accept(probs, 2, 2, state).accepted);
}

TGE_TEST(sampler_exp_avx2_matches_scalar) {
  // Random logits in [-3, 3]; the shared Cephes exp holds ~1e-6 relative,
  // so 1e-4 absolute on probabilities is generous but guards regressions.
  std::uint32_t state = 0x5EED5EEDu;
  const auto next = [&state]() {
    state = state * 1664525u + 1013904223u;
    return state;
  };
  for (const int count : {1, 7, 32, 1519}) {
    std::vector<float> logits(static_cast<std::size_t>(count));
    for (int index = 0; index < count; ++index) {
      logits[static_cast<std::size_t>(index)] =
          static_cast<float>(static_cast<int>((next() >> 9) & 0xFFFFu) - 32768) /
          10922.0F;
    }
    std::vector<float> scalar(static_cast<std::size_t>(count));
    std::vector<float> vectorised(static_cast<std::size_t>(count));
    const float total_scalar = tge::cpu::softmax_exp_scalar(
        logits.data(), count, 0.8F, scalar.data());
    const float total_vector = tge::cpu::softmax_exp_avx2(
        logits.data(), count, 0.8F, vectorised.data());
    TGE_CHECK_NEAR(total_vector, total_scalar,
                   1e-4 * (1.0 + (total_scalar >= 0 ? total_scalar : -total_scalar)));
    for (int index = 0; index < count; ++index) {
      TGE_CHECK_NEAR(vectorised[static_cast<std::size_t>(index)],
                     scalar[static_cast<std::size_t>(index)], 1e-4F);
    }
  }
}

TGE_TEST(sampled_no_cut_matches_expected_histogram) {
  // Chi-square-style gate for the vectorised sampler exp: 8-way distribution
  // over 100k draws must land in every bin up to the usual counting noise.
  // If the exp approximation ever biased a bin, this is where it shows.
  const float probabilities[8] = {0.30F, 0.22F, 0.16F, 0.12F,
                                  0.08F, 0.06F, 0.04F, 0.02F};
  float logits[8];
  for (int index = 0; index < 8; ++index) {
    logits[index] = std::log(probabilities[index]);
  }
  tge::models::SamplingParams params;
  params.temperature = 1.0F;

  Scratch scratch;
  scratch.state = 0xC10C1ABu;
  const int draws = 100000;
  int counts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int attempt = 0; attempt < draws; ++attempt) {
    counts[draw(scratch, logits, 8, params)] += 1;
  }
  for (int index = 0; index < 8; ++index) {
    TGE_CHECK_NEAR(static_cast<double>(counts[index]) / draws,
                   probabilities[index], 0.01);
  }
}

TGE_TEST(qwen2_argmax_rejects_null_and_empty) {
  // Regression: argmax dereferenced values[0] with no null/count guard.
  bool threw_null = false;
  try {
    (void)tge::models::Qwen2::argmax(nullptr, 4);
  } catch (...) {
    threw_null = true;
  }
  TGE_CHECK(threw_null);
  const float values[3] = {0.1F, 0.9F, 0.5F};
  bool threw_empty = false;
  try {
    (void)tge::models::Qwen2::argmax(values, 0);
  } catch (...) {
    threw_empty = true;
  }
  TGE_CHECK(threw_empty);
  TGE_CHECK(tge::models::Qwen2::argmax(values, 3) == 1);
}

TGE_TEST(sampling_rejects_invalid_params) {
  // Regression: NaN/out-of-range sampling params degraded silently into
  // biased draws (NaN temperature, top_k=-1 disabling vs error, top_p=1.5
  // disabling vs error, min_p=2.0 greedy fallback, penalty<=0 no-op).
  const float logits[4] = {0.5F, 3.25F, -1.0F, 2.0F};
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  auto throws = [&](tge::models::SamplingParams params) {
    Scratch scratch;
    try {
      draw(scratch, logits, 4, params);
    } catch (const std::invalid_argument&) {
      return true;
    } catch (...) {
      return true;
    }
    return false;
  };
  tge::models::SamplingParams params;
  params.top_k = -1;
  TGE_CHECK(throws(params));
  params = tge::models::SamplingParams{};
  params.top_p = 1.5F;
  TGE_CHECK(throws(params));
  params = tge::models::SamplingParams{};
  params.top_p = -0.5F;
  TGE_CHECK(throws(params));
  params = tge::models::SamplingParams{};
  params.top_p = nan;
  TGE_CHECK(throws(params));
  params = tge::models::SamplingParams{};
  params.min_p = 2.0F;
  TGE_CHECK(throws(params));
  params = tge::models::SamplingParams{};
  params.min_p = nan;
  TGE_CHECK(throws(params));
  params = tge::models::SamplingParams{};
  params.temperature = nan;
  TGE_CHECK(throws(params));
  params = tge::models::SamplingParams{};
  params.temperature = inf;
  TGE_CHECK(throws(params));
  params = tge::models::SamplingParams{};
  params.temperature = -0.5F;
  TGE_CHECK(throws(params));
  params = tge::models::SamplingParams{};
  params.repeat_penalty = 0.0F;
  TGE_CHECK(throws(params));
  params = tge::models::SamplingParams{};
  params.repeat_penalty = -2.0F;
  TGE_CHECK(throws(params));
  params = tge::models::SamplingParams{};
  params.repeat_penalty = nan;
  TGE_CHECK(throws(params));
  params = tge::models::SamplingParams{};
  params.repeat_penalty = inf;
  TGE_CHECK(throws(params));
  params = tge::models::SamplingParams{};
  params.penalty_window = -1;
  TGE_CHECK(throws(params));
  // Null logits with positive count must throw, not read garbage.
  {
    Scratch scratch;
    bool threw = false;
    try {
      tge::models::sample_token(nullptr, 4, tge::models::SamplingParams{},
                                nullptr, 0, scratch.scores, scratch.order,
                                scratch.state);
    } catch (...) {
      threw = true;
    }
    TGE_CHECK(threw);
  }
  // Documented "off" sentinels still pass validation.
  {
    Scratch scratch;
    TGE_CHECK(draw(scratch, logits, 4, tge::models::SamplingParams{}) == 1);
  }
}

TGE_TEST(sampling_zero_draw_skips_zero_weight_tokens) {
  // 0x21CF7D makes xorshift32's first draw exactly 0. With p[0] = 0 the old
  // scan returned token 0 before subtracting any positive mass.
  std::uint32_t state = 0x21CF7Du;
  const float probabilities[2] = {0.0F, 1.0F};
  TGE_CHECK(tge::models::categorical_sample(probabilities, 2, state) == 1);

  // 0x53951C03 draws 0.948 (rejecting draft 0 at q=0.2) then exactly 0.
  // Token 0 is the rejected draft and has no remainder weight, so the old
  // rejection scan returned the draft token on a rejection.
  const float draft_probs[3] = {0.2F, 0.3F, 0.5F};
  std::uint32_t rejection_state = 0x53951C03u;
  const tge::models::SpeculativeVerdict verdict =
      tge::models::speculative_accept(draft_probs, 3, 0, rejection_state);
  TGE_CHECK(!verdict.accepted);
  TGE_CHECK(verdict.token != 0);
  TGE_CHECK(verdict.token == 1);
}

TGE_TEST(sampling_seed_zero_is_not_degenerate) {
  // Regression: xorshift32 with state 0 returns 0 forever, so --seed 0
  // sampled token 0 at every stochastic step.
  const float probabilities[4] = {0.25F, 0.25F, 0.25F, 0.25F};
  std::uint32_t state = 0;
  bool saw_nonzero = false;
  for (int attempt = 0; attempt < 100; ++attempt) {
    if (tge::models::categorical_sample(probabilities, 4, state) != 0) {
      saw_nonzero = true;
      break;
    }
  }
  TGE_CHECK(saw_nonzero);
}

TGE_TEST(sampling_validator_runs_before_a_model_load) {
  tge::models::SamplingParams params;
  bool threw = false;
  try {
    tge::models::validate_sampling_params(params, nullptr, 0);
  } catch (...) {
    threw = true;
  }
  TGE_CHECK(!threw);

  params.top_p = 2.0F;
  threw = false;
  try {
    tge::models::validate_sampling_params(params, nullptr, 0);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  TGE_CHECK(threw);
}

TGE_TEST(argmax_avx2_matches_scalar_first_index) {
  const int sizes[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                       257};
  std::uint32_t state = 0x13579BDFu;
  const auto next = [&state]() {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>((state >> 8) & 0xFFFFu) / 65536.0F;
  };
  for (const int count : sizes) {
    std::vector<float> values(static_cast<std::size_t>(count));
    for (float& value : values) {
      value = next();
    }
    const auto scalar = [&values]() {
      int best = 0;
      for (int index = 1; index < static_cast<int>(values.size()); ++index) {
        if (values[static_cast<std::size_t>(index)] >
            values[static_cast<std::size_t>(best)]) {
          best = index;
        }
      }
      return best;
    };
    TGE_CHECK(tge::cpu::argmax_avx2(values.data(), count) == scalar());

    std::fill(values.begin(), values.end(), 1.0F);
    TGE_CHECK(tge::cpu::argmax_avx2(values.data(), count) == 0);

    std::fill(values.begin(), values.end(), 0.0F);
    values[static_cast<std::size_t>(count / 2)] = 2.0F;
    values[static_cast<std::size_t>(count - 1)] = 2.0F;
    TGE_CHECK(tge::cpu::argmax_avx2(values.data(), count) == count / 2);

    for (int index = 0; index < count; ++index) {
      values[static_cast<std::size_t>(index)] = static_cast<float>(index);
    }
    TGE_CHECK(tge::cpu::argmax_avx2(values.data(), count) == count - 1);
  }
}

TGE_TEST(sampling_cuts_match_the_reference_set) {
  constexpr int kCount = 1024;
  std::vector<float> logits(kCount);
  std::uint32_t state = 0x2468ACE0u;
  for (float& value : logits) {
    state = state * 1664525u + 1013904223u;
    value =
        (static_cast<float>((state >> 8) & 0xFFFFu) / 32768.0F - 1.0F) * 2.0F;
  }

  const auto check = [&](tge::models::SamplingParams params) {
    std::vector<float> probabilities(kCount);
    tge::models::softmax_probabilities(logits.data(), kCount, params.temperature,
                                       probabilities.data());
    if (params.top_k <= 0 && params.top_p >= 1.0F && params.min_p <= 0.0F) {
      std::vector<float> uncut = probabilities;
      std::vector<int> scratch;
      tge::models::apply_sampling_cuts(uncut, kCount, params, scratch);
      for (int index = 0; index < kCount; ++index) {
        TGE_CHECK(uncut[static_cast<std::size_t>(index)] ==
                  probabilities[static_cast<std::size_t>(index)]);
      }
      return;
    }

    std::vector<int> order;
    const bool min_filter = params.min_p > 0.0F;
    float total_all = 0.0F;
    for (const float probability : probabilities) {
      total_all += probability;
    }
    float total = total_all;
    if (params.top_k > 0) {
      order.resize(kCount);
      std::iota(order.begin(), order.end(), 0);
      std::sort(order.begin(), order.end(), [&](int left, int right) {
        return probabilities[static_cast<std::size_t>(left)] >
               probabilities[static_cast<std::size_t>(right)];
      });
      order.resize(static_cast<std::size_t>(
          std::min(params.top_k, kCount)));
      total = 0.0F;
      for (const int token : order) {
        total += probabilities[static_cast<std::size_t>(token)];
      }
    } else {
      float threshold =
          std::min(min_filter ? params.min_p : 2.0F,
                   params.top_p < 1.0F ? 1.0F - params.top_p : 2.0F);
      for (;;) {
        order.clear();
        float mass = 0.0F;
        for (int index = 0; index < kCount; ++index) {
          if (probabilities[static_cast<std::size_t>(index)] >= threshold) {
            order.push_back(index);
            mass += probabilities[static_cast<std::size_t>(index)];
          }
        }
        if (min_filter || params.top_p >= 1.0F ||
            mass >= params.top_p * total_all || threshold <= 0.0F) {
          break;
        }
        threshold *= 0.5F;
      }
    }
    if (order.empty()) {
      int maximum = 0;
      for (int index = 1; index < kCount; ++index) {
        if (probabilities[static_cast<std::size_t>(index)] >
            probabilities[static_cast<std::size_t>(maximum)]) {
          maximum = index;
        }
      }
      order.push_back(maximum);
    }
    std::sort(order.begin(), order.end(), [&](int left, int right) {
      return probabilities[static_cast<std::size_t>(left)] >
             probabilities[static_cast<std::size_t>(right)];
    });
    if (min_filter) {
      const float floor_value =
          params.min_p * probabilities[static_cast<std::size_t>(order[0])];
      std::size_t kept = 0;
      total = 0.0F;
      for (const int token : order) {
        if (probabilities[static_cast<std::size_t>(token)] >= floor_value) {
          order[kept++] = token;
          total += probabilities[static_cast<std::size_t>(token)];
        }
      }
      order.resize(kept);
    }
    if (params.top_p < 1.0F && total > 0.0F) {
      float cumulative = 0.0F;
      int limit = static_cast<int>(order.size());
      for (int index = 0; index < limit; ++index) {
        cumulative += probabilities[static_cast<std::size_t>(
                         order[static_cast<std::size_t>(index)])] /
                     total;
        if (cumulative >= params.top_p) {
          limit = index + 1;
          break;
        }
      }
      order.resize(static_cast<std::size_t>(limit));
    }
    std::vector<char> expected(kCount, 0);
    for (const int token : order) {
      expected[static_cast<std::size_t>(token)] = 1;
    }

    std::vector<float> actual = probabilities;
    std::vector<int> scratch;
    tge::models::apply_sampling_cuts(actual, kCount, params, scratch);
    for (int index = 0; index < kCount; ++index) {
      if (expected[static_cast<std::size_t>(index)] != 0) {
        TGE_CHECK(actual[static_cast<std::size_t>(index)] ==
                  probabilities[static_cast<std::size_t>(index)]);
      } else {
        TGE_CHECK(actual[static_cast<std::size_t>(index)] == 0.0F);
      }
    }

    int outside = -1;
    for (int index = 0; index < kCount && outside < 0; ++index) {
      if (expected[static_cast<std::size_t>(index)] == 0) {
        outside = index;
      }
    }
    if (outside >= 0) {
      std::uint32_t rng = 12345u;
      const tge::models::SpeculativeVerdict verdict =
          tge::models::speculative_accept(actual.data(), kCount, outside, rng);
      TGE_CHECK(!verdict.accepted);
      if (verdict.token >= 0 && verdict.token < kCount) {
        TGE_CHECK(actual[static_cast<std::size_t>(verdict.token)] > 0.0F);
      }
    }
  };

  tge::models::SamplingParams params;
  params.temperature = 0.8F;
  params.top_k = 40;
  check(params);

  params = tge::models::SamplingParams{};
  params.temperature = 0.8F;
  params.top_p = 0.9F;
  check(params);

  params = tge::models::SamplingParams{};
  params.temperature = 0.8F;
  params.min_p = 0.05F;
  check(params);

  params = tge::models::SamplingParams{};
  params.temperature = 0.8F;
  params.top_k = 40;
  params.top_p = 0.9F;
  check(params);

  params = tge::models::SamplingParams{};
  params.temperature = 0.8F;
  params.top_k = 10;
  params.min_p = 0.1F;
  params.top_p = 0.95F;
  check(params);

  params = tge::models::SamplingParams{};
  params.temperature = 0.8F;
  check(params);
}

TGE_TEST(speculative_accept_preserves_the_truncated_distribution) {
  constexpr int kCount = 8;
  std::vector<float> probabilities = {0.35F, 0.25F, 0.15F, 0.10F,
                                      0.06F, 0.04F, 0.03F, 0.02F};
  tge::models::SamplingParams params;
  params.temperature = 1.0F;
  params.top_p = 0.75F;
  std::vector<float> cut = probabilities;
  std::vector<int> scratch;
  tge::models::apply_sampling_cuts(cut, kCount, params, scratch);
  float mass = 0.0F;
  for (const float probability : cut) {
    mass += probability;
  }
  TGE_CHECK(mass > 0.0F);
  std::vector<double> expected(kCount);
  for (int index = 0; index < kCount; ++index) {
    expected[static_cast<std::size_t>(index)] =
        cut[static_cast<std::size_t>(index)] / mass;
  }

  constexpr int kTrials = 40000;
  const int draft = 0;
  std::uint32_t rng = 0xC0FFEEu;
  std::vector<int> counts(kCount, 0);
  for (int trial = 0; trial < kTrials; ++trial) {
    const tge::models::SpeculativeVerdict verdict =
        tge::models::speculative_accept(cut.data(), kCount, draft, rng);
    TGE_CHECK(verdict.token >= 0 && verdict.token < kCount);
    TGE_CHECK(cut[static_cast<std::size_t>(verdict.token)] > 0.0F);
    ++counts[static_cast<std::size_t>(verdict.token)];
  }
  for (int index = 0; index < kCount; ++index) {
    const double observed =
        static_cast<double>(counts[static_cast<std::size_t>(index)]) / kTrials;
    TGE_CHECK(std::fabs(observed - expected[static_cast<std::size_t>(index)]) <
              0.01);
  }
}
