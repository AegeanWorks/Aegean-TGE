#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

#include "cli_options.hpp"
#include "draft.hpp"
#include "harness.hpp"
#include "info_json.hpp"

using tge::cli::admission_last_row;
using tge::cli::apply_kv;
using tge::cli::command_usage;
using tge::cli::format_resolved;
using tge::cli::KvSelection;
using tge::cli::Preflight;
using tge::cli::repeated_token_ngrams;
using tge::cli::repeated_word_ngrams;
using tge::cli::validate_preflight;

TGE_TEST(cli_admission_row_counts_existing_once) {
  // Regression (wave 35 review): the first multi-admission patch added
  // active_count to batch_tokens.size(), which already includes those rows.
  // Any admission after the first pass then read a wrong (often out of range)
  // logits row. The row index must include the existing rows exactly once.
  TGE_CHECK(admission_last_row(0, 8) == 7);
  TGE_CHECK(admission_last_row(3, 8) == 10);
  TGE_CHECK(admission_last_row(5, 1) == 5);
  TGE_CHECK(admission_last_row(4, 16) == 19);
}

TGE_TEST(cli_repeated_ngrams_gate_auto_speculation) {
  // The automatic speculative path is enabled only when the prompt offers a
  // repeated 4-gram anchor; unique prompts must stay on the plain path.
  TGE_CHECK(!repeated_token_ngrams({1, 2, 3, 4, 5, 6, 7, 8}, 4, 2));
  TGE_CHECK(repeated_token_ngrams({1, 2, 3, 4, 9, 1, 2, 3, 4}, 4, 2));
  TGE_CHECK(repeated_token_ngrams({7, 7, 7, 7, 7}, 4, 2));
  TGE_CHECK(!repeated_word_ngrams(
      "alpha beta gamma delta epsilon zeta eta theta", 4, 2));
  TGE_CHECK(repeated_word_ngrams(
      "alpha beta gamma delta, alpha beta gamma delta", 4, 2));
  TGE_CHECK(repeated_word_ngrams(
      "Code: alpha beta gamma; code: alpha beta gamma", 4, 2));
}

TGE_TEST(cli_kv_last_flag_wins) {
  KvSelection selection;
  TGE_CHECK(apply_kv(selection, "auto"));
  TGE_CHECK(selection.auto_);
  TGE_CHECK(apply_kv(selection, "i8"));
  TGE_CHECK(selection.q8);
  TGE_CHECK(!selection.half);
  TGE_CHECK(!selection.auto_);

  TGE_CHECK(apply_kv(selection, "f16"));
  TGE_CHECK(selection.half);
  TGE_CHECK(!selection.q8);
  TGE_CHECK(!selection.auto_);

  TGE_CHECK(apply_kv(selection, "auto"));
  TGE_CHECK(selection.auto_);
  TGE_CHECK(!selection.half);

  TGE_CHECK(apply_kv(selection, "f32"));
  TGE_CHECK(!selection.half);
  TGE_CHECK(!selection.q8);
  TGE_CHECK(!selection.auto_);
  TGE_CHECK(std::string(tge::cli::kv_label(selection)) == "f32");
}

TGE_TEST(cli_kv_rejects_unknown_and_keeps_state) {
  KvSelection selection;
  TGE_CHECK(apply_kv(selection, "f16"));
  TGE_CHECK(!apply_kv(selection, "f64"));
  TGE_CHECK(selection.half);
  TGE_CHECK(!selection.auto_);
}

TGE_TEST(bench_help_reaches_each_subcommand) {
  // Regression (review-bench-subcommand-help-intercepted): generic bench help
  // promises `tge bench <name> --help` shows that benchmark's options, but the
  // blanket intercept printed generic usage. Each subcommand now has focused help.
  for (const char* name : {"gemm", "gemv", "mem", "batch", "sessions",
                           "continuous"}) {
    const std::string usage = tge::cli::bench_subcommand_usage(name);
    TGE_CHECK(!usage.empty());
    TGE_CHECK(usage.find(std::string("tge bench ") + name) != std::string::npos);
    TGE_CHECK(usage.find("usage:") != std::string::npos);
  }
  // Unknown/missing subcommand yields no focused help so dispatch falls back.
  TGE_CHECK(tge::cli::bench_subcommand_usage("nope").empty());
  TGE_CHECK(tge::cli::bench_subcommand_usage("").empty());
  // Focused gemm help carries gemm flags, not generate flags.
  const std::string gemm = tge::cli::bench_subcommand_usage("gemm");
  TGE_CHECK(gemm.find("--m N") != std::string::npos);
  TGE_CHECK(gemm.find("--model PATH") == std::string::npos);
  // The float batch kernels must stay discoverable from the focused help.
  const std::string batch = tge::cli::bench_subcommand_usage("batch");
  TGE_CHECK(batch.find("--kernel") != std::string::npos);
  TGE_CHECK(batch.find("tiled") != std::string::npos);
  TGE_CHECK(gemm.find("--kernel packed|unpacked|unblocked") !=
            std::string::npos);
}

TGE_TEST(verifier_width_widens_only_after_two_full_accepts) {
  // A false lock must never pay a wide verifier pass, so the width stays at
  // the conservative six rows until two full accepts confirm the pattern.
  TGE_CHECK(tge::cli::verifier_width(0) == 6);
  TGE_CHECK(tge::cli::verifier_width(1) == 6);
  TGE_CHECK(tge::cli::verifier_width(2) == 32);
  TGE_CHECK(tge::cli::verifier_width(9) == 32);
  // Wave-129 cap (retest of fixed-width verify under integer rows):
  // the cap binds the wide tier and, below 6, the narrow tier too.
  TGE_CHECK(tge::cli::verifier_width(0, 12) == 6);
  TGE_CHECK(tge::cli::verifier_width(2, 12) == 12);
  TGE_CHECK(tge::cli::verifier_width(9, 12) == 12);
  TGE_CHECK(tge::cli::verifier_width(0, 4) == 4);
  TGE_CHECK(tge::cli::verifier_width(2, 4) == 4);
  TGE_CHECK(tge::cli::verifier_width(9, 64) == 32);
}

TGE_TEST(detect_period_reads_only_confirmed_cycles) {
  // The continuous and session schedulers lock a period from the last two
  // cycles. The old inline loop compared 2 * period tokens inside a
  // 2 * period window, so it read before the vector and only matched when
  // that out-of-bounds memory happened to agree.
  // Three cycles of evidence, matching the shipped lock timing.
  const int three[] = {16, 16, 25, 16, 16, 25, 16, 16, 25};
  TGE_CHECK(tge::cli::detect_period(three, 9) == 3);
  // Two cycles are not enough: the previous loop read out of bounds there.
  TGE_CHECK(tge::cli::detect_period(three, 6) == 0);
  const int two[] = {9, 4, 9, 4, 9, 4};
  TGE_CHECK(tge::cli::detect_period(two, 6) == 2);
  const int one[] = {7, 7, 7};
  TGE_CHECK(tge::cli::detect_period(one, 3) == 1);
  // A four-cycle without a smaller period.
  const int four[] = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
  TGE_CHECK(tge::cli::detect_period(four, 12) == 4);
  // Different tokens.
  const int none[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  TGE_CHECK(tge::cli::detect_period(none, 9) == 0);

  // The up-to helper covers generate's longer output periods and shares the
  // same confirmed-cycle rule.
  const int five[] = {1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5};
  TGE_CHECK(tge::cli::detect_period_up_to(five, 15, 32) == 5);
  TGE_CHECK(tge::cli::detect_period_up_to(five, 15, 4) == 0);
  // A non-positive cap clamps to period 1.
  TGE_CHECK(tge::cli::detect_period_up_to(one, 3, 0) == 1);
  TGE_CHECK(tge::cli::detect_period_up_to(three, 9, 0) == 0);
}

TGE_TEST(continuous_help_offers_batch_kernel_choice) {
  // The continuous bench can route its batched rows through the integer
  // Q4_K/Q6_K x Q8_K kernel as an explicit fidelity trade; the float default
  // is unchanged. The focused usage must advertise the choice.
  const std::string usage = tge::cli::bench_subcommand_usage("continuous");
  TGE_CHECK(usage.find("--kernel kq8|float") != std::string::npos);
}

TGE_TEST(positive_sum_guard_avoids_signed_overflow) {
  // Regression: prompt_tokens + tokens overflowed signed int for large CLI
  // values, wrapping negative and bypassing the context guard.
  TGE_CHECK(!tge::cli::positive_sum_exceeds(100, 200, 4096));
  TGE_CHECK(!tge::cli::positive_sum_exceeds(2000, 2096, 4096));
  TGE_CHECK(tge::cli::positive_sum_exceeds(2001, 2096, 4096));
  // The overflow case: both operands positive, sum wraps past INT_MAX.
  constexpr int kBig = 2000000000;
  TGE_CHECK(tge::cli::positive_sum_exceeds(kBig, kBig, 4096));
  TGE_CHECK(tge::cli::positive_sum_exceeds(kBig, kBig, 64));
  // The 64-row prefill guard uses the same helper.
  TGE_CHECK(tge::cli::positive_sum_exceeds(40, 30, 64));
  TGE_CHECK(!tge::cli::positive_sum_exceeds(40, 24, 64));
}

TGE_TEST(draft_fills_all_slots_on_five_deep_fallback) {
  // Regression (review-uninitialized-draft-slot, high): the greedy caller
  // declares int draft[6] and copies all six into the verifier batch, but a
  // 6-deep prompt_lookup_draft that succeeds on its 5-deep fallback wrote only
  // draft[0..4]. draft[5] was uninitialized stack memory. This history forces
  // that fallback (no 6-deep match, a 5-deep match), so a sentinel in draft[5]
  // must be overwritten by the fix.
  const std::vector<int> history = {0, 3, 3, 0, 0, 2, 3, 2, 3, 0, 3,
                                    2, 3, 0, 1, 2, 2, 1, 0, 1, 4};
  constexpr int kSentinel = -999;
  int draft[6] = {kSentinel, kSentinel, kSentinel,
                  kSentinel, kSentinel, kSentinel};
  TGE_CHECK(tge::cli::prompt_lookup_draft(history, draft, 6));
  for (int i = 0; i < 6; ++i) {
    TGE_CHECK(draft[i] != kSentinel);  // every slot written on success
  }
  // The tail filler uses the last real proposal.
  TGE_CHECK(draft[5] == draft[4]);
  // The filler must be a no-op with no proposals instead of reading draft[-1].
  int untouched[2] = {7, 8};
  tge::cli::complete_draft_tail(untouched, 0, 2);
  TGE_CHECK(untouched[0] == 7 && untouched[1] == 8);
}

TGE_TEST(draft_verify_rows_never_exceed_need) {
  TGE_CHECK(tge::cli::exact_match_verify_rows(2, 6) == 6);
  TGE_CHECK(tge::cli::exact_match_verify_rows(3, 5) == 5);
  TGE_CHECK(tge::cli::exact_match_verify_rows(1, 1) == 1);
  TGE_CHECK(tge::cli::exact_match_verify_rows(0, 6) == 2);
}

TGE_TEST(draft_verification_rows_follow_match_confidence) {
  // A one-token historical match is weak evidence: verify only the proposal
  // plus the row that predicts its successor, not a full six-row batch.
  const std::vector<int> weak = {2, 101, 102, 103, 104, 105, 106, 107,
                                108, 109, 201, 202, 203, 204, 205, 2};
  int draft[6] = {};
  int rows = 6;
  TGE_CHECK(tge::cli::prompt_lookup_draft(weak, draft, 6, &rows));
  TGE_CHECK(rows == 2);
  TGE_CHECK(draft[0] == 101 && draft[1] == 102);

  // Two matching suffix tokens can still begin a long repetitive chain, so
  // they keep the full verifier and fused steady-state path.
  const std::vector<int> medium = {1, 2, 101, 102, 103, 104, 105, 106,
                                   107, 108, 109, 201, 202, 203, 204,
                                   205, 206, 207, 208, 1, 2};
  rows = 6;
  TGE_CHECK(tge::cli::prompt_lookup_draft(medium, draft, 6, &rows));
  TGE_CHECK(rows == 6);
  TGE_CHECK(draft[0] == 101 && draft[1] == 102 && draft[2] == 103);

  // A three-token match keeps the full verifier: its continuation is strong
  // enough that reducing rows would risk turning one pass into two.
  const std::vector<int> strong = {1, 2, 3, 101, 102, 103, 104, 105, 106,
                                   107, 108, 109, 201, 202, 203, 204,
                                   205, 206, 207, 208, 209, 1, 2, 3};
  rows = 6;
  TGE_CHECK(tge::cli::prompt_lookup_draft(strong, draft, 6, &rows));
  TGE_CHECK(rows == 6);
}

TGE_TEST(draft_verification_keeps_full_rows_for_period_three) {
  // The adaptive verifier must not shorten a real periodic continuation just
  // because its shortest exact span is only two tokens. This changes verifier
  // width only; the historical exact-match proposal remains untouched.
  const std::vector<int> history = {1, 2, 3, 1, 2, 3, 1, 2, 3};
  int draft[6] = {};
  int rows = 6;
  TGE_CHECK(tge::cli::prompt_lookup_draft(history, draft, 6, &rows));
  TGE_CHECK(rows == 6);
  for (int index = 0; index < 6; ++index) {
    TGE_CHECK(draft[index] == index % 3 + 1);
  }
}

TGE_TEST(cli_kl_reports_infinite_divergence) {
  // Regression: the fidelity KL loop skipped any index where q <= 0, so a
  // candidate that put zero mass where the oracle has mass reported a small
  // finite KL instead of maximal divergence.
  const double ref[3] = {1.0, 1.0, 0.0};
  const double same[3] = {1.0, 1.0, 0.0};
  const double divergent[3] = {1.0, 0.0, 0.0};  // zero mass on oracle token 2
  // Identical -> zero KL.
  TGE_CHECK(tge::cli::kl_from_unnormalized(ref, same, 3) < 1e-12);
  // Divergent -> +infinity, not a finite number.
  const double kl = tge::cli::kl_from_unnormalized(ref, divergent, 3);
  TGE_CHECK(std::isinf(kl));
  TGE_CHECK(kl > 0.0);
  // A completely disjoint candidate also diverges.
  const double other[3] = {0.0, 0.0, 1.0};
  TGE_CHECK(std::isinf(tge::cli::kl_from_unnormalized(ref, other, 3)));
}

TGE_TEST(cli_throughput_guards_zero_seconds) {
  // Regression: a benchmark that finishes within one steady_clock tick
  // measures 0 seconds; report_row divided by it, printing inf/NaN GFLOPS.
  TGE_CHECK(tge::cli::throughput_gflops(2e9, 1.0) > 1.99);
  TGE_CHECK(tge::cli::throughput_gflops(2e9, 1.0) < 2.01);
  // Non-positive durations must yield a finite, non-negative rate. The bug
  // produced +inf at 0 seconds (printed as "inf" in the GFLOPS column).
  const double zero = tge::cli::throughput_gflops(2e9, 0.0);
  TGE_CHECK(std::isfinite(zero));
  TGE_CHECK(zero >= 0.0);
  const double negative = tge::cli::throughput_gflops(2e9, -1.0);
  TGE_CHECK(std::isfinite(negative));
  TGE_CHECK(negative >= 0.0);
  TGE_CHECK(tge::cli::per_second(100.0, 2.0) == 50.0);
  TGE_CHECK(tge::cli::per_second(100.0, 0.0) == 0.0);
  TGE_CHECK(tge::cli::per_second(100.0, -1.0) == 0.0);
}

TGE_TEST(cli_parse_int_rejects_overflow_and_garbage) {
  using tge::cli::parse_int;
  int value = 0;
  TGE_CHECK(parse_int("42", value) && value == 42);
  TGE_CHECK(parse_int("-7", value) && value == -7);
  TGE_CHECK(!parse_int("", value));
  TGE_CHECK(!parse_int(nullptr, value));
  TGE_CHECK(!parse_int("12x", value));
  TGE_CHECK(!parse_int("9999999999", value));
  TGE_CHECK(!parse_int("-9999999999", value));
}

TGE_TEST(cli_parse_float_rejects_non_finite_values) {
  using tge::cli::parse_float;
  float value = 0.0F;
  TGE_CHECK(parse_float("0.75", value) && value > 0.74F && value < 0.76F);
  TGE_CHECK(!parse_float("", value));
  TGE_CHECK(!parse_float(nullptr, value));
  TGE_CHECK(!parse_float("1.5x", value));
  TGE_CHECK(!parse_float("nan", value));
  TGE_CHECK(!parse_float("inf", value));
  TGE_CHECK(!parse_float("1e999", value));
}

TGE_TEST(cli_kq8d_scopes_parse_all_scopes) {
  using tge::cli::apply_kq8d_scopes;
  using tge::cli::Kq8dScopes;
  Kq8dScopes scopes;
  TGE_CHECK(apply_kq8d_scopes("off", scopes));
  TGE_CHECK(!scopes.head && !scopes.down && !scopes.attn && !scopes.ffn &&
            !scopes.gate && !scopes.up);
  TGE_CHECK(apply_kq8d_scopes("head,down", scopes));
  TGE_CHECK(scopes.head && scopes.down && !scopes.attn);
  TGE_CHECK(apply_kq8d_scopes("attn,ffn,gate,up", scopes));
  TGE_CHECK(scopes.attn && scopes.ffn && scopes.gate && scopes.up &&
            !scopes.head && !scopes.down);
  TGE_CHECK(!apply_kq8d_scopes("", scopes));
  TGE_CHECK(!apply_kq8d_scopes("head,", scopes));
  TGE_CHECK(!apply_kq8d_scopes("bogus", scopes));
  TGE_CHECK(!apply_kq8d_scopes("head,off", scopes));
}

TGE_TEST(cli_batch_kernel_rejects_unknown_names) {
  using tge::cli::apply_batch_kernel;
  using tge::cli::BatchKernelSelection;
  BatchKernelSelection kernel;
  TGE_CHECK(apply_batch_kernel("kq8d", kernel));
  TGE_CHECK(kernel.kq8d && !kernel.kq8 && !kernel.vnni);
  TGE_CHECK(apply_batch_kernel("kq8x2", kernel));
  TGE_CHECK(kernel.kq8x2 && !kernel.kq8 && !kernel.kq8d);
  TGE_CHECK(apply_batch_kernel("tiled3x4", kernel));
  TGE_CHECK(kernel.tiled3x4 && !kernel.tiled && !kernel.tiled4);
  TGE_CHECK(apply_batch_kernel("vnni", kernel));
  TGE_CHECK(kernel.vnni && !kernel.tiled3x4);
  TGE_CHECK(!apply_batch_kernel("foobar", kernel));
}

TGE_TEST(cli_parse_int_at_least_enforces_lower_bound) {
  using tge::cli::parse_int_at_least;
  int value = 5;
  TGE_CHECK(parse_int_at_least("3", 1, value) && value == 3);
  TGE_CHECK(parse_int_at_least("0", 0, value) && value == 0);
  TGE_CHECK(!parse_int_at_least("0", 1, value) && value == 0);
  TGE_CHECK(!parse_int_at_least("-2", 0, value) && value == 0);
  TGE_CHECK(!parse_int_at_least("12x", 0, value) && value == 0);
}

TGE_TEST(cli_token_list_parses_strictly) {
  using tge::cli::parse_token_list;
  std::vector<int> tokens;
  TGE_CHECK(parse_token_list("12 34,56\t78", tokens));
  TGE_CHECK(tokens == std::vector<int>({12, 34, 56, 78}));
  TGE_CHECK(parse_token_list("-3 0", tokens));
  TGE_CHECK(tokens == std::vector<int>({-3, 0}));
  TGE_CHECK(!parse_token_list("", tokens));
  TGE_CHECK(tokens.empty());
  TGE_CHECK(!parse_token_list("12x 34", tokens));
  TGE_CHECK(!parse_token_list("1;2", tokens));
  TGE_CHECK(!parse_token_list("9999999999", tokens));
  TGE_CHECK(!parse_token_list(nullptr, tokens));
}

TGE_TEST(cli_preflight_rejects_impossible_combinations) {
  Preflight flags;
  TGE_CHECK(validate_preflight(flags).empty());

  flags.sparse = true;
  flags.kv_q8 = true;
  TGE_CHECK(validate_preflight(flags).find("--kv i8") != std::string::npos);

  flags = Preflight{};
  flags.sparse = true;
  flags.sparse_stride = 1;
  TGE_CHECK(validate_preflight(flags).find("--sparse-stride") !=
            std::string::npos);

  flags = Preflight{};
  flags.kv_half = true;
  flags.has_f16c = false;
  TGE_CHECK(validate_preflight(flags).find("F16C") != std::string::npos);

  flags = Preflight{};
  flags.vnni = true;
  flags.has_avx_vnni = false;
  TGE_CHECK(validate_preflight(flags).find("AVX-VNNI") != std::string::npos);

  flags = Preflight{};
  flags.sparse = true;
  flags.kv_half = true;
  flags.has_f16c = true;
  TGE_CHECK(validate_preflight(flags).empty());
}

TGE_TEST(cli_resolved_line_names_every_axis) {
  tge::cli::Resolved state;
  state.kv = "f16";
  state.kv_source = "auto";
  state.attention = "auto";
  state.decode_threads = 10;
  state.prefill_threads = 16;
  state.kernel = "kq8";
  state.gpu = "unavailable";
  state.speculation = "off";
  const std::string line = format_resolved(state);
  TGE_CHECK(line.find("kv=f16 (auto)") != std::string::npos);
  TGE_CHECK(line.find("decode_threads=10") != std::string::npos);
  TGE_CHECK(line.find("prefill_threads=16") != std::string::npos);
  TGE_CHECK(line.find("kernel=kq8") != std::string::npos);
  TGE_CHECK(line.find("gpu=unavailable") != std::string::npos);
  TGE_CHECK(line.find("speculation=off") != std::string::npos);
}

TGE_TEST(cli_command_usage_is_focused) {
  TGE_CHECK(command_usage("generate").find("--model") != std::string::npos);
  TGE_CHECK(command_usage("generate").find("bench") == std::string::npos);
  TGE_CHECK(command_usage("fidelity").find("--corpus") != std::string::npos);
  TGE_CHECK(command_usage("fidelity").find("--kq8d head|down|attn|ffn|gate|up") !=
            std::string::npos);
  TGE_CHECK(command_usage("info").find("--json") != std::string::npos);
  TGE_CHECK(command_usage("nope").empty());

  // Focused help must name the flags the parser accepts, so an omission is a
  // failing test rather than a hidden option.
  const std::string generate = command_usage("generate");
  for (const char* flag : {"--context", "--seed", "--pin-threads",
                           "--vocabulary", "--tokenizer-cache",
                           "--tokenizer-cache-dir", "--no-speculative",
                           "--fused-width", "--warm-pages", "--warm-async",
                           "--no-fuse", "--no-skip", "--vnni", "--kq8d",
                           "--prefetch", "--print-ids", "--text",
                           "--sparse-window", "--sparse-stride"}) {
    TGE_CHECK(generate.find(flag) != std::string::npos);
  }
  const std::string fidelity = command_usage("fidelity");
  for (const char* flag : {"--vnni", "--threads", "--sparse-window",
                           "--sparse-stride"}) {
    TGE_CHECK(fidelity.find(flag) != std::string::npos);
  }
}

TGE_TEST(cli_info_json_has_every_section_and_escapes) {
  tge::cpu::CpuInfo cpu;
  cpu.vendor = "GenuineIntel";
  cpu.brand = "Test CPU";
  tge::memory::SystemMemory memory;
  memory.total_physical = 16ull * 1024 * 1024 * 1024;
  memory.available_physical = 8ull * 1024 * 1024 * 1024;
  tge::memory::BudgetSnapshot budget;
  budget.usable = 4ull * 1024 * 1024 * 1024;
  tge::KernelSet kernels;
  kernels.gemm_name = "avx2-fma";
  kernels.gemv_name = "avx2-fma";
  kernels.attention_name = "avx2-fma";
  kernels.stream_name = "avx2";
  tge::gpu::GpuInfo gpu_info;
  gpu_info.available = true;
  const std::string device = "GPU \"quoted\"";
  for (std::size_t index = 0; index < device.size(); ++index) {
    gpu_info.name[index] = device[index];
  }
  const std::string json = tge::cli::info_json(
      cpu, memory, budget, kernels, tge::gpu::GpuStatus::Unavailable, gpu_info,
      16, 10);

  TGE_CHECK(json.find("\"vendor\": \"GenuineIntel\"") != std::string::npos);
  TGE_CHECK(json.find("\"memory\"") != std::string::npos);
  TGE_CHECK(json.find("\"budget\"") != std::string::npos);
  TGE_CHECK(json.find("\"kernels\"") != std::string::npos);
  TGE_CHECK(json.find("\"threads\"") != std::string::npos);
  TGE_CHECK(json.find("\"gpu\"") != std::string::npos);
  TGE_CHECK(json.find("\"auto_rules\"") != std::string::npos);
  TGE_CHECK(json.find("GPU \\\"quoted\\\"") != std::string::npos);
  TGE_CHECK(json.find("\"kv_half_context\": " +
                      std::to_string(tge::models::Qwen2::kAutoKvHalfContext)) !=
            std::string::npos);
  // Shared escaper keeps JSON valid for control characters too.
  TGE_CHECK(tge::core::json_escape(std::string("a\x01" "b")) ==
            "a\\u0001b");
  TGE_CHECK(tge::core::json_escape("tab\there") == "tab\\there");
}

TGE_TEST(cli_prompt_file_loads_text_and_rejects_bad_paths) {
  namespace fs = std::filesystem;
  const fs::path path = fs::temp_directory_path() / "tge_prompt_file_test.txt";
  const std::string body = "line one\nline two with \xC3\xA9 and no trailing newline";
  {
    std::ofstream out(path, std::ios::binary);
    out << body;
  }
  std::string text;
  TGE_CHECK(tge::cli::load_prompt_file(path.string(), text).empty());
  TGE_CHECK(text == body);

  std::error_code ignored;
  fs::remove(path, ignored);
  TGE_CHECK(!tge::cli::load_prompt_file(path.string(), text).empty());

  {
    std::ofstream out(path, std::ios::binary);
  }
  TGE_CHECK(tge::cli::load_prompt_file(path.string(), text).find("empty") !=
            std::string::npos);
  fs::remove(path, ignored);
}

TGE_TEST(cli_prompt_file_conflicts_with_other_prompt_sources) {
  TGE_CHECK(tge::cli::prompt_source_conflict(true, false, false).empty());
  TGE_CHECK(tge::cli::prompt_source_conflict(false, true, false).empty());
  TGE_CHECK(tge::cli::prompt_source_conflict(false, false, true).empty());
  TGE_CHECK(tge::cli::prompt_source_conflict(false, false, false).empty());
  TGE_CHECK(!tge::cli::prompt_source_conflict(true, true, false).empty());
  TGE_CHECK(!tge::cli::prompt_source_conflict(true, false, true).empty());
  TGE_CHECK(!tge::cli::prompt_source_conflict(false, true, true).empty());
  TGE_CHECK(!tge::cli::prompt_source_conflict(true, true, true).empty());
}

TGE_TEST(cli_generate_usage_names_prompt_file) {
  TGE_CHECK(command_usage("generate").find("--prompt-file") !=
            std::string::npos);
}
