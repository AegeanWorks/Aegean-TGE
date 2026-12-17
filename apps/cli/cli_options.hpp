#pragma once

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tge::cli {

/// Index of the last batch row written by an admission that appends `rows`
/// rows after `existing` rows are already in the batch. The existing rows
/// are counted exactly once; the admission rows start at `existing`.
inline int admission_last_row(int existing_rows, int rows) {
  return existing_rows + rows - 1;
}

/// One `--kv` decision. Every valid value fully determines the triple, so the
/// last flag on the command line wins. The old parsers only cleared `auto_`
/// on `f32` in `generate`, which let an earlier `--kv auto` override a later
/// explicit tier.
struct KvSelection {
  bool half = false;
  bool q8 = false;
  bool auto_ = false;
};

inline bool apply_kv(KvSelection& selection, std::string_view value) {
  if (value == "f32") {
    selection = KvSelection{false, false, false};
    return true;
  }
  if (value == "f16") {
    selection = KvSelection{true, false, false};
    return true;
  }
  if (value == "i8") {
    selection = KvSelection{false, true, false};
    return true;
  }
  if (value == "auto") {
    selection = KvSelection{false, false, true};
    return true;
  }
  return false;
}

inline const char* kv_label(const KvSelection& selection) {
  if (selection.auto_) {
    return "auto";
  }
  if (selection.half) {
    return "f16";
  }
  if (selection.q8) {
    return "i8";
  }
  return "f32";
}

/// Reads a whole prompt file (`--prompt-file`) into `text`, so prompts longer
/// than the command-line limit can be used. Returns an empty string on success,
/// otherwise a message without the `<command>: ` prefix.
inline std::string load_prompt_file(const std::string& path,
                                    std::string& text) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return "cannot open prompt file '" + path + "'";
  }
  std::string loaded((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
  if (in.bad()) {
    return "cannot read prompt file '" + path + "'";
  }
  if (loaded.empty()) {
    return "prompt file '" + path + "' is empty";
  }
  text = std::move(loaded);
  return {};
}

/// True when the sum of two positive ints exceeds `limit`, computed without
/// forming the sum (which can overflow signed int for large CLI values). With
/// a, b > 0: a + b > limit  <=>  a > limit - b, and `limit - b` cannot overflow
/// when limit <= INT_MAX and b > 0. Pure so the overflow guard is testable.
inline bool positive_sum_exceeds(int a, int b, int limit) {
  return a > limit - b;
}

/// KL(reference || candidate) from unnormalized non-negative weights (already
/// exponent-shifted by the caller). A term where the oracle has mass (p > 0)
/// but the candidate has none (q <= 0) is +infinity: that is maximal divergence
/// and must be reported, not skipped -- skipping it let a kernel that put zero
/// mass where the oracle has mass report a small finite KL and pass the check.
/// Pure so the divergence treatment is unit-testable without a model.
inline double kl_from_unnormalized(const double* reference,
                                   const double* candidate, std::size_t count) {
  double ref_sum = 0.0;
  double cand_sum = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    ref_sum += reference[i];
    cand_sum += candidate[i];
  }
  if (!(ref_sum > 0.0)) {
    return 0.0;
  }
  double kl = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double p = reference[i] / ref_sum;
    if (p <= 0.0) {
      continue;
    }
    const double q = cand_sum > 0.0 ? candidate[i] / cand_sum : 0.0;
    if (q <= 0.0) {
      return std::numeric_limits<double>::infinity();
    }
    kl += p * std::log(p / q);
  }
  return kl;
}

/// Rate column for timed loops. A measurement that finishes within one
/// steady_clock tick reads 0 seconds; dividing by it produced inf/NaN rates.
/// Pure so the guard is unit-testable without a benchmark.
inline double per_second(double count, double seconds) {
  return seconds > 0.0 ? count / seconds : 0.0;
}

/// Throughput column for the bench tables.
inline double throughput_gflops(double flops, double seconds) {
  return per_second(flops / 1e9, seconds);
}

/// Strict integer parser shared by every CLI flag. Out-of-range values used to
/// wrap through `strtol` and `static_cast<int>` (Windows `long` is 32-bit),
/// silently turning `--context 9999999999` into a negative/default value.
inline bool parse_int(const char* text, int& value) {
  if (text == nullptr || *text == '\0') {
    return false;
  }
  errno = 0;
  char* end = nullptr;
  const long parsed = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || errno == ERANGE) {
    return false;
  }
  if (parsed < std::numeric_limits<int>::min() ||
      parsed > std::numeric_limits<int>::max()) {
    return false;
  }
  value = static_cast<int>(parsed);
  return true;
}

/// True when `argument` is the help flag. Help is honored only where a parser
/// expects a flag, so a value such as `--prompt --help` is data, not a request
/// to print usage.
inline bool is_help_flag(const char* argument) {
  return argument != nullptr &&
         (std::strcmp(argument, "--help") == 0 ||
          std::strcmp(argument, "-h") == 0);
}

/// Strict integer parser with a lower bound. `value` is untouched on failure.
inline bool parse_int_at_least(const char* text, int minimum, int& value) {
  int parsed = 0;
  if (!parse_int(text, parsed) || parsed < minimum) {
    return false;
  }
  value = parsed;
  return true;
}

/// Strict token-id list parser for `--tokens`. Separators are spaces, tabs and
/// commas. Garbage (`12x`, `1;2`), overflow and an empty list fail instead of
/// silently truncating the prompt to the first token.
inline bool parse_token_list(const char* text, std::vector<int>& tokens) {
  tokens.clear();
  if (text == nullptr) {
    return false;
  }
  const char* cursor = text;
  while (*cursor != '\0') {
    while (*cursor == ' ' || *cursor == ',' || *cursor == '\t') {
      ++cursor;
    }
    if (*cursor == '\0') {
      break;
    }
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(cursor, &end, 10);
    if (end == cursor || errno == ERANGE ||
        parsed < std::numeric_limits<int>::min() ||
        parsed > std::numeric_limits<int>::max()) {
      return false;
    }
    cursor = end;
    if (*cursor != '\0' && *cursor != ' ' && *cursor != ',' &&
        *cursor != '\t') {
      return false;
    }
    tokens.push_back(static_cast<int>(parsed));
  }
  return !tokens.empty();
}

/// Strict finite float parser shared by every CLI flag. `1e999` used to pass
/// as +infinity; sampling then mapped every logit to 1.0 and sampled uniformly.
inline bool parse_float(const char* text, float& value) {
  if (text == nullptr || *text == '\0') {
    return false;
  }
  errno = 0;
  char* end = nullptr;
  const double parsed = std::strtod(text, &end);
  if (end == text || *end != '\0' || errno == ERANGE) {
    return false;
  }
  if (!std::isfinite(parsed)) {
    return false;
  }
  const float narrowed = static_cast<float>(parsed);
  if (!std::isfinite(narrowed)) {
    return false;
  }
  value = narrowed;
  return true;
}

/// One `--kq8d` scope set. Shared by `generate` and `fidelity`: the parser was
/// duplicated verbatim between the two commands and could drift on new scopes.
struct Kq8dScopes {
  bool head = false;
  bool down = false;
  bool attn = false;
  bool ffn = false;
  bool gate = false;
  bool up = false;
};

inline bool apply_kq8d_scopes(std::string_view value, Kq8dScopes& scopes) {
  scopes = Kq8dScopes{};
  if (value.empty()) {
    return false;
  }
  if (value == "off") {
    return true;
  }
  std::size_t pos = 0;
  while (pos <= value.size()) {
    const std::size_t comma = value.find(',', pos);
    const std::string_view token =
        value.substr(pos, comma == std::string_view::npos
                              ? std::string_view::npos
                              : comma - pos);
    if (token == "head") {
      scopes.head = true;
    } else if (token == "down") {
      scopes.down = true;
    } else if (token == "attn") {
      scopes.attn = true;
    } else if (token == "ffn") {
      scopes.ffn = true;
    } else if (token == "gate") {
      scopes.gate = true;
    } else if (token == "up") {
      scopes.up = true;
    } else {
      return false;
    }
    if (comma == std::string_view::npos) {
      break;
    }
    pos = comma + 1;
  }
  return true;
}

/// One `bench batch --kernel` selection. Unknown names used to leave every
/// flag false and silently run the default kernel, corrupting A/B baselines.
struct BatchKernelSelection {
  bool vnni = false;
  bool kq8 = false;
  bool kq8d = false;
  bool kq8x2 = false;
  bool tiled = false;
  bool tiled4 = false;
  bool tiled3x4 = false;
};

inline bool apply_batch_kernel(std::string_view value,
                               BatchKernelSelection& selection) {
  selection = BatchKernelSelection{};
  if (value == "vnni") {
    selection.vnni = true;
  } else if (value == "kq8") {
    selection.kq8 = true;
  } else if (value == "kq8d") {
    selection.kq8d = true;
  } else if (value == "kq8x2") {
    selection.kq8x2 = true;
  } else if (value == "tiled") {
    selection.tiled = true;
  } else if (value == "tiled4") {
    selection.tiled4 = true;
  } else if (value == "tiled3x4") {
    selection.tiled3x4 = true;
  } else {
    return false;
  }
  return true;
}

/// The three prompt sources are mutually exclusive. Returns an empty string
/// when at most one is set, otherwise a message without the command prefix.
inline std::string prompt_source_conflict(bool has_file, bool has_text,
                                          bool has_tokens) {
  const int sources = static_cast<int>(has_file) + static_cast<int>(has_text) +
                      static_cast<int>(has_tokens);
  if (sources > 1) {
    return "--prompt, --prompt-file and --tokens are mutually exclusive";
  }
  return {};
}

/// Pre-load checks shared by `generate` and `fidelity`. Returns an empty string
/// on success, otherwise a message without the `<command>: ` prefix. Keeping
/// this pure makes every combination unit-testable without a model.
struct Preflight {
  bool sparse = false;
  int sparse_window = 512;
  int sparse_stride = 4;
  bool kv_half = false;
  bool kv_q8 = false;
  bool vnni = false;
  bool has_f16c = true;
  bool has_avx_vnni = true;
};

inline std::string validate_preflight(const Preflight& flags) {
  if (flags.sparse && flags.kv_q8) {
    return "--sparse needs the f32|f16 KV cache (no --kv i8)";
  }
  if (flags.sparse && (flags.sparse_window < 1 || flags.sparse_stride < 2)) {
    return "--sparse-window must be >= 1 and --sparse-stride must be >= 2";
  }
  if (flags.kv_half && !flags.has_f16c) {
    return "--kv f16 needs F16C on this CPU";
  }
  if (flags.vnni && !flags.has_avx_vnni) {
    return "--vnni needs AVX-VNNI on this CPU";
  }
  return {};
}

/// The effective state the user/agent needs but the engine used to resolve
/// silently. Rendered as one append-only line so existing output anchors and
/// parsers keep working.
struct Resolved {
  std::string kv;
  std::string kv_source;
  std::string attention;
  int decode_threads = 0;
  int prefill_threads = 0;
  std::string kernel;
  std::string gpu;
  std::string speculation;
};

inline std::string format_resolved(const Resolved& state) {
  std::string line = "resolved : kv=" + state.kv;
  line += " (" + state.kv_source + ")";
  line += " attention=" + state.attention;
  line += " decode_threads=" + std::to_string(state.decode_threads);
  line += " prefill_threads=" + std::to_string(state.prefill_threads);
  line += " kernel=" + state.kernel;
  line += " gpu=" + state.gpu;
  line += " speculation=" + state.speculation;
  return line;
}

/// Focused help for one command. `--help` used to be treated as a value-taking
/// flag (`generate: '--help' needs a value`).
inline std::string command_usage(std::string_view command) {
  if (command == "generate") {
    return "usage: tge generate --model PATH [--prompt TEXT | --prompt-file PATH | --tokens IDS]\n"
           "                     [--n N] [--context N] [--kv f32|f16|i8|auto]\n"
           "                     [--attention auto|scalar|head|gqa] [--gpu auto|off|on]\n"
           "                     [--kernel kq8|float] [--kq8d SCOPES]\n"
           "                     [--speculative | --no-speculative] [--fused-width N]\n"
           "                     [--no-fuse] [--no-skip] [--vnni] [--warm-pages]\n"
           "                     [--warm-async] [--prefetch] [--sparse]\n"
           "                     [--sparse-window N] [--sparse-stride N]\n"
           "                     [--temp T] [--top-k N] [--top-p P] [--min-p P]\n"
           "                     [--repeat-penalty R] [--penalty-window N] [--seed N]\n"
           "                     [--threads N] [--prefill-threads N] [--pin-threads 1|0]\n"
           "                     [--vocabulary auto|eager|lazy]\n"
           "                     [--tokenizer-cache] [--tokenizer-cache-dir PATH]\n"
           "                     [--print-ids] [--text]\n"
           "       --kq8d takes head|down|attn|ffn|gate|up|head,down|off; arrays may be comma-joined\n"
           "       TGE_NO_FUSE=1 and TGE_NO_SKIP=1 are env fallbacks for --no-fuse/--no-skip\n";
  }
  if (command == "serve") {
    return "usage: tge serve --model PATH [--host 127.0.0.1] [--port 8080]\n"
           "                   [--alias local-model] [--context N]\n"
           "                   [--threads N] [--prefill-threads N]\n"
           "                   [--kv f32|f16|i8|auto] [--kernel kq8|float]\n"
           "                   [--kq8d on|off] [--cors on|off]\n"
           "       OpenAI-compatible HTTP server: GET /health, GET /v1/models,\n"
           "       POST /v1/chat/completions, POST /v1/completions (stream or not)\n";
  }
  if (command == "fidelity") {
    return "usage: tge fidelity --model PATH --corpus PATH\n"
           "                      [--context N] [--tokens N] [--threads N]\n"
           "                      [--kv f32|f16|i8|auto] [--vnni]\n"
           "                      [--kernel kq8|float]\n"
           "                      [--kq8d head|down|attn|ffn|gate|up|head,down|off]\n"
           "                      [--gpu auto|off|on] [--sparse]\n"
           "                      [--sparse-window N] [--sparse-stride N]\n";
  }
  if (command == "bench") {
    return "usage: tge bench <gemm|gemv|mem|batch|sessions|continuous> [options]\n"
           "       run `tge bench <name> --help` for that benchmark's options\n";
  }
  if (command == "plan") {
    return "usage: tge plan --model PATH [--context N] [--sessions N] [--bandwidth GB/s]\n";
  }
  if (command == "gguf") {
    return "usage: tge gguf PATH\n";
  }
  if (command == "info") {
    return "usage: tge info [--json]\n";
  }
  return {};
}

/// Verifier rows for a slot with `full_accept_streak` consecutive full
/// accepts: six until the lock has proven itself twice, then the whole row
/// budget (32). A partial accept resets the streak, so a broken lock pays at
/// most one wide pass.
inline int verifier_width(int full_accept_streak, int max_width = 32) {
  const int wide = max_width < 32 ? max_width : 32;
  const int narrow = max_width < 6 ? max_width : 6;
  return full_accept_streak >= 2 ? wide : narrow;
}

/// Smallest period 1-`max_period` confirmed by the last `2 * period`
/// comparisons of `history` (`count` tokens). Returns 0 when no period is
/// confirmed. The guard requires `3 * period` tokens, which is the window the
/// shipped loops effectively needed; the previous guard allowed `2 * period`
/// and then read up to `period` tokens before the vector (undefined
/// behaviour). Requiring two cycles here measured -2.4% (0/5), so the evidence
/// stays at three. Generate's output-period arming calls this with 32; the
/// sessions/continuous loops keep the 1-4 cap because their pattern arrays
/// hold four entries.
inline int detect_period_up_to(const int* history, int count, int max_period) {
  const int cap = max_period < 1 ? 1 : max_period;
  for (int period = 1; period <= cap; ++period) {
    if (count < 3 * period) {
      continue;
    }
    bool ok = true;
    for (int i = 0; i < 2 * period; ++i) {
      if (history[count - 1 - i] != history[count - 1 - i - period]) {
        ok = false;
        break;
      }
    }
    if (ok) {
      return period;
    }
  }
  return 0;
}

/// Smallest confirmed period 1-4; the cap shared by the sessions/continuous
/// loops. Delegates to detect_period_up_to so both stay one implementation.
inline int detect_period(const int* history, int count) {
  return detect_period_up_to(history, count, 4);
}

/// Focused help for one `bench <name>` subcommand. The generic bench usage
/// promises `tge bench <name> --help` shows that benchmark's options, so the
/// promise must be real: each subcommand's parser routes --help here in flag
/// position. Returns an empty string for an unknown/missing subcommand so the
/// caller falls back to the generic usage. Pure so the help routing is
/// unit-testable.
inline std::string bench_subcommand_usage(std::string_view subcommand) {
  if (subcommand == "gemm") {
    return "usage: tge bench gemm [--m N] [--n N] [--k N] [--repeat N] "
           "[--threads N] [--kernel packed|unpacked|unblocked]\n";
  }
  if (subcommand == "gemv") {
    return "usage: tge bench gemv [--rows N] [--cols N] [--repeat N] "
           "[--threads N]\n";
  }
  if (subcommand == "mem") {
    return "usage: tge bench mem [--size-mb N] [--repeat N] [--threads N]\n";
  }
  if (subcommand == "batch") {
    return "usage: tge bench batch [--rows N] [--cols N] [--tokens N] "
           "[--repeat N] [--format F] "
           "[--kernel vnni|kq8|kq8d|kq8x2|tiled|tiled4|tiled3x4]\n";
  }
  if (subcommand == "sessions") {
    return "usage: tge bench sessions --model PATH [--sessions N] [--tokens N] "
           "[--threads N] [--context N] [--kv T] [--pin-threads 1|0] "
           "[--verify-max N]\n";
  }
  if (subcommand == "continuous") {
    return "usage: tge bench continuous --model PATH [--requests N] "
           "[--tokens N] [--threads N] [--sequences N|auto] [--context N] "
           "[--prompt-tokens N] [--prefill-threads N] [--vnni] [--kv T] "
           "[--kernel kq8|float]\n";
  }
  return {};
}

}  // namespace tge::cli
