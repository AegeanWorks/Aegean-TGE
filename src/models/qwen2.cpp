#include "tge/models/qwen2.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tge/core/dispatch.hpp"
#include "tge/core/thread_pool.hpp"
#include "tge/gpu/backend.hpp"
#include "tge/memory/budget.hpp"
#include "tge/models/plan.hpp"

namespace tge::models {
namespace {

// Context is allocated up front for both caches. The default keeps the KV cache
// small enough to coexist with other applications on a 16 GiB machine; callers
// that want more ask for it, and the request is capped by the model itself.
constexpr int kDefaultContext = 4096;
constexpr int kHardMaxContext = 32768;

// Prompt chunk. The batch kernel re-reads the activation rows once per output
// row, so the chunk has to stay small enough that they live in cache. 64 rows
// of the widest activation (4864 floats) is about 1.2 MiB per worker. Aligning
// it to the kernel's six-token group was measured and was slightly worse, so
// the tail is left to the single-token path.
// Prefill chunk rows. Larger chunks amortize the weight stream over more
// tokens, which measured 1.18-1.49x at 2048/4096 tokens, but at 8192 the
// extra attention work per chunk outweighs it (64 was 7-11% faster in both
// orders). The loop therefore uses 128 rows up to 4096 prompt tokens and 64
// above; the buffers are sized for the larger chunk.
constexpr int kPrefillChunk = 128;

// Cross-sequence shared-prefix table. Up to four start-0 f32|f16|i8 prefill
// prompts with >=16 tokens populate slots (tokens plus per-layer K/V rows, up
// to the cap); later sequences with identical leading tokens memcpy the rows
// into their own slots and skip recompute. Byte-identical by construction
// (same tokens, same positions, resident rows recomputed nowhere; f16 traffic
// converts losslessly on both sides, i8 traffic copies the quantized bytes and
// scales verbatim). The verifier path (all_logits) is excluded; entries are
// kind-tagged so f32, f16 and i8 runs never share bytes. The table is owned
// by each Qwen2 instance (see PrefixEntry in qwen2.hpp), so different files
// with the same geometry can never false-hit (e.g. Q8_0 vs Q4_K_M share
// layers/kv_dim) and concurrent instances cannot race on shared state.
// Replaces the former first-prefix-wins single snapshot.
static constexpr int kMultiPrefixCap = 256;

// Grouped-query attention splits decode positions into at most this many
// chunks; the scratch is sized for the maximum.
constexpr int kMaxGqaChunks = 16;

// Prefix-table traces are opt-in via TGE_PREFIX_DEBUG=1. Unconditional stderr
// writes polluted CLI and server logs on every >=16-token prefill.
bool prefix_debug() {
  static const bool enabled = [] {
    const char* value = std::getenv("TGE_PREFIX_DEBUG");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  return enabled;
}

inline std::uint64_t clock_ns() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

/// Quantizes one 32-value KV row slice to int8 with a single float scale.
/// Same recipe as the Q8 batch path (max / 127, clamped to [-127, 127]) so
/// the attention kernels share one dequantization idiom.
inline float quantize_kv_block(const float* source, std::int8_t* destination) {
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

/// Writes one position's K and V vectors to the int8 cache with per-32
/// scales. `slot` is the element offset of the position; the scale slot is
/// the same offset divided by 32 (kv_dim is always a multiple of 32).
inline void store_kv_q8(const float* k, const float* v, int kv_dim,
                         std::size_t slot, std::int8_t* k_out,
                         std::int8_t* v_out, float* k_scales, float* v_scales) {
  const int blocks = kv_dim / 32;
  const std::size_t scale_slot = slot / 32;
  for (int block = 0; block < blocks; ++block) {
    k_scales[scale_slot + block] = quantize_kv_block(
        k + block * 32, k_out + slot + block * 32);
    v_scales[scale_slot + block] = quantize_kv_block(
        v + block * 32, v_out + slot + block * 32);
  }
}

/// Cross-tier K/V row transfer between the resident caches and the
/// cross-sequence prefix table (which stores float). f16 traffic converts
/// both ways with the same kernels as the store path; f16<->f32 is
/// bit-exact for in-range f16 values, so the table path stays byte-identical
/// by construction. Tier mixing is prevented by the entry tag, not here.
inline void table_store_kv_row(float* table_dst, const float* f,
                               const std::uint16_t* h, bool half, int kv_dim) {
  if (half) {
    for (int i = 0; i < kv_dim; ++i) {
      table_dst[i] = cpu::half_to_float(h[i]);
    }
  } else {
    std::memcpy(table_dst, f, sizeof(float) * static_cast<std::size_t>(kv_dim));
  }
}

inline void table_load_kv_row(float* f, std::uint16_t* h, bool half,
                              const float* table_src, int kv_dim) {
  if (half) {
    for (int i = 0; i < kv_dim; ++i) {
      h[i] = cpu::float_to_half(table_src[i]);
    }
  } else {
    std::memcpy(f, table_src, sizeof(float) * static_cast<std::size_t>(kv_dim));
  }
}

/// i8 KV rows move as stored bytes plus one float scale per 32 values, so a
/// snapshot hit restores the exact quantized row the cold path would have
/// written (deterministic quantize of identical values). No arithmetic runs
/// here; the tier tag still keeps q8 snapshots away from f32/f16 models.
inline void table_store_kv_q8_row(std::int8_t* table_q8, float* table_scales,
                                  const std::int8_t* src_q8,
                                  const float* src_scales, int kv_dim) {
  std::memcpy(table_q8, src_q8,
              sizeof(std::int8_t) * static_cast<std::size_t>(kv_dim));
  std::memcpy(table_scales, src_scales,
              sizeof(float) * static_cast<std::size_t>(kv_dim / 32));
}

inline void table_load_kv_q8_row(std::int8_t* dst_q8, float* dst_scales,
                                 const std::int8_t* table_q8,
                                 const float* table_scales, int kv_dim) {
  std::memcpy(dst_q8, table_q8,
              sizeof(std::int8_t) * static_cast<std::size_t>(kv_dim));
  std::memcpy(dst_scales, table_scales,
              sizeof(float) * static_cast<std::size_t>(kv_dim / 32));
}

/// Maps a supported weight type onto the kernel's quant kind. Q8_0 has fused
/// kernels of its own, so it is not routed through this path.
bool to_quant_kind(gguf::TensorType type, cpu::QuantKind& kind) {  switch (type) {
    case gguf::TensorType::Q4_K:
      kind = cpu::QuantKind::Q4_K;
      return true;
    case gguf::TensorType::Q5_K:
      kind = cpu::QuantKind::Q5_K;
      return true;
    case gguf::TensorType::Q6_K:
      kind = cpu::QuantKind::Q6_K;
      return true;
    case gguf::TensorType::Q4_0:
      kind = cpu::QuantKind::Q4_0;
      return true;
    case gguf::TensorType::Q5_0:
      kind = cpu::QuantKind::Q5_0;
      return true;
    case gguf::TensorType::Q5_1:
      kind = cpu::QuantKind::Q5_1;
      return true;
    default:
      return false;
  }
}

}  // namespace

bool Qwen2::auto_kv_half(int context_limit) {
  const int declared = context_limit > 0 ? context_limit : kDefaultContext;
  return declared > kAutoKvHalfContext;
}

void Qwen2::set_sparse_config(const SparseConfig& config) {
  if (config.enabled && config.stride < 2) {
    throw std::runtime_error("sparse: stride must be >= 2");
  }
  if (config.enabled && (config.sink < 0 || config.window < 1)) {
    throw std::runtime_error("sparse: sink must be >= 0 and window >= 1");
  }
  sparse_ = config;
}

std::vector<int> build_sparse_index(int span, const SparseConfig& config) {
  std::vector<int> kept;
  if (span <= 0) {
    return kept;
  }
  if (!config.enabled || span <= config.sink + config.window) {
    kept.resize(static_cast<std::size_t>(span));
    for (int position = 0; position < span; ++position) {
      kept[static_cast<std::size_t>(position)] = position;
    }
    return kept;
  }
  const int stride = config.stride < 2 ? 2 : config.stride;
  kept.reserve(static_cast<std::size_t>(config.sink + config.window +
                                        span / stride + 1));
  const int sink_end = std::min(config.sink, span);
  for (int position = 0; position < sink_end; ++position) {
    kept.push_back(position);
  }
  const int window_start = span - config.window;
  for (int position = sink_end; position < window_start; position += stride) {
    kept.push_back(position);
  }
  for (int position = std::max(window_start, sink_end); position < span;
       ++position) {
    kept.push_back(position);
  }
  return kept;
}

Qwen2Config read_config(const gguf::File& file) {
  const std::string architecture = file.get_string("general.architecture", "");
  if (architecture.empty()) {
    throw std::runtime_error("model has no general.architecture");
  }
  const std::string prefix = architecture + ".";

  // Metadata integers are narrowed to int for the config. A negative signed
  // value or a value above INT_MAX must be rejected, not truncated/wrapped:
  // as_u64 maps negatives to huge unsigned values, and static_cast<int> of
  // 2^32+1 would otherwise silently become 1.
  const auto read_int_meta = [&file, &prefix](const char* key,
                                              std::uint64_t fallback) -> int {
    const std::uint64_t value = file.get_u64(prefix + key, fallback);
    if (value > static_cast<std::uint64_t>(
                    std::numeric_limits<int>::max())) {
      throw std::runtime_error(std::string("model configuration: ") + key +
                               " is out of range");
    }
    return static_cast<int>(value);
  };

  Qwen2Config config;
  config.block_count = read_int_meta("block_count", 0);
  config.embedding_length = read_int_meta("embedding_length", 0);
  config.feed_forward_length = read_int_meta("feed_forward_length", 0);
  config.head_count = read_int_meta("attention.head_count", 0);
  config.head_count_kv = read_int_meta(
      "attention.head_count_kv", static_cast<std::uint64_t>(config.head_count));
  config.context_length = read_int_meta("context_length", 0);
  config.rms_epsilon = static_cast<float>(
      file.get_f64(prefix + "attention.layer_norm_rms_epsilon", -1.0));
  if (config.rms_epsilon < 0.0F) {
    // Older files (and the first Qwen2 exports) name the key without the
    // `attention.` infix; the value is the same contract either way.
    config.rms_epsilon = static_cast<float>(
        file.get_f64(prefix + "layer_norm_rms_epsilon", 1e-6));
  }
  config.rope_theta =
      static_cast<float>(file.get_f64(prefix + "rope.freq_base", 10000.0));
  // Interleaved RoPE pairs consecutive elements (ggml NORM); NeoX pairs the
  // halves. Only families verified against the reference enable it here.
  std::string arch_lower = architecture;
  for (char& letter : arch_lower) {
    letter =
        static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
  }
  config.rope_interleaved = arch_lower.find("llama") != std::string::npos;

  // YaRN magnitude scale (`rope.scaling.attn_factor`, Phi-3's 1.19024):
  // the reference multiplies every cos/sin entry by it. Absent key means
  // 1.0, which leaves every existing model bit-identical.
  config.rope_attn_factor = static_cast<float>(
      file.get_f64(prefix + "rope.scaling.attn_factor", 1.0));
  // Long/short factor selection pivots on the original context length;
  // 0 falls back to the file context at load, mirroring n_ctx_train.
  config.rope_orig_context =
      read_int_meta("rope.scaling.original_context_length", 0);

  // Only the no-blend scalings run here: linear, su/longrope (explicit
  // per-dim factors, possibly absent), or no key at all. Classic YaRN
  // interpolation blending (ext_factor) has no path yet and stops loudly
  // instead of running unblended.
  const std::string scaling_type =
      file.get_string(prefix + "rope.scaling.type", "");
  if (!scaling_type.empty() && scaling_type != "linear" &&
      scaling_type != "su" && scaling_type != "longrope") {
    throw std::runtime_error("unsupported rope scaling type: " + scaling_type);
  }

  // The tokenizer metadata names the ids that end a sequence. A file without
  // them keeps -1, which never matches a real token. A key that is present
  // but not numeric is a malformed contract, not token 0.
  const auto read_token_id = [&file](const char* key) -> int {
    const gguf::Value* value = file.find(key);
    if (value == nullptr) {
      return -1;
    }
    switch (value->type) {
      case gguf::ValueType::Uint8:
      case gguf::ValueType::Uint16:
      case gguf::ValueType::Uint32:
      case gguf::ValueType::Uint64:
        return static_cast<int>(value->unsigned_value);
      case gguf::ValueType::Int8:
      case gguf::ValueType::Int16:
      case gguf::ValueType::Int32:
      case gguf::ValueType::Int64:
        return static_cast<int>(value->signed_value);
      default:
        throw std::runtime_error(std::string("model configuration: ") + key +
                                 " must be an integer");
    }
  };
  config.eos_token_id = read_token_id("tokenizer.ggml.eos_token_id");
  config.eot_token_id = read_token_id("tokenizer.ggml.eot_token_id");

  const auto add_end = [&config](int id) {
    if (id < 0) {
      return;
    }
    for (const int existing : config.end_token_ids) {
      if (existing == id) {
        return;
      }
    }
    config.end_token_ids.push_back(id);
  };
  add_end(config.eos_token_id);
  add_end(config.eot_token_id);
  if (const gguf::Value* ids = file.find("tokenizer.ggml.eos_token_ids");
      ids != nullptr && ids->type == gguf::ValueType::Array) {
    for (const gguf::Value& value : ids->elements) {
      add_end(static_cast<int>(value.as_u64()));
    }
  }
  // Qwen uses <|endoftext|> as BOS, padding and a valid end-of-text token, so
  // a generation that emits it has ended even when it is not the eos id. The
  // same lowercased architecture decides RoPE layout above; `Qwen2` and
  // `qwen2` must not follow different stop rules.
  if (arch_lower.find("qwen") != std::string::npos) {
    if (const gguf::Value* bos = file.find("tokenizer.ggml.bos_token_id");
        bos != nullptr) {
      add_end(static_cast<int>(bos->as_u64()));
    }
  }

  if (config.block_count <= 0 || config.embedding_length <= 0 ||
      config.feed_forward_length <= 0 || config.head_count <= 0 ||
      config.head_count_kv <= 0) {
    throw std::runtime_error("model configuration is incomplete");
  }
  config.head_dim = read_int_meta("attention.key_length",
                                  static_cast<std::uint64_t>(
                                      config.embedding_length /
                                      config.head_count));

  // Grouped-query attention divides the query heads into whole KV groups, and
  // every kernel needs a usable head width. A malformed file is rejected here
  // instead of dividing by zero or silently mis-grouping later.
  if (config.head_dim <= 0) {
    throw std::runtime_error("model reports no usable head dimension");
  }
  if (config.head_dim >
      std::numeric_limits<int>::max() / config.head_count_kv) {
    throw std::runtime_error("model reports an oversized key/value dimension");
  }
  if (config.head_count % config.head_count_kv != 0) {
    throw std::runtime_error(
        "attention head count is not a multiple of the KV head count");
  }
  if (config.embedding_length % config.head_count != 0) {
    throw std::runtime_error(
        "embedding length is not a multiple of the head count");
  }

  // A file that rotates only part of each head (a `rope.dimension_count`
  // below the head width) would silently mis-rotate under the full-head
  // tables built at load. Every file seen so far rotates the whole head;
  // anything else stops here until a partial-RoPE path exists.
  const int rope_dim = read_int_meta("rope.dimension_count", 0);
  if (rope_dim > 0 && rope_dim != config.head_dim) {
    throw std::runtime_error("partial RoPE is not supported");
  }

  // YaRN factor tables ride along in phi3 files. The tables are recorded so
  // a later long-context path can price them; short runs ignore them the
  // same way the harness prices every other unapplied trade.
  config.has_yarn_factors =
      file.tensor("rope_factors_short.weight") != nullptr ||
      file.tensor("rope_factors_long.weight") != nullptr;

  // The vocabulary size is the output projection's row count. With tied
  // word embeddings there is no output tensor, so fall back to the
  // embedding table's row count (same layout, verified row-per-token).
  const auto read_vocab_rows = [](const gguf::TensorInfo* tensor) -> int {
    if (tensor == nullptr || tensor->shape.size() != 2) {
      return 0;
    }
    if (tensor->shape[1] >
        static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error(
          "model configuration: vocabulary size is out of range");
    }
    return static_cast<int>(tensor->shape[1]);
  };
  if (const gguf::TensorInfo* output = file.tensor("output.weight");
      output != nullptr) {
    config.vocab_size = read_vocab_rows(output);
  } else if (const gguf::TensorInfo* embd = file.tensor("token_embd.weight");
             embd != nullptr) {
    config.vocab_size = read_vocab_rows(embd);
  }
  // A metadata-only file has no vocabulary tensor yet; load() rejects the
  // missing tensor before allocating anything. A present tensor must yield a
  // positive vocabulary size.
  return config;
}

std::unique_ptr<Qwen2> Qwen2::load(const std::string& path, std::string& error,
                                   int context_limit, bool eager_vocabulary,
                                   bool kv_half, bool kv_q8, int sequences,
                                   bool warm_pages, bool warm_async) {
  std::unique_ptr<Qwen2> model(new Qwen2());
  const cpu::Features features = cpu::detect().features;
  model->avx2_fma_ = features.avx2 && features.fma;
  try {
    if (kv_half && !features.f16c) {
      throw std::runtime_error("kv: f16 requires F16C on this CPU");
    }
    // The body needs no metadata arrays; building the vocabulary here would cost
    // more than mapping the weights. Unless the caller says it will want them.
    model->file_ =
        gguf::File::open(path, eager_vocabulary, warm_pages, warm_async);
    model->config_ = read_config(model->file_);
    Qwen2Config& config = model->config_;
    if (kv_q8 && config.kv_dim() % 32 != 0) {
      throw std::runtime_error(
          "kv: i8 requires kv_dim to be a multiple of 32");
    }

    model->token_embd_ = model->matrix("token_embd.weight");
    if (model->file_.tensor("output.weight") != nullptr) {
      model->output_ = model->matrix("output.weight");
    } else {
      // Tied word embeddings (e.g. Llama-3.2): the file ships no separate
      // output projection and the token embedding rows double as output
      // rows. GGUF stores embeddings row-per-token, exactly the layout the
      // output matvec expects, so the matrix aliases the same bytes.
      model->output_ = model->token_embd_;
    }
    if (config.vocab_size <= 0) {
      throw std::runtime_error("model configuration is incomplete");
    }
    model->output_norm_ = model->vector("output_norm.weight",
                                        config.embedding_length);

    const int model_context =
        config.context_length > 0 ? config.context_length : kDefaultContext;
    const int requested = context_limit > 0 ? context_limit : kDefaultContext;
    model->context_ = std::min(model_context, std::min(requested, kHardMaxContext));
    if (model->context_ < 1) {
      throw std::runtime_error("model reports no usable context length");
    }

    // The same rule `tge plan` reports, applied rather than printed: an
    // over-large context shrinks to what the budget supports instead of failing
    // on allocation after the work has started.
    const ModelPlan plan = analyse(model->file_, model->context_);
    model->default_decode_threads_ =
        cpu::resolve_decode_threads(plan.parameter_bytes);
    const int requested_sessions = std::max(1, sequences);
    const PlacementDecision decision =
        place(plan, static_cast<std::int64_t>(memory::MemoryBudget{}.snapshot().usable),
              model->context_, requested_sessions);
    if (!decision.weights_fit) {
      throw std::runtime_error("plan: " + decision.reason);
    }
    // Honour place()'s admission decision instead of allocating sequence_count_
    // caches that the plan says do not fit.
    if (decision.max_sessions < requested_sessions) {
      throw std::runtime_error("plan: " + decision.reason);
    }
    if (decision.max_context == 0) {
      throw std::runtime_error("plan: " + decision.reason);
    }
    if (decision.max_context < model->context_) {
      model->context_ = decision.max_context;
    }

    model->layers_.resize(static_cast<std::size_t>(config.block_count));
    char name[96];
    for (int index = 0; index < config.block_count; ++index) {
      Layer& layer = model->layers_[static_cast<std::size_t>(index)];
      const auto make = [index, &name](const char* suffix) {
        std::snprintf(name, sizeof(name), "blk.%d.%s", index, suffix);
        return std::string(name);
      };
      layer.attn_norm = model->vector(make("attn_norm.weight").c_str(),
                                      config.embedding_length);
      layer.ffn_norm = model->vector(make("ffn_norm.weight").c_str(),
                                     config.embedding_length);
      if (model->file_.tensor(make("attn_q.weight").c_str()) != nullptr) {
        layer.wq = model->matrix(make("attn_q.weight").c_str());
        layer.wk = model->matrix(make("attn_k.weight").c_str());
        layer.wv = model->matrix(make("attn_v.weight").c_str());
      } else {
        // Phi-3 fuses the triple: one `attn_qkv` tensor holds the query rows,
        // then the key rows, then the value rows. The query block is a full
        // embedding wide; each key/value block is one KV group wide. The
        // split is by construction, so a fused tensor of any other geometry
        // stops the load instead of running mis-sliced.
        const std::string fused = make("attn_qkv.weight");
        const gguf::TensorInfo* fused_info = model->file_.tensor(fused);
        if (fused_info == nullptr || fused_info->shape.size() != 2 ||
            static_cast<int>(fused_info->shape[0]) != config.embedding_length ||
            static_cast<int>(fused_info->shape[1]) !=
                config.embedding_length + 2 * config.kv_dim()) {
          throw std::runtime_error(
              "block " + std::to_string(index) +
              " has neither attn_q.weight nor a fused attn_qkv.weight");
        }
        layer.wq =
            model->matrix_slice(fused.c_str(), 0, config.embedding_length);
        layer.wk = model->matrix_slice(fused.c_str(), config.embedding_length,
                                       config.kv_dim());
        layer.wv = model->matrix_slice(
            fused.c_str(), config.embedding_length + config.kv_dim(),
            config.kv_dim());
      }
      layer.wo = model->matrix(make("attn_output.weight").c_str());
      if (model->file_.tensor(make("ffn_gate.weight").c_str()) != nullptr) {
        layer.w_gate = model->matrix(make("ffn_gate.weight").c_str());
        layer.w_up = model->matrix(make("ffn_up.weight").c_str());
      } else {
        // Phi-3 fuses the pair: one `ffn_up` tensor holds the gate rows
        // followed by the up rows (the HuggingFace `gate_up_proj` order the
        // GGUF converter preserves). Anything that is not exactly two
        // feed-forward blocks stops here instead of guessing.
        const std::string fused = make("ffn_up.weight");
        const gguf::TensorInfo* fused_info = model->file_.tensor(fused);
        if (fused_info == nullptr || fused_info->shape.size() != 2 ||
            static_cast<int>(fused_info->shape[1]) !=
                2 * config.feed_forward_length) {
          throw std::runtime_error(
              "block " + std::to_string(index) +
              " has neither ffn_gate.weight nor a fused ffn_up.weight");
        }
        layer.w_gate = model->matrix_slice(fused.c_str(), 0,
                                          config.feed_forward_length);
        layer.w_up = model->matrix_slice(fused.c_str(),
                                        config.feed_forward_length,
                                        config.feed_forward_length);
      }
      layer.w_down = model->matrix(make("ffn_down.weight").c_str());

      // QKV bias is optional: older files (e.g. Llama-3.2) omit it, in which
      // case every layer shares one zero vector instead of faulting.
      // Reading through the same pointers keeps the hot loops branch-free.
      if (model->file_.tensor(make("attn_q.bias").c_str()) != nullptr) {
        layer.q_bias = model->vector(make("attn_q.bias").c_str(),
                                     config.embedding_length);
        layer.k_bias = model->vector(make("attn_k.bias").c_str(),
                                     config.kv_dim());
        layer.v_bias = model->vector(make("attn_v.bias").c_str(),
                                     config.kv_dim());
      } else {
        if (model->zero_bias_.size() !=
            static_cast<std::size_t>(config.embedding_length)) {
          model->zero_bias_.assign(
              static_cast<std::size_t>(config.embedding_length), 0.0F);
        }
        layer.q_bias = model->zero_bias_.data();
        layer.k_bias = model->zero_bias_.data();
        layer.v_bias = model->zero_bias_.data();
      }
    }

    const int dim = config.embedding_length;
    const int kv_dim = config.kv_dim();
    model->sequence_count_ = std::max(1, sequences);
    const std::size_t cache_elements =
        static_cast<std::size_t>(model->sequence_count_) *
        static_cast<std::size_t>(config.block_count) * model->context_ * kv_dim;
    model->kv_half_ = kv_half;
    model->kv_q8_ = kv_q8 && !kv_half;
    if (kv_half) {
      model->k_cache_half_.resize(cache_elements);
      model->v_cache_half_.resize(cache_elements);
    } else if (model->kv_q8_) {
      model->k_cache_q8_.resize(cache_elements);
      model->v_cache_q8_.resize(cache_elements);
      model->k_cache_q8_scales_.resize(cache_elements / 32);
      model->v_cache_q8_scales_.resize(cache_elements / 32);
    } else {
      model->k_cache_.resize(cache_elements);
      model->v_cache_.resize(cache_elements);
    }

    model->x_.assign(static_cast<std::size_t>(dim), 0.0F);
    model->h_.assign(static_cast<std::size_t>(dim), 0.0F);
    model->q_.assign(static_cast<std::size_t>(dim), 0.0F);
    model->k_.assign(static_cast<std::size_t>(kv_dim), 0.0F);
    model->v_.assign(static_cast<std::size_t>(kv_dim), 0.0F);
    model->attn_.assign(static_cast<std::size_t>(dim), 0.0F);
    model->gate_.assign(static_cast<std::size_t>(config.feed_forward_length),
                        0.0F);
    model->up_.assign(static_cast<std::size_t>(config.feed_forward_length),
                      0.0F);
    model->logits_.assign(static_cast<std::size_t>(config.vocab_size), 0.0F);
    model->logits_batch_.resize(
        static_cast<std::size_t>(std::min(kPrefillChunk, model->context_)) *
        static_cast<std::size_t>(config.vocab_size));
    model->verify_logits_.resize(
        static_cast<std::size_t>(kSpeculativeBatch) *
        static_cast<std::size_t>(config.vocab_size));
    const std::size_t prefill_rows = static_cast<std::size_t>(
        std::min(kPrefillChunk, model->context_));
    // Attention writes one score slice per parallel task. Decode uses one
    // per query head; prefill uses one per (chunk token, head) so short
    // prompts still fill the pool (4 tokens x 14 heads = 56 tasks).
    const std::size_t score_rows =
        prefill_rows * static_cast<std::size_t>(config.head_count);
    model->scores_.resize(score_rows * static_cast<std::size_t>(model->context_));
    const int kv_heads = config.head_count_kv;
    const int group = config.head_count / kv_heads;
    const std::size_t gqa_states =
        std::max(static_cast<std::size_t>(kSpeculativeBatch),
                 prefill_rows) *
        static_cast<std::size_t>(kv_heads) * kMaxGqaChunks *
        static_cast<std::size_t>(group);
    model->group_maxima_.assign(gqa_states, 0.0F);
    model->group_sums_.assign(gqa_states, 0.0F);
    model->group_acc_.assign(
        gqa_states * static_cast<std::size_t>(config.head_dim), 0.0F);
    model->batch_x_.assign(prefill_rows * static_cast<std::size_t>(dim), 0.0F);
    model->batch_h_.assign(prefill_rows * static_cast<std::size_t>(dim), 0.0F);
    model->batch_q_.assign(prefill_rows * static_cast<std::size_t>(dim), 0.0F);
    model->batch_attn_.assign(prefill_rows * static_cast<std::size_t>(dim), 0.0F);
    model->batch_k_.assign(prefill_rows * static_cast<std::size_t>(kv_dim), 0.0F);
    model->batch_v_.assign(prefill_rows * static_cast<std::size_t>(kv_dim), 0.0F);
    model->batch_gate_.assign(
        prefill_rows * static_cast<std::size_t>(config.feed_forward_length), 0.0F);
    model->batch_up_.assign(
        prefill_rows * static_cast<std::size_t>(config.feed_forward_length), 0.0F);

    // Every layer and head rotates by the same angle at a given position, so
    // the trigonometry is done once here instead of per head per layer.
    const int half = config.head_dim / 2;
    std::vector<float> frequencies(static_cast<std::size_t>(half));
    for (int index = 0; index < half; ++index) {
      frequencies[static_cast<std::size_t>(index)] =
          std::pow(config.rope_theta,
                   -2.0F * static_cast<float>(index) /
                       static_cast<float>(config.head_dim));
    }

    // YaRN per-dim factors, mirroring get_rope_factors: the long set serves
    // runs past the original context length, the short set everything below
    // it — and a missing selected set means all-ones, even when the other
    // exists. The Phi export carries neither per-block tensor, so both
    // paths are standard angles; only the magnitude scale below applies.
    {
      const int orig_ctx = config.rope_orig_context > 0
                               ? config.rope_orig_context
                               : config.context_length;
      char probe[96];
      std::snprintf(probe, sizeof(probe), "blk.0.rope_factors_%s.weight",
                    model->context_ > orig_ctx ? "long" : "short");
      const gguf::TensorInfo* factors = model->file_.tensor(probe);
      if (factors != nullptr) {
        if (factors->type != gguf::TensorType::F32 ||
            static_cast<int>(factors->elements) != half) {
          throw std::runtime_error(
              std::string("wrong shape for YaRN factors: ") + probe);
        }
        const float* values = reinterpret_cast<const float*>(
            model->file_.tensor_data(*factors));
        for (int index = 0; index < half; ++index) {
          if (values[index] <= 0.0F) {
            throw std::runtime_error(
                std::string("non-positive YaRN factor: ") + probe);
          }
          frequencies[static_cast<std::size_t>(index)] /= values[index];
        }
      }
    }

    model->rope_cos_.resize(static_cast<std::size_t>(model->context_) *
                            static_cast<std::size_t>(half));
    model->rope_sin_.resize(model->rope_cos_.size());
    // Duplicated copies for the interleaved AVX2 kernel: each coefficient
    // twice in a row so one vector load covers 4 consecutive pairs.
    model->rope_cos_dup_.resize(model->rope_cos_.size() * 2);
    model->rope_sin_dup_.resize(model->rope_cos_.size() * 2);
    for (int position = 0; position < model->context_; ++position) {
      const std::size_t base =
          static_cast<std::size_t>(position) * static_cast<std::size_t>(half);
      for (int index = 0; index < half; ++index) {
        // YaRN magnitude scale: the reference multiplies every table entry
        // by attn_factor (Phi-3's 1.19024), which sharpens attention by its
        // square. 1.0 on every other file, so the multiply is free there.
        const float angle = static_cast<float>(position) *
                            frequencies[static_cast<std::size_t>(index)];
        const float cosine =
            std::cos(angle) * config.rope_attn_factor;
        const float sine =
            std::sin(angle) * config.rope_attn_factor;
        model->rope_cos_[base + static_cast<std::size_t>(index)] = cosine;
        model->rope_sin_[base + static_cast<std::size_t>(index)] = sine;
        model->rope_cos_dup_[(base + static_cast<std::size_t>(index)) * 2] =
            cosine;
        model->rope_cos_dup_[(base + static_cast<std::size_t>(index)) * 2 + 1] =
            cosine;
        model->rope_sin_dup_[(base + static_cast<std::size_t>(index)) * 2] =
            sine;
        model->rope_sin_dup_[(base + static_cast<std::size_t>(index)) * 2 + 1] =
            sine;
      }
    }

    // Each instance starts with an empty per-model prefix table: no
    // cross-model or cross-load state exists to clear.
    return model;
  } catch (const std::exception& exception) {
    error = exception.what();
    return nullptr;
  }
}

void Qwen2::set_threads(int threads) {
  if (threads == threads_ && decode_pool_ && prefill_pool_) {
    return;
  }
  threads_ = threads;
  decode_pool_.reset();
  prefill_pool_.reset();
  short_prefill_pool_.reset();
  tiny_prefill_pool_.reset();
  mid_prefill_pool_.reset();
  long_prefill_pool_.reset();
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
core::ThreadPool& Qwen2::create_decode_pool() const {
  const int size = decode_threads();
  decode_pool_ = std::make_unique<core::ThreadPool>(size, pin_threads_);
  return *decode_pool_;
}

core::ThreadPool& Qwen2::prefill_pool() const {
  if (!prefill_pool_) {
    prefill_pool_ =
        std::make_unique<core::ThreadPool>(prefill_threads(), false);
  }
  return *prefill_pool_;
}

core::ThreadPool& Qwen2::tiny_prefill_pool() const {
  if (!tiny_prefill_pool_) {
    int size = 8;
    const int logical = cpu::resolve_thread_count(0);
    if (size > logical) {
      size = logical;
    }
    tiny_prefill_pool_ = std::make_unique<core::ThreadPool>(size, false);
  }
  return *tiny_prefill_pool_;
}

core::ThreadPool& Qwen2::short_prefill_pool() const {
  if (!short_prefill_pool_) {
    // 12 workers measured best for short chunks on small-width models once
    // the tier also applies to default invocations (identical ids).
    int size = 12;
    const int logical = cpu::resolve_thread_count(0);
    if (size < 1) {
      size = logical;
    }
    if (size > logical) {
      size = logical;
    }
    short_prefill_pool_ = std::make_unique<core::ThreadPool>(size, false);
  }
  return *short_prefill_pool_;
}

int Qwen2::prefill_threads() const {
  if (prefill_threads_override_ > 0) {
    return prefill_threads_override_;
  }
  const int hw = cpu::resolve_thread_count(0);
  // Phase-specific plan: prefill is compute-bound, so it takes every logical
  // core even when the user asked decode down to a few threads for the
  // bandwidth wall. Unpinned: E-cores contribute throughput here and the
  // dynamic work-stealing absorbs their slower pace.
  if (threads_ > 0) {
    return std::max(threads_, hw);
  }
  return hw;
}

void Qwen2::set_prefill_threads(int threads) {
  if (threads == prefill_threads_override_ && prefill_pool_) {
    return;
  }
  prefill_threads_override_ = threads;
  prefill_pool_.reset();
}

void Qwen2::set_pin_threads(bool pin) {
  if (pin == pin_threads_ && decode_pool_) {
    return;
  }
  pin_threads_ = pin;
  decode_pool_.reset();
}

core::ThreadPool& Qwen2::long_prefill_pool() const {
  if (!long_prefill_pool_) {
    int size = 14;
    const int logical = cpu::resolve_thread_count(0);
    if (size > logical) {
      size = logical;
    }
    long_prefill_pool_ = std::make_unique<core::ThreadPool>(size, false);
  }
  return *long_prefill_pool_;
}

core::ThreadPool& Qwen2::mid_prefill_pool() const {
  if (!mid_prefill_pool_) {
    int size = 13;
    const int logical = cpu::resolve_thread_count(0);
    if (size > logical) {
      size = logical;
    }
    mid_prefill_pool_ = std::make_unique<core::ThreadPool>(size, false);
  }
  return *mid_prefill_pool_;
}

int Qwen2::effective_prefill_threads() const { return prefill_threads(); }

void Qwen2::set_vnni(bool enabled) {
  if (enabled && !cpu::detect().features.avx_vnni) {
    throw std::invalid_argument(
        "vnni: AVX-VNNI is not available on this CPU");
  }
  vnni_ = enabled;
}

bool Qwen2::wants_gpu_batch(int tokens, gguf::TensorType type) const {
  const bool supported = type == gguf::TensorType::Q8_0 ||
                         type == gguf::TensorType::F32;
  const bool clean = !vnni_ && !scalar_kernels_ &&
                     attention_mode_ != AttentionMode::Scalar;
  return gpu::eligible_batch(use_gpu_requested_, tokens, supported, clean);
}

bool Qwen2::wants_gpu_gqa(int span) const {
  const int threads = decode_threads();
  // uses_gqa() already encodes the grouped schedule floor (span >= 256 with
  // threads > 1); the sparse subset keeps its exact gather path and the
  // scalar arm keeps the oracle, so neither ever offloads.
  const bool follows = uses_gqa(span - 1);
  const bool dense = !uses_sparse(span - 1) && !scalar_kernels_ &&
                     attention_mode_ != AttentionMode::Scalar;
  return gpu::eligible_gqa(use_gpu_requested_, span, threads, follows, dense);
}

bool Qwen2::wants_gpu_output(gguf::TensorType type) const {
  const bool supported = type == gguf::TensorType::Q8_0 ||
                         type == gguf::TensorType::F32;
  const bool clean = !vnni_ && !scalar_kernels_ &&
                     attention_mode_ != AttentionMode::Scalar;
  return gpu::eligible_decode_output(use_gpu_requested_, supported, clean);
}

const float* Qwen2::output_logits(float* hidden) {
  const int dim = config_.embedding_length;
  // Q8_0 rides the device today; the F32 twin is unwritten, so F32 weights
  // keep the CPU path even when the wish holds.
  if (output_.type == gguf::TensorType::Q8_0 &&
      wants_gpu_output(output_.type) && gpu::use_gpu()) {
    const std::size_t row_bytes =
        static_cast<std::size_t>(dim / cpu::kQ8BlockElements) *
        cpu::kQ8BlockBytes;
    gpu::GemvQ8Result dispatched = gpu::gemv_q8(
        output_.data, static_cast<std::size_t>(output_.rows) * row_bytes,
        output_.rows, dim, row_bytes, hidden, logits_.data());
    if (dispatched.ok) {
      phase_gpu_ns_ +=
          dispatched.alloc_ns + dispatched.h2d_ns + dispatched.submit_ns +
          dispatched.d2h_ns;
      phase_gpu_bytes_ += gpu::hidden_bytes(dim) +
                          gpu::logits_bytes(config_.vocab_size);
      return logits_.data();
    }
  }
  const cpu::Q8Quantized q_out =
      vnni_ ? quantize_activations(hidden, 1, dim) : cpu::Q8Quantized{};
  // The Q8_0 output matrix is ~151k rows — an order of magnitude taller than
  // any layer weight — and the wide, unpinned prefill pool streams it better
  // than the 10-thread decode pool (+6-10% end to end, two 24-pair batches).
  // K-quant outputs (Q6_K here) did not gain and stay on the decode pool.
  const bool wide_output = output_.type == gguf::TensorType::Q8_0;
  matvec(output_, hidden, logits_.data(), vnni_ ? &q_out : nullptr,
         kq8d_head_, wide_output ? &prefill_pool() : nullptr,
         wide_output ? prefill_threads() : 0);
  return logits_.data();
}

Qwen2::Matrix Qwen2::matrix(const char* name) const {
  const gguf::TensorInfo* info = file_.tensor(name);
  if (info == nullptr) {
    throw std::runtime_error(std::string("missing tensor ") + name);
  }
  if (!gguf::type_supported(info->type)) {
    throw std::runtime_error(std::string("unsupported type for ") + name + ": " +
                             gguf::type_name(info->type));
  }
  if (info->shape.size() != 2) {
    throw std::runtime_error(std::string("tensor is not a matrix: ") + name);
  }

  Matrix result;
  result.data = file_.tensor_data(*info);
  if (info->shape[0] == 0 || info->shape[0] > 2147483647ULL ||
      info->shape[1] == 0 || info->shape[1] > 2147483647ULL) {
    throw std::runtime_error(std::string("tensor shape out of range: ") + name);
  }
  result.cols = static_cast<int>(info->shape[0]);
  result.rows = static_cast<int>(info->shape[1]);
  result.type = info->type;

  // The Q8 kernel works in whole 32-element blocks and the K-quants in whole
  // 256-element super-blocks; a row that is not a multiple would silently lose
  // its tail.
  const int block = gguf::type_block_size(result.type);
  if (block == 0 || result.cols % block != 0) {
    throw std::runtime_error(std::string("row width is not a whole ") +
                             gguf::type_name(result.type) + " block: " + name);
  }
  return result;
}

Qwen2::Matrix Qwen2::matrix_slice(const char* name, int row_begin,
                                  int rows) const {
  const gguf::TensorInfo* info = file_.tensor(name);
  if (info == nullptr) {
    throw std::runtime_error(std::string("missing tensor ") + name);
  }
  if (!gguf::type_supported(info->type)) {
    throw std::runtime_error(std::string("unsupported type for ") + name + ": " +
                             gguf::type_name(info->type));
  }
  if (info->shape.size() != 2) {
    throw std::runtime_error(std::string("tensor is not a matrix: ") + name);
  }
  if (info->shape[0] == 0 || info->shape[0] > 2147483647ULL ||
      info->shape[1] == 0 || info->shape[1] > 2147483647ULL) {
    throw std::runtime_error(std::string("tensor shape out of range: ") + name);
  }
  const int total_rows = static_cast<int>(info->shape[1]);
  if (row_begin < 0 || rows <= 0 || row_begin + rows > total_rows) {
    throw std::runtime_error(std::string("row slice is out of range: ") + name);
  }

  Matrix result;
  result.cols = static_cast<int>(info->shape[0]);
  result.rows = rows;
  result.type = info->type;
  // Row stride mirrors the kernels: Q8_0 has no QuantKind mapping (its fused
  // kernels stand alone), F32 is dense, and the K-quants share one helper.
  std::size_t row_bytes = 0;
  if (result.type == gguf::TensorType::F32) {
    row_bytes = static_cast<std::size_t>(result.cols) * sizeof(float);
  } else if (result.type == gguf::TensorType::Q8_0) {
    row_bytes = static_cast<std::size_t>(result.cols / cpu::kQ8BlockElements) *
                cpu::kQ8BlockBytes;
  } else {
    cpu::QuantKind kind;
    if (!to_quant_kind(result.type, kind)) {
      throw std::runtime_error(std::string("unsupported type for ") + name +
                               ": " + gguf::type_name(result.type));
    }
    row_bytes = cpu::quant_row_bytes(kind, result.cols);
  }
  result.data = file_.tensor_data(*info) +
                static_cast<std::size_t>(row_begin) * row_bytes;

  const int block = gguf::type_block_size(result.type);
  if (block == 0 || result.cols % block != 0) {
    throw std::runtime_error(std::string("row width is not a whole ") +
                             gguf::type_name(result.type) + " block: " + name);
  }
  return result;
}

const float* Qwen2::vector(const char* name, int expected) const {
  const gguf::TensorInfo* info = file_.tensor(name);
  if (info == nullptr) {
    throw std::runtime_error(std::string("missing tensor ") + name);
  }
  if (info->type != gguf::TensorType::F32) {
    throw std::runtime_error(std::string("expected F32 for ") + name);
  }
  if (expected < 0 ||
      info->elements != static_cast<std::uint64_t>(expected)) {
    throw std::runtime_error(std::string("wrong length for ") + name);
  }
  return reinterpret_cast<const float*>(file_.tensor_data(*info));
}

void Qwen2::matvec(const Matrix& weight, const float* input,
                   float* output, const cpu::Q8Quantized* quantized,
                   bool allow_kq8d, core::ThreadPool* pool_override,
                   int threads_override) const {
  const std::uint64_t t0 = clock_ns();
  // Decode is memory-bound and synchronisation-sensitive, so it uses the
  // decode pool rather than one worker per logical processor. Sizing each call
  // to the matrix was measured and gave no gain over a flat count, so the
  // simpler rule stands. A caller may still override both for the tall output
  // projection (see output_logits).
  const int workers =
      threads_override > 0 ? threads_override : decode_threads();
  const cpu::GemvConfig config{workers,
                               pool_override != nullptr ? pool_override
                                                        : &decode_pool()};
  if (weight.type == gguf::TensorType::Q8_0) {
    if (vnni_ && quantized != nullptr && quantized->values != nullptr &&
        quantized->scales != nullptr) {
      cpu::Q8BatchArgs args;
      args.data = weight.data;
      args.rows = weight.rows;
      args.cols = weight.cols;
      args.input = input;
      args.tokens = 1;
      args.out = output;
      args.quantized = quantized->values;
      args.quantized_scales = quantized->scales;
      cpu::gemv_q8_batch_vnni(args, config);
      phase_matvec_ns_ += clock_ns() - t0;
      return;
    }
    cpu::Q8GemvArgs args;
    args.data = weight.data;
    args.rows = weight.rows;
    args.cols = weight.cols;
    args.vector = input;
    args.out = output;
    kernels().gemv_q8(args, config);
    phase_matvec_ns_ += clock_ns() - t0;
    return;
  }
  cpu::QuantKind kind;
  if (to_quant_kind(weight.type, kind)) {
    cpu::DequantBatchArgs args;
    args.data = weight.data;
    args.kind = kind;
    args.rows = weight.rows;
    args.cols = weight.cols;
    args.input = input;
    args.tokens = 1;
    args.out = output;
    const bool kq8d_kind =
        kind == cpu::QuantKind::Q4_K || kind == cpu::QuantKind::Q6_K;
    if (allow_kq8d && !scalar_kernels_ && kq8d_kind &&
        cpu::detect().features.avx2) {
      cpu::gemv_dequant_kq8_row_avx2(args, config);
      phase_matvec_ns_ += clock_ns() - t0;
      return;
    }
    if (!scalar_kernels_ &&
        cpu::fused_kv_decode_safe(cpu::detect().features)) {
      if (kind == cpu::QuantKind::Q4_K) {
        cpu::gemv_q4k_fused_avx2(args, config);
        phase_matvec_ns_ += clock_ns() - t0;
        return;
      }
      if (kind == cpu::QuantKind::Q6_K) {
        cpu::gemv_q6k_fused_avx2(args, config);
        phase_matvec_ns_ += clock_ns() - t0;
        return;
      }
      if (kind == cpu::QuantKind::Q5_0 || kind == cpu::QuantKind::Q5_1 ||
          kind == cpu::QuantKind::Q5_K) {
        cpu::gemv_q5_fused_avx2(args, config);
        phase_matvec_ns_ += clock_ns() - t0;
        return;
      }
    }
    kernels().gemv_dequant_batch(args, config);
    phase_matvec_ns_ += clock_ns() - t0;
    return;
  }
  if (weight.type == gguf::TensorType::F32) {
    cpu::GemvArgs args;
    args.rows = weight.rows;
    args.cols = weight.cols;
    args.matrix = reinterpret_cast<const float*>(weight.data);
    args.ldm = weight.cols;
    args.vector = input;
    args.out = output;
    kernels().gemv_f32(args, config);
    phase_matvec_ns_ += clock_ns() - t0;
    return;
  }
  throw std::runtime_error("matvec: unsupported weight type");
}

// Shared prefill batch config: pool width and pool selection for batch
// matvecs. Extracted so the grouped x2 path picks exactly the same
// workers/pool the per-matrix batch_matvec path would pick.
cpu::GemvConfig Qwen2::prefill_batch_config(int tokens, bool prefill) const {
  // Prompt processing is usually compute-bound and takes every logical
  // processor. Measured exception: on a small-width model with a short chunk,
  // 16-way bands are slower than the caller's explicit thread count (pp16
  // 246->371 t/s, pp32 454->588 t/s, 12/12 pairs) while pp64+ and 1536-wide
  // models prefer all cores. Respect --threads only in that measured corner;
  // no --threads and explicit --prefill-threads keep the existing policy.
  int workers = prefill_threads();
  core::ThreadPool* pool = &prefill_pool();
  if (prefill && tiny_hint_ > 0) {
    workers = tiny_hint_;
    pool = &tiny_prefill_pool();
  } else if (prefill && short_hint_ > 0) {
    workers = short_hint_;
    pool = &short_prefill_pool();
  } else if (prefill && mid_hint_ > 0) {
    workers = mid_hint_;
    pool = &mid_prefill_pool();
  } else if (prefill && prefill_hint_ > 0) {
    workers = prefill_hint_;
    pool = &long_prefill_pool();
  } else if (prefill && prefill_threads_override_ <= 0 && threads_ > 0 &&
             config_.embedding_length <= 768) {
    if (tokens <= 64) {
      workers = threads_;
      pool = &short_prefill_pool();
    } else if (tokens <= 128) {
      // Workers for the explicit --threads path keep the measured 12 value;
      // default invocations use mid_hint_ (13) above.
      workers = 12;
      pool = &mid_prefill_pool();
    }
  }
  return cpu::GemvConfig{workers, pool};
}

// Grouped integer K-quant prefill: one activation quantize and one fork-join
// serve wq/wk/wv (all fed by the same hidden state). Returns false for any
// type/shape the grouped kernel does not take; the caller then runs the
// per-matrix batch_matvec calls, so outputs are identical either way.
bool Qwen2::grouped_kq8_batch_matvec(const Matrix* const* matrices,
                                     const float* input,
                                     float* const* outputs, int tokens,
                                     bool float_only) const {
  if (tokens <= 1 || matrices == nullptr || outputs == nullptr) {
    return false;
  }
  cpu::DequantBatchArgs args[3];
  int count = 0;
  for (int item = 0; item < 3; ++item) {
    const Matrix& matrix = *matrices[item];
    cpu::QuantKind kind;
    if (!to_quant_kind(matrix.type, kind)) {
      return false;
    }
    if (kind != cpu::QuantKind::Q4_K && kind != cpu::QuantKind::Q6_K) {
      return false;
    }
    if (matrix.rows <= 0 || matrix.cols != matrices[0]->cols) {
      return false;
    }
    args[count].data = matrix.data;
    args[count].kind = kind;
    args[count].rows = matrix.rows;
    args[count].cols = matrix.cols;
    args[count].input = input;
    args[count].tokens = tokens;
    args[count].out = outputs[item];
    ++count;
  }
  if (!kq8_effective() || scalar_kernels_ || float_only) {
    return false;
  }
  const std::uint64_t start = clock_ns();
  cpu::gemv_dequant_batch_kq8_x2_grouped_avx2(
      args, static_cast<std::size_t>(count), prefill_batch_config(tokens, true));
  phase_matvec_ns_ += clock_ns() - start;
  return true;
}

void Qwen2::batch_matvec(const Matrix& weight, const float* input,
                         float* output, int tokens,
                         const cpu::Q8Quantized* quantized,
                         bool float_only, bool prefill) const {
  if (tokens <= 0) {
    return;
  }
  const std::uint64_t t0 = clock_ns();
  const cpu::GemvConfig config = prefill_batch_config(tokens, prefill);

  // Batch offload: one H2D (activations) + one dispatch + one D2H per mat.
  // Q8_0 rides the device today (F32 twin unwritten, K-quants stay CPU by
  // construction of wants_gpu_batch); any backend hiccup falls through to
  // the exact CPU kernels below.
  if (weight.type == gguf::TensorType::Q8_0 &&
      wants_gpu_batch(tokens, weight.type) && gpu::use_gpu()) {
    const std::size_t row_bytes =
        static_cast<std::size_t>(weight.cols / cpu::kQ8BlockElements) *
        cpu::kQ8BlockBytes;
    gpu::GemmQ8Result dispatched = gpu::gemm_q8(
        weight.data, static_cast<std::size_t>(weight.rows) * row_bytes,
        weight.rows, weight.cols, row_bytes, input, output, tokens);
    if (dispatched.ok) {
      phase_gpu_ns_ +=
          dispatched.alloc_ns + dispatched.h2d_ns + dispatched.submit_ns +
          dispatched.d2h_ns;
      phase_gpu_bytes_ +=
          static_cast<std::uint64_t>(tokens) *
              (gpu::hidden_bytes(weight.cols) +
               gpu::logits_bytes(weight.rows));
      return;
    }
  }

  if (weight.type == gguf::TensorType::Q8_0) {
    if (vnni_ && quantized != nullptr && quantized->values != nullptr &&
        quantized->scales != nullptr) {
      cpu::Q8BatchArgs args;
      args.data = weight.data;
      args.rows = weight.rows;
      args.cols = weight.cols;
      args.input = input;
      args.tokens = tokens;
      args.out = output;
      args.quantized = quantized->values;
      args.quantized_scales = quantized->scales;
      cpu::gemv_q8_batch_vnni(args, config);
      phase_matvec_ns_ += clock_ns() - t0;
      return;
    }
    cpu::Q8BatchArgs args;
    args.data = weight.data;
    args.rows = weight.rows;
    args.cols = weight.cols;
    args.input = input;
    args.tokens = tokens;
    args.out = output;
    const bool tiled = !scalar_kernels_ && !vnni_ &&
                       cpu::detect().features.avx2 &&
                       cpu::detect().features.fma && weight.rows <= 16384 &&
                       weight.rows % 2 == 0 && tokens % 8 == 0;
    if (tiled) {
      cpu::gemv_q8_batch_tiled_avx2(args, config);
    } else {
      kernels().gemv_q8_batch(args, config);
    }
    phase_matvec_ns_ += clock_ns() - t0;
    return;
  }
  cpu::QuantKind kind;
  if (to_quant_kind(weight.type, kind)) {
    cpu::DequantBatchArgs args;
    args.data = weight.data;
    args.kind = kind;
    args.rows = weight.rows;
    args.cols = weight.cols;
    args.input = input;
    args.tokens = tokens;
    args.out = output;
    // Integer path for prefill-size batches: tokens == 1 keeps the float
    // path in prefill (quantizer costs more than it saves, measured 0.8x),
    // and the scalar oracle keeps the exact path (fidelity must price kq8,
    // never assume it) — same `clean` idiom as the GPU/vNNI gates.
    // forward_batch passes float_only = !batch_integer_: with integer
    // rows on, a solo non-prefill row must take the same integer kernel
    // as a batched row (wave-122 occupancy fix - tokens == 1 used to fall
    // through to float, making one token's logits depend on batch
    // occupancy, the continuous-batch LEAK class, 2026-11-04).
    // Prefills pair two tokens per weight pass: the weight block decode
    // dominates and is shared across the pair, and an odd tail token takes the
    // single-token dot inside the paired kernel.
    if (kq8_effective() && !scalar_kernels_ && !float_only &&
        (tokens > 1 || !prefill) &&
        (kind == cpu::QuantKind::Q4_K || kind == cpu::QuantKind::Q6_K)) {
      cpu::gemv_dequant_batch_kq8_x2_avx2(args, config);
    } else if (!scalar_kernels_ && cpu::detect().features.avx2 &&
               cpu::detect().features.fma && weight.cols >= 4096 &&
               weight.rows % 4 == 0 && tokens > 1) {
      // Wide-row projections (the FFN down matrix) reuse one activation load
      // across four dequantized rows; measured +15% to +51% on that shape.
      cpu::gemv_dequant_batch_tiled4_avx2(args, config);
    } else if (!scalar_kernels_ && cpu::detect().features.avx2 &&
               cpu::detect().features.fma && tokens >= 96 &&
               weight.rows % 2 == 0) {
      // Wide verifier passes on the narrow shapes share each activation load
      // across three rows while keeping the row-pair accumulation order.
      cpu::gemv_dequant_batch_tiled3x4_avx2(args, config);
    } else if (!scalar_kernels_ && cpu::detect().features.avx2 &&
               cpu::detect().features.fma && weight.rows % 2 == 0 &&
               tokens > 1) {
      cpu::gemv_dequant_batch_tiled_avx2(args, config);
    } else {
      kernels().gemv_dequant_batch(args, config);
    }
    phase_matvec_ns_ += clock_ns() - t0;
    return;
  }
  if (weight.type == gguf::TensorType::F32) {
    cpu::GemvArgs args;
    args.rows = weight.rows;
    args.cols = weight.cols;
    args.matrix = reinterpret_cast<const float*>(weight.data);
    args.ldm = weight.cols;
    for (int token = 0; token < tokens; ++token) {
      args.vector = input + static_cast<std::size_t>(token) * weight.cols;
      args.out = output + static_cast<std::size_t>(token) * weight.rows;
      kernels().gemv_f32(args, config);
    }
    phase_matvec_ns_ += clock_ns() - t0;
    return;
  }
  throw std::runtime_error("batch_matvec: unsupported weight type");
}

cpu::Q8Quantized Qwen2::quantize_activations(const float* input, int tokens,
                                             int cols) {
  cpu::Q8Quantized result;
  if (!vnni_ || input == nullptr || tokens <= 0 || cols <= 0 ||
      cols % cpu::kQ8BlockElements != 0) {
    return result;
  }
  const std::uint64_t t0 = clock_ns();
  const std::size_t values = static_cast<std::size_t>(tokens) *
                             static_cast<std::size_t>(cols);
  const std::size_t scales =
      static_cast<std::size_t>(tokens) *
      static_cast<std::size_t>(cols / cpu::kQ8BlockElements);
  if (q8_values_.size() < values) {
    q8_values_.resize(values);
  }
  if (q8_scales_.size() < scales) {
    q8_scales_.resize(scales);
  }
  cpu::quantize_q8_batch(input, tokens, cols, q8_values_.data(),
                         q8_scales_.data());
  result.values = q8_values_.data();
  result.scales = q8_scales_.data();
  phase_matvec_ns_ += clock_ns() - t0;
  return result;
}

void Qwen2::dequant_row(const Matrix& weight, int row, float* output) const {
  if (row < 0 || row >= weight.rows) {
    throw std::runtime_error("embedding row out of range");
  }
  if (weight.type == gguf::TensorType::F32) {
    std::memcpy(output, reinterpret_cast<const float*>(weight.data) +
                           static_cast<std::size_t>(row) * weight.cols,
                sizeof(float) * static_cast<std::size_t>(weight.cols));
    return;
  }

  // The embedding table can be any supported format, and "Q4_K_M" deliberately
  // mixes them, so the row stride has to come from the type rather than from an
  // assumed Q8_0 block.
  cpu::QuantKind kind = cpu::QuantKind::Q8_0;
  switch (weight.type) {
    case gguf::TensorType::Q8_0:
      kind = cpu::QuantKind::Q8_0;
      break;
    default:
      if (!to_quant_kind(weight.type, kind)) {
        throw std::runtime_error("embedding has an unsupported type");
      }
      break;
  }

  const std::size_t row_bytes = cpu::quant_row_bytes(kind, weight.cols);
  cpu::dequantize_row(kind,
                      weight.data + static_cast<std::size_t>(row) * row_bytes,
                      output, weight.cols);
}

void Qwen2::reset_phase_timers() const {
  phase_matvec_ns_ = 0;
  phase_attn_ns_ = 0;
  phase_norm_ns_ = 0;
  phase_gpu_ns_ = 0;
  phase_gpu_bytes_ = 0;
}

void Qwen2::rms_norm(float* out, const float* in, const float* weight) const {
  const std::uint64_t t0 = clock_ns();
  const int dim = config_.embedding_length;
  const auto features = cpu::detect().features;
  if (!scalar_kernels_ && features.avx2 && features.fma) {
    cpu::rms_norm_avx2(out, in, weight, dim, config_.rms_epsilon);
    phase_norm_ns_ += clock_ns() - t0;
    return;
  }
  cpu::rms_norm_scalar(out, in, weight, dim, config_.rms_epsilon);
  phase_norm_ns_ += clock_ns() - t0;
}

void Qwen2::apply_rope(float* values, int heads, int position) const {
  const std::uint64_t t0 = clock_ns();
  const int half = config_.head_dim / 2;
  const std::size_t base =
      static_cast<std::size_t>(position) * static_cast<std::size_t>(half);
  const auto features = cpu::detect().features;
  const bool vectorise = !scalar_kernels_ && features.avx2 && features.fma;
  if (config_.rope_interleaved) {
    // Llama-style consecutive pairs; the duplicated tables hold each
    // coefficient twice so one vector load covers four pairs.
    const float* cosines = rope_cos_dup_.data() + base * 2;
    const float* sines = rope_sin_dup_.data() + base * 2;
    if (vectorise) {
      cpu::apply_rope_interleaved_avx2(values, heads, config_.head_dim,
                                       position, cosines, sines);
      phase_norm_ns_ += clock_ns() - t0;
      return;
    }
    cpu::apply_rope_interleaved_scalar(values, heads, config_.head_dim,
                                       position, cosines, sines);
    phase_norm_ns_ += clock_ns() - t0;
    return;
  }
  const float* cosines = rope_cos_.data() + base;
  const float* sines = rope_sin_.data() + base;
  if (vectorise) {
    cpu::apply_rope_avx2(values, heads, config_.head_dim, position, cosines,
                         sines);
    phase_norm_ns_ += clock_ns() - t0;
    return;
  }
  cpu::apply_rope_scalar(values, heads, config_.head_dim, position, cosines,
                         sines);
  phase_norm_ns_ += clock_ns() - t0;
}

void Qwen2::silu_gated(float* gate, const float* up, int count) const {
  const std::uint64_t t0 = clock_ns();
  const auto features = cpu::detect().features;
  if (!scalar_kernels_ && features.avx2 && features.fma) {
    cpu::silu_gated_avx2(gate, up, count);
  } else {
    cpu::silu_gated_scalar(gate, up, count);
  }
  phase_norm_ns_ += clock_ns() - t0;
}

void Qwen2::attention_head(int sequence, int layer, int position, int head,
                           const float* query, float* out,
                           float* scores) const {
  const int head_dim = config_.head_dim;
  const int kv_dim = config_.kv_dim();
  const int group = config_.head_count / config_.head_count_kv;
  const int kv_head = head / group;
  const std::size_t kv_head_offset =
      static_cast<std::size_t>(kv_head) * head_dim;
  const std::size_t layer_base =
      (static_cast<std::size_t>(sequence) * config_.block_count +
       static_cast<std::size_t>(layer)) *
      context_ * kv_dim;

  cpu::AttentionArgs args;
  args.query = query;
  if (kv_half_) {
    args.half = true;
    args.keys_half = k_cache_half_.data() + layer_base + kv_head_offset;
    args.values_half = v_cache_half_.data() + layer_base + kv_head_offset;
  } else if (kv_q8_) {
    args.q8 = true;
    args.keys_q8 = k_cache_q8_.data() + layer_base + kv_head_offset;
    args.values_q8 = v_cache_q8_.data() + layer_base + kv_head_offset;
    args.keys_q8_scales = k_cache_q8_scales_.data() +
                          (layer_base + kv_head_offset) / 32;
    args.values_q8_scales = v_cache_q8_scales_.data() +
                            (layer_base + kv_head_offset) / 32;
  } else {
    args.keys = k_cache_.data() + layer_base + kv_head_offset;
    args.values = v_cache_.data() + layer_base + kv_head_offset;
  }
  args.kv_stride = kv_dim;
  args.span = position + 1;
  args.head_dim = head_dim;
  args.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
  args.scores = scores;
  args.out = out;

  // Static sparse subset (f32 + f16 KV, never the Scalar oracle): the
  // strided kernels walk the kept rows in place with the native stride, so
  // no index build, scratch, or gather. Same gate as before minus the f32
  // restriction; kept order matches build_sparse_index exactly, hence
  // bit-identical outputs. i8 stays excluded (no strided i8 kernel).
  if (sparse_.enabled && !kv_q8_ &&
      attention_mode_ != AttentionMode::Scalar &&
      args.span > sparse_.sink + sparse_.window) {
    if (kv_half_) {
      cpu::attention_head_static_sparse_fp16_avx2(
          args, sparse_.sink, sparse_.window,
          sparse_.stride < 2 ? 2 : sparse_.stride);
    } else {
      cpu::attention_head_static_sparse_avx2(
          args, sparse_.sink, sparse_.window,
          sparse_.stride < 2 ? 2 : sparse_.stride);
    }
  } else if (attention_mode_ == AttentionMode::Scalar) {
    cpu::attention_head_scalar(args);
  } else {
    kernels().attention_head(args);
  }
}

bool Qwen2::uses_gqa(int position) const {
  const int threads = decode_threads();
  return threads > 1 &&
         (attention_mode_ == AttentionMode::Gqa ||
          (attention_mode_ == AttentionMode::Auto && position >= 256));
}

bool Qwen2::uses_sparse(int position) const {
  return sparse_.enabled && !kv_q8_ &&
         attention_mode_ != AttentionMode::Scalar &&
         position + 1 > sparse_.sink + sparse_.window;
}

void Qwen2::attention(int sequence, int layer, int position,
                      const float* queries, float* out_buffer) {
  const std::uint64_t t0 = clock_ns();
  const int heads = config_.head_count;
  const int head_dim = config_.head_dim;
  const int threads = decode_threads();

  // Static sparse takes the per-head loop (with the subset applied inside
  // attention_head) before the GQA schedule: one index list per query shared
  // across the group is future work, and the grouped kernels stay dense.
  if (uses_sparse(position)) {
    core::ThreadPool& pool = decode_pool();
    if (threads <= 1) {
      for (int head = 0; head < heads; ++head) {
        attention_head(sequence, layer, position, head,
                       queries + static_cast<std::size_t>(head) * head_dim,
                       out_buffer + static_cast<std::size_t>(head) * head_dim,
                       scores_.data());
      }
      phase_attn_ns_ += clock_ns() - t0;
      return;
    }
    pool.parallel_for(heads, 1, [&](int head) {
      attention_head(sequence, layer, position, head,
                     queries + static_cast<std::size_t>(head) * head_dim,
                     out_buffer + static_cast<std::size_t>(head) * head_dim,
                     scores_.data() +
                         static_cast<std::size_t>(head) * context_);
    });
    phase_attn_ns_ += clock_ns() - t0;
    return;
  }

  if (uses_gqa(position)) {
    attention_gqa(sequence, layer, position, queries, out_buffer);
    phase_attn_ns_ += clock_ns() - t0;
    return;
  }

  // At short context the pool round trip costs more than the work, so keep the
  // heads inline until there is enough history to pay for it.
  if (threads <= 1 || position < 64) {
    for (int head = 0; head < heads; ++head) {
      attention_head(sequence, layer, position, head,
                     queries + static_cast<std::size_t>(head) * head_dim,
                     out_buffer + static_cast<std::size_t>(head) * head_dim,
                     scores_.data());
    }
    phase_attn_ns_ += clock_ns() - t0;
    return;
  }

  core::ThreadPool& pool = decode_pool();
  pool.parallel_for(heads, 1, [&](int head) {
    attention_head(sequence, layer, position, head,
                   queries + static_cast<std::size_t>(head) * head_dim,
                   out_buffer + static_cast<std::size_t>(head) * head_dim,
                   scores_.data() +
                       static_cast<std::size_t>(head) * context_);
  });
  phase_attn_ns_ += clock_ns() - t0;
}

void Qwen2::attention_gqa(int sequence, int layer, int position,
                          const float* queries, float* out) {
  const int heads = config_.head_count;
  const int kv_heads = config_.head_count_kv;
  const int head_dim = config_.head_dim;
  const int kv_dim = config_.kv_dim();
  const int group = heads / kv_heads;
  const int span = position + 1;
  const int threads = decode_threads();
  // Splitting each KV head into four history chunks balances the last decode
  // wave (16 tasks on 6 workers leaves two idle; 4 chunks is 4-13% faster on
  // the attention phase in the measured 4k-8k windows). Short spans keep the
  // previous split so the extra merge states never dominate a tiny workload.
  const int base_chunks =
      std::min(kMaxGqaChunks,
               std::max(1, (threads * 2 + kv_heads - 1) / kv_heads));
  const int chunks =
      span >= 1024 ? std::min(kMaxGqaChunks, std::max(4, base_chunks))
                   : base_chunks;
  const int chunk_size = (span + chunks - 1) / chunks;
  const int actual_chunks = (span + chunk_size - 1) / chunk_size;
  const std::size_t layer_base =
      (static_cast<std::size_t>(sequence) * config_.block_count +
       static_cast<std::size_t>(layer)) *
      context_ * kv_dim;

  core::ThreadPool& pool = decode_pool();
  pool.parallel_for(kv_heads * actual_chunks, 1, [&](int task) {
    const int kv_head = task / actual_chunks;
    const int chunk = task % actual_chunks;
    const int start = chunk * chunk_size;
    const int count = std::min(chunk_size, span - start);
    const std::size_t state =
        (static_cast<std::size_t>(kv_head) * actual_chunks + chunk) * group;
    const std::size_t head_offset =
        static_cast<std::size_t>(kv_head) * head_dim;
    const std::size_t row_offset = static_cast<std::size_t>(start) * kv_dim;

    cpu::AttentionGroupArgs args;
    args.queries =
        queries + static_cast<std::size_t>(kv_head) * group * head_dim;
    if (kv_half_) {
      args.half = true;
      args.keys_half =
          k_cache_half_.data() + layer_base + head_offset + row_offset;
      args.values_half =
          v_cache_half_.data() + layer_base + head_offset + row_offset;
    } else if (kv_q8_) {
      args.q8 = true;
      args.keys_q8 =
          k_cache_q8_.data() + layer_base + head_offset + row_offset;
      args.values_q8 =
          v_cache_q8_.data() + layer_base + head_offset + row_offset;
      args.keys_q8_scales = k_cache_q8_scales_.data() +
                            (layer_base + head_offset + row_offset) / 32;
      args.values_q8_scales = v_cache_q8_scales_.data() +
                              (layer_base + head_offset + row_offset) / 32;
    } else {
      args.keys = k_cache_.data() + layer_base + head_offset + row_offset;
      args.values = v_cache_.data() + layer_base + head_offset + row_offset;
    }
    args.kv_stride = kv_dim;
    args.count = count;
    args.head_dim = head_dim;
    args.group_heads = group;
    args.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    args.maxima = group_maxima_.data() + state;
    args.sums = group_sums_.data() + state;
    args.accumulators = group_acc_.data() + state * head_dim;
    kernels().attention_group(args);
  });

  // Merge the per-chunk online-softmax states for each query head.
  pool.parallel_for(heads, 1, [&](int head) {
    const int kv_head = head / group;
    const int group_head = head % group;
    const std::size_t base =
        static_cast<std::size_t>(kv_head) *
        static_cast<std::size_t>(actual_chunks) *
        static_cast<std::size_t>(group);
    merge_gqa_chunks(group_maxima_.data(), group_sums_.data(),
                     group_acc_.data(), base, actual_chunks, group, group_head,
                     head_dim, out + static_cast<std::size_t>(head) * head_dim);
  });
}



void Qwen2::attention_gqa_rows(int sequence, int layer, int start_position,
                               int rows, const float* queries, float* out) {
  const int heads = config_.head_count;
  const int kv_heads = config_.head_count_kv;
  const int head_dim = config_.head_dim;
  const int kv_dim = config_.kv_dim();
  const int dim = config_.embedding_length;
  const int group = heads / kv_heads;
  const int threads = decode_threads();
  const int base_chunks =
      std::min(kMaxGqaChunks,
               std::max(1, (threads * 2 + kv_heads - 1) / kv_heads));
  const std::size_t layer_base =
      (static_cast<std::size_t>(sequence) * config_.block_count +
       static_cast<std::size_t>(layer)) *
      context_ * kv_dim;

  core::ThreadPool& pool = decode_pool();
  // Every row keeps the exact chunk count and size its standalone
  // attention_gqa call would choose; the fixed state stride only changes
  // where the per-row scratch lands.
  pool.parallel_for(rows * kv_heads * kMaxGqaChunks, 1, [&](int task) {
    const int row = task / (kv_heads * kMaxGqaChunks);
    const int rest = task % (kv_heads * kMaxGqaChunks);
    const int kv_head = rest / kMaxGqaChunks;
    const int chunk = rest % kMaxGqaChunks;
    const int position = start_position + row;
    const int span = position + 1;
    const int chunks =
        span >= 1024 ? std::min(kMaxGqaChunks, std::max(4, base_chunks))
                     : base_chunks;
    const int chunk_size = (span + chunks - 1) / chunks;
    const int actual_chunks = (span + chunk_size - 1) / chunk_size;
    if (chunk >= actual_chunks) {
      return;
    }
    const int chunk_start = chunk * chunk_size;
    const int count = std::min(chunk_size, span - chunk_start);
    const std::size_t state =
        ((static_cast<std::size_t>(row) * kv_heads + kv_head) *
             kMaxGqaChunks +
         chunk) *
        group;
    const std::size_t head_offset =
        static_cast<std::size_t>(kv_head) * head_dim;
    const std::size_t row_offset = static_cast<std::size_t>(chunk_start) * kv_dim;

    cpu::AttentionGroupArgs args;
    args.queries = queries + static_cast<std::size_t>(row) * dim +
                   static_cast<std::size_t>(kv_head) * group * head_dim;
    if (kv_half_) {
      args.half = true;
      args.keys_half =
          k_cache_half_.data() + layer_base + head_offset + row_offset;
      args.values_half =
          v_cache_half_.data() + layer_base + head_offset + row_offset;
    } else if (kv_q8_) {
      args.q8 = true;
      args.keys_q8 =
          k_cache_q8_.data() + layer_base + head_offset + row_offset;
      args.values_q8 =
          v_cache_q8_.data() + layer_base + head_offset + row_offset;
      args.keys_q8_scales = k_cache_q8_scales_.data() +
                            (layer_base + head_offset + row_offset) / 32;
      args.values_q8_scales = v_cache_q8_scales_.data() +
                              (layer_base + head_offset + row_offset) / 32;
    } else {
      args.keys = k_cache_.data() + layer_base + head_offset + row_offset;
      args.values = v_cache_.data() + layer_base + head_offset + row_offset;
    }
    args.kv_stride = kv_dim;
    args.count = count;
    args.head_dim = head_dim;
    args.group_heads = group;
    args.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    args.maxima = group_maxima_.data() + state;
    args.sums = group_sums_.data() + state;
    args.accumulators = group_acc_.data() + state * head_dim;
    kernels().attention_group(args);
  });

  pool.parallel_for(rows * heads, 1, [&](int task) {
    const int row = task / heads;
    const int head = task % heads;
    const int span = start_position + row + 1;
    const int chunks =
        span >= 1024 ? std::min(kMaxGqaChunks, std::max(4, base_chunks))
                     : base_chunks;
    const int chunk_size = (span + chunks - 1) / chunks;
    const int actual_chunks = (span + chunk_size - 1) / chunk_size;
    const int kv_head = head / group;
    const std::size_t base =
        (static_cast<std::size_t>(row) * kv_heads + kv_head) * kMaxGqaChunks *
        group;
    merge_gqa_chunks(group_maxima_.data(), group_sums_.data(),
                     group_acc_.data(), base, actual_chunks, group,
                     head % group, head_dim,
                     out + static_cast<std::size_t>(row) * dim +
                         static_cast<std::size_t>(head) * head_dim);
  });
}

void Qwen2::merge_gqa_chunks(const float* maxima, const float* sums,
                             const float* accumulators, std::size_t base,
                             int chunks, int group, int group_head,
                             int head_dim, float* out) {
  const auto state_of = [&](int chunk) {
    return base +
           static_cast<std::size_t>(chunk) * static_cast<std::size_t>(group) +
           static_cast<std::size_t>(group_head);
  };
  // Empty chunks (no positive sum) contribute nothing. The rest are combined
  // against the global maximum, so each needs one exp and no rescaling of a
  // running state.
  float maximum = -INFINITY;
  bool any = false;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const std::size_t state = state_of(chunk);
    if (sums[state] > 0.0F) {
      maximum = std::max(maximum, maxima[state]);
      any = true;
    }
  }
  for (int index = 0; index < head_dim; ++index) {
    out[index] = 0.0F;
  }
  if (!any) {
    return;
  }
  float sum = 0.0F;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    const std::size_t state = state_of(chunk);
    const float chunk_sum = sums[state];
    if (!(chunk_sum > 0.0F)) {
      continue;
    }
    const float beta = std::exp(maxima[state] - maximum);
    sum += chunk_sum * beta;
    const float* chunk_acc =
        accumulators + state * static_cast<std::size_t>(head_dim);
    for (int index = 0; index < head_dim; ++index) {
      out[index] += chunk_acc[index] * beta;
    }
  }
  if (sum > 0.0F) {
    const float inverse = 1.0F / sum;
    for (int index = 0; index < head_dim; ++index) {
      out[index] *= inverse;
    }
  } else {
    for (int index = 0; index < head_dim; ++index) {
      out[index] = 0.0F;
    }
  }
}
void Qwen2::attention_batch(int sequence, int layer, int start_position,
                             int tokens) {
  const std::uint64_t t0 = clock_ns();
  const int heads = config_.head_count;
  const int head_dim = config_.head_dim;
  const int dim = config_.embedding_length;

  core::ThreadPool* selected_pool = &prefill_pool();
  int workers = prefill_threads();
  if (tiny_hint_ > 0) {
    selected_pool = &tiny_prefill_pool();
    workers = tiny_hint_;
  } else if (short_hint_ > 0) {
    selected_pool = &short_prefill_pool();
    workers = short_hint_;
  } else if (mid_hint_ > 0) {
    selected_pool = &mid_prefill_pool();
    workers = mid_hint_;
  } else if (prefill_hint_ > 0) {
    selected_pool = &long_prefill_pool();
    workers = prefill_hint_;
  }
  core::ThreadPool& pool = *selected_pool;
  // Query-block attention for the f32/f16 KV tiers: one K/V row feeds the
  // whole prompt chunk instead of one query. i8 stays on the per-token path
  // (its 8k working set is cache-resident, measured neutral).
  if (!kv_q8_ && !sparse_.enabled &&
      attention_mode_ != AttentionMode::Scalar && tokens > 0) {
    const int group = heads / config_.head_count_kv;
    const int kv_dim = config_.kv_dim();
    const std::size_t cache_base =
        (static_cast<std::size_t>(sequence) * config_.block_count +
         static_cast<std::size_t>(layer)) *
        static_cast<std::size_t>(context_) * static_cast<std::size_t>(kv_dim);
    cpu::AttentionBlockArgs block;
    block.queries = batch_q_.data();
    if (kv_half_) {
      block.half = true;
      block.keys_half = k_cache_half_.data() + cache_base;
      block.values_half = v_cache_half_.data() + cache_base;
    } else {
      block.keys = k_cache_.data() + cache_base;
      block.values = v_cache_.data() + cache_base;
    }
    block.tokens = tokens;
    block.start_position = start_position;
    block.head_dim = head_dim;
    block.kv_stride = kv_dim;
    block.query_stride = dim;
    block.score_stride = heads * context_;
    block.context = context_;
    block.scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    block.scores = scores_.data();
    block.out = batch_attn_.data();
    // Split QK by key ranges, then softmax per head, then the value pass over
    // heads x tiles. Few-head models leave workers idle when one head is one
    // task; key ranges have no overlap and each query keeps its key order, so
    // the split is bit-identical.
    int key_chunks = 1;
    if (tokens >= 32 && heads < workers) {
      key_chunks = (2 * workers + heads - 1) / heads;
      // 27 tasks (3 ranges on 9 heads at 14-16 workers) fill two nearly
      // complete claim waves; four ranges leave a short third wave. Two
      // ranges on a 12-head model measured much worse, so the cap stays 3.
      if (key_chunks > 3) {
        key_chunks = 3;
      }
      if (key_chunks < 2) {
        key_chunks = 2;
      }
    }
    int key_bounds[5] = {0, 0, 0, 0, 0};
    const int key_count = start_position + tokens;
    if (key_chunks > 1) {
      const long long total_work =
          static_cast<long long>(start_position) * tokens +
          static_cast<long long>(tokens) * (tokens + 1) / 2;
      long long seen = 0;
      int next = 1;
      for (int key = 0; key < key_count && next < key_chunks; ++key) {
        seen += (key < start_position) ? tokens
                                       : (start_position + tokens - key);
        const long long target = total_work * next / key_chunks;
        if (seen >= target) {
          key_bounds[next++] = key + 1;
        }
      }
      while (next < key_chunks) {
        key_bounds[next++] = key_count;
      }
      key_bounds[key_chunks] = key_count;
    } else {
      key_bounds[1] = key_count;
    }
    pool.parallel_for(heads * key_chunks, 1, [&](int task) {
      const int head = task / key_chunks;
      const int part = task % key_chunks;
      cpu::AttentionBlockArgs per_head = block;
      per_head.kv_head_offset = (head / group) * head_dim;
      per_head.scores =
          block.scores + static_cast<std::size_t>(head) * context_;
      cpu::attention_block_head_qk_avx2(per_head, head, key_bounds[part],
                                        key_bounds[part + 1]);
    });
    pool.parallel_for(heads, 1, [&](int head) {
      cpu::AttentionBlockArgs per_head = block;
      per_head.kv_head_offset = (head / group) * head_dim;
      per_head.scores =
          block.scores + static_cast<std::size_t>(head) * context_;
      cpu::attention_block_head_softmax_avx2(per_head, head);
    });
    constexpr int kValueTile = 8;
    const int tiles = (tokens + kValueTile - 1) / kValueTile;
    pool.parallel_for(heads * tiles, 1, [&](int task) {
      const int head = task / tiles;
      const int tile = task % tiles;
      cpu::AttentionBlockArgs per_head = block;
      per_head.kv_head_offset = (head / group) * head_dim;
      per_head.scores =
          block.scores + static_cast<std::size_t>(head) * context_;
      const int begin = tile * kValueTile;
      const int end = std::min(tokens, begin + kValueTile);
      cpu::attention_block_head_values_avx2(per_head, head, begin, end);
    });
    phase_attn_ns_ += clock_ns() - t0;
    return;
  }
  // i8 KV at long context: run the grouped online-softmax kernel over the
  // whole chunk, one (row, kv_head, key chunk) task and a merge, instead of
  // one full online-softmax pass per (token, head). The grouped kernel is the
  // same one used by decode, so the arithmetic is self-consistent; prefill
  // ids are checked before shipping.
  if (kv_q8_ && tokens >= 32 && uses_gqa(start_position) &&
      !uses_sparse(start_position + tokens - 1)) {
    attention_gqa_rows(sequence, layer, start_position, tokens,
                       batch_q_.data(), batch_attn_.data());
    phase_attn_ns_ += clock_ns() - t0;
    return;
  }
  // Short prompts leave workers idle when parallelising over tokens alone
  // (4 tokens on 6 workers). Split to token x head so every worker has work;
  // each task gets its own score slice. Long prompts keep the token path so
  // the task count stays small.
  if (tokens >= workers) {
    const int kv_heads = config_.head_count_kv;
    const int head_group = heads / kv_heads;
    if (tokens * kv_heads >= workers) {
      // One claim per token x KV head: the same per-head work as the token
      // path, but three times as many tasks to absorb the triangular causal
      // work. Every (token, head) is still computed once in ascending head
      // order, so output and ids are unchanged.
      pool.parallel_for(tokens * kv_heads, 1, [&](int task) {
        const int token = task / kv_heads;
        const int first_head = (task % kv_heads) * head_group;
        const int position = start_position + token;
        const float* queries =
            batch_q_.data() + static_cast<std::size_t>(token) * dim;
        float* out = batch_attn_.data() + static_cast<std::size_t>(token) * dim;
        for (int head = first_head; head < first_head + head_group; ++head) {
          float* scores = scores_.data() +
                          (static_cast<std::size_t>(token) * heads + head) *
                              context_;
          attention_head(sequence, layer, position, head,
                         queries + static_cast<std::size_t>(head) * head_dim,
                         out + static_cast<std::size_t>(head) * head_dim,
                         scores);
        }
      });
    } else {
      pool.parallel_for(tokens, 1, [&](int token) {
        const int position = start_position + token;
        const float* queries =
            batch_q_.data() + static_cast<std::size_t>(token) * dim;
        float* out = batch_attn_.data() + static_cast<std::size_t>(token) * dim;
        for (int head = 0; head < heads; ++head) {
          float* scores = scores_.data() +
                          (static_cast<std::size_t>(token) * heads + head) *
                              context_;
          attention_head(sequence, layer, position, head,
                         queries + static_cast<std::size_t>(head) * head_dim,
                         out + static_cast<std::size_t>(head) * head_dim,
                         scores);
        }
      });
    }
    phase_attn_ns_ += clock_ns() - t0;
    return;
  }
  pool.parallel_for(tokens * heads, 1, [&](int task) {
    const int token = task / heads;
    const int head = task % heads;
    const int position = start_position + token;
    const float* queries =
        batch_q_.data() + static_cast<std::size_t>(token) * dim;
    float* out = batch_attn_.data() + static_cast<std::size_t>(token) * dim;
    float* scores = scores_.data() +
                    (static_cast<std::size_t>(token) * heads + head) *
                        context_;
    attention_head(sequence, layer, position, head,
                   queries + static_cast<std::size_t>(head) * head_dim,
                   out + static_cast<std::size_t>(head) * head_dim, scores);
  });
  phase_attn_ns_ += clock_ns() - t0;
}

const float* Qwen2::forward_batch(const int* tokens, const int* positions,
                                  int count, const int* sequences) {
  if (tokens == nullptr || positions == nullptr || sequences == nullptr ||
      count <= 0) {
    throw std::runtime_error("forward_batch: invalid batch");
  }
  const int dim = config_.embedding_length;
  const int kv_dim = config_.kv_dim();
  const int ffn = config_.feed_forward_length;
  const int heads = config_.head_count;
  const int head_dim = config_.head_dim;
  const int capacity =
      static_cast<int>(batch_x_.size() / static_cast<std::size_t>(dim));
  if (count > capacity) {
    throw std::runtime_error("forward_batch: batch exceeds the prefill rows");
  }
  for (int index = 0; index < count; ++index) {
    if (tokens[index] < 0 || tokens[index] >= config_.vocab_size) {
      throw std::runtime_error("forward_batch: token outside the vocabulary");
    }
    if (positions[index] < 0 || positions[index] >= context_) {
      throw std::runtime_error("forward_batch: position outside the context");
    }
    if (sequences[index] < 0 || sequences[index] >= sequence_count_) {
      throw std::runtime_error("forward_batch: sequence outside the slots");
    }
  }

  for (int index = 0; index < count; ++index) {
    dequant_row(token_embd_, tokens[index],
                batch_x_.data() + static_cast<std::size_t>(index) * dim);
  }

  for (int index = 0; index < config_.block_count; ++index) {
    const Layer& layer = layers_[static_cast<std::size_t>(index)];

    for (int token = 0; token < count; ++token) {
      rms_norm(batch_h_.data() + static_cast<std::size_t>(token) * dim,
               batch_x_.data() + static_cast<std::size_t>(token) * dim,
               layer.attn_norm);
    }
    const cpu::Q8Quantized q_attn_in =
        vnni_ ? quantize_activations(batch_h_.data(), count, dim)
              : cpu::Q8Quantized{};
    const cpu::Q8Quantized* q_attn_in_ptr = vnni_ ? &q_attn_in : nullptr;
    {
      // Integer K-quant prefill first: one quantize and one fork for the
      // triple. Falls back to the per-matrix batch_matvec calls, which
      // produce identical outputs on their own paths.
      const Matrix* qkv_matrices[] = {&layer.wq, &layer.wk, &layer.wv};
      float* qkv_outputs[] = {batch_q_.data(), batch_k_.data(),
                              batch_v_.data()};
      if (!grouped_kq8_batch_matvec(qkv_matrices, batch_h_.data(),
                                    qkv_outputs, count, !batch_integer_)) {
        batch_matvec(layer.wq, batch_h_.data(), batch_q_.data(), count,
                     q_attn_in_ptr, !batch_integer_);
        batch_matvec(layer.wk, batch_h_.data(), batch_k_.data(), count,
                     q_attn_in_ptr, !batch_integer_);
        batch_matvec(layer.wv, batch_h_.data(), batch_v_.data(), count,
                     q_attn_in_ptr, !batch_integer_);
      }
    }

    for (int token = 0; token < count; ++token) {
      const int position = positions[token];
      const int sequence = sequences[token];
      float* q = batch_q_.data() + static_cast<std::size_t>(token) * dim;
      float* k = batch_k_.data() + static_cast<std::size_t>(token) * kv_dim;
      float* v = batch_v_.data() + static_cast<std::size_t>(token) * kv_dim;
      for (int axis = 0; axis < dim; ++axis) {
        q[axis] += layer.q_bias[axis];
      }
      for (int axis = 0; axis < kv_dim; ++axis) {
        k[axis] += layer.k_bias[axis];
        v[axis] += layer.v_bias[axis];
      }
      apply_rope(q, heads, position);
      apply_rope(k, config_.head_count_kv, position);

      const std::size_t slot =
          (static_cast<std::size_t>(sequence) * config_.block_count +
           static_cast<std::size_t>(index)) *
              context_ * kv_dim +
          static_cast<std::size_t>(position) * kv_dim;
      if (kv_half_) {
        std::uint16_t* k_out = k_cache_half_.data() + slot;
        std::uint16_t* v_out = v_cache_half_.data() + slot;
        for (int axis = 0; axis < kv_dim; ++axis) {
          k_out[axis] = cpu::float_to_half(k[axis]);
          v_out[axis] = cpu::float_to_half(v[axis]);
        }
      } else if (kv_q8_) {
        store_kv_q8(k, v, kv_dim, slot, k_cache_q8_.data(),
                    v_cache_q8_.data(), k_cache_q8_scales_.data(),
                    v_cache_q8_scales_.data());
      } else {
        std::memcpy(k_cache_.data() + slot, k,
                    sizeof(float) * static_cast<std::size_t>(kv_dim));
        std::memcpy(v_cache_.data() + slot, v,
                    sizeof(float) * static_cast<std::size_t>(kv_dim));
      }
    }

    core::ThreadPool& attn_pool = prefill_pool();
    const int attn_workers = prefill_threads();
    {
      const std::uint64_t ta0 = clock_ns();
      if (count >= attn_workers) {
        attn_pool.parallel_for(count, 1, [&](int token) {
          const int position = positions[token];
          const int sequence = sequences[token];
          const float* q =
              batch_q_.data() + static_cast<std::size_t>(token) * dim;
          float* out =
              batch_attn_.data() + static_cast<std::size_t>(token) * dim;
          for (int head = 0; head < heads; ++head) {
            float* scores = scores_.data() +
                            (static_cast<std::size_t>(token) * heads + head) *
                                context_;
            attention_head(sequence, index, position, head,
                           q + static_cast<std::size_t>(head) * head_dim,
                           out + static_cast<std::size_t>(head) * head_dim,
                           scores);
          }
        });
      } else {
        attn_pool.parallel_for(count * heads, 1, [&](int task) {
          const int token = task / heads;
          const int head = task % heads;
          const int position = positions[token];
          const int sequence = sequences[token];
          const float* q =
              batch_q_.data() + static_cast<std::size_t>(token) * dim;
          float* out =
              batch_attn_.data() + static_cast<std::size_t>(token) * dim;
          float* scores = scores_.data() +
                          (static_cast<std::size_t>(token) * heads + head) *
                              context_;
          attention_head(sequence, index, position, head,
                         q + static_cast<std::size_t>(head) * head_dim,
                         out + static_cast<std::size_t>(head) * head_dim,
                         scores);
        });
      }
      phase_attn_ns_ += clock_ns() - ta0;
    }

    const cpu::Q8Quantized q_attn_out =
        vnni_ ? quantize_activations(batch_attn_.data(), count, dim)
              : cpu::Q8Quantized{};
    batch_matvec(layer.wo, batch_attn_.data(), batch_h_.data(), count,
                 vnni_ ? &q_attn_out : nullptr, !batch_integer_);
    for (int token = 0; token < count; ++token) {
      float* x = batch_x_.data() + static_cast<std::size_t>(token) * dim;
      const float* residual =
          batch_h_.data() + static_cast<std::size_t>(token) * dim;
      for (int axis = 0; axis < dim; ++axis) {
        x[axis] += residual[axis];
      }
    }

    for (int token = 0; token < count; ++token) {
      rms_norm(batch_h_.data() + static_cast<std::size_t>(token) * dim,
               batch_x_.data() + static_cast<std::size_t>(token) * dim,
               layer.ffn_norm);
    }
    const cpu::Q8Quantized q_ffn =
        vnni_ ? quantize_activations(batch_h_.data(), count, dim)
              : cpu::Q8Quantized{};
    batch_matvec(layer.w_gate, batch_h_.data(), batch_gate_.data(), count,
                 vnni_ ? &q_ffn : nullptr, !batch_integer_);
    batch_matvec(layer.w_up, batch_h_.data(), batch_up_.data(), count,
                 vnni_ ? &q_ffn : nullptr, !batch_integer_);
    const std::size_t activation_elements =
        static_cast<std::size_t>(count) * static_cast<std::size_t>(ffn);
    silu_gated(batch_gate_.data(), batch_up_.data(),
               static_cast<int>(activation_elements));

    const cpu::Q8Quantized q_down =
        vnni_ ? quantize_activations(batch_gate_.data(), count, ffn)
              : cpu::Q8Quantized{};
    batch_matvec(layer.w_down, batch_gate_.data(), batch_h_.data(), count,
                 vnni_ ? &q_down : nullptr, !batch_integer_);
    for (int token = 0; token < count; ++token) {
      float* x = batch_x_.data() + static_cast<std::size_t>(token) * dim;
      const float* residual =
          batch_h_.data() + static_cast<std::size_t>(token) * dim;
      for (int axis = 0; axis < dim; ++axis) {
        x[axis] += residual[axis];
      }
    }
  }

  // Populate-from-batch (1517-S1 port): continuous-bench admissions arrive
  // as exact full prompts [0..P) for one sequence in a single batch call.
  // When such a prompt lands with P>=16 and the table holds no run >= 16
  // over it, snapshot the resident K/V rows so a later prefill_run of the
  // same leading tokens HITs instead of recomputing. f32|f16|i8 (tier-tagged);
  // memcpy-or-exact-cvt only, no arithmetic change. Batch capacity is 64
  // rows, so the scan is trivial.
  {
    int best_seq = -1;
    int best_len = 0;
    for (int row = 0; row < count; ++row) {
      const int seq = sequences[row];
      int run = 0;
      bool contiguous = true;
      for (int other = 0; other < count; ++other) {
        if (sequences[other] != seq) {
          continue;
        }
        if (positions[other] != run) {
          contiguous = false;
          break;
        }
        ++run;
      }
      // `run` is P iff positions are exactly 0..P-1 (run starts at 0).
      if (contiguous && run > best_len) {
        bool has_zero = false;
        for (int other = 0; other < count; ++other) {
          if (sequences[other] == seq && positions[other] == 0) {
            has_zero = true;
            break;
          }
        }
        if (has_zero) {
          best_seq = seq;
          best_len = run;
        }
      }
    }
    if (best_seq >= 0 && best_len >= 16) {
      const int cap = best_len < kMultiPrefixCap ? best_len : kMultiPrefixCap;
      std::vector<int> ordered(static_cast<std::size_t>(cap), -1);
      for (int row = 0; row < count; ++row) {
        if (sequences[row] != best_seq) {
          continue;
        }
        if (positions[row] >= 0 && positions[row] < cap) {
          ordered[static_cast<std::size_t>(positions[row])] = tokens[row];
        }
      }
      bool full = true;
      for (int value : ordered) {
        if (value < 0) {
          full = false;
          break;
        }
      }
      if (full) {
        int best = 0;
        for (int slot = 0; slot < kMultiPrefixSlots; ++slot) {
          const PrefixEntry& entry = prefix_table_[slot];
          if (!entry.valid || entry.layers != config_.block_count ||
              entry.kv_dim != kv_dim || entry.half != kv_half_ ||
              entry.q8 != kv_q8_) {
            continue;
          }
          const int cached = static_cast<int>(entry.tokens.size());
          int run = 0;
          const int limit = cap < cached ? cap : cached;
          while (run < limit && ordered[run] == entry.tokens[run]) {
            ++run;
          }
          if (run > best) {
            best = run;
          }
        }
        if (best < 16) {
          int slot = -1;
          for (int candidate = 0; candidate < kMultiPrefixSlots; ++candidate) {
            if (!prefix_table_[candidate].valid) {
              slot = candidate;
              break;
            }
          }
          bool evict = false;
          if (slot < 0) {
            slot = 0;
            for (int candidate = 1; candidate < kMultiPrefixSlots; ++candidate) {
              if (prefix_table_[candidate].last_use <
                  prefix_table_[slot].last_use) {
                slot = candidate;
              }
            }
            evict = true;
          }
          PrefixEntry& entry = prefix_table_[slot];
          entry.tokens = ordered;
          entry.layers = config_.block_count;
          entry.kv_dim = kv_dim;
          entry.half = kv_half_;
          entry.q8 = kv_q8_;
          entry.k.clear();
          entry.v.clear();
          entry.k_q8.clear();
          entry.v_q8.clear();
          entry.k_q8_scales.clear();
          entry.v_q8_scales.clear();
          // Batch population has no final-row logits; drop any stale ones from
          // the evicted entry so an exact-hit path cannot return old prompt's.
          entry.last_logits.clear();
          if (kv_q8_) {
            entry.k_q8.assign(
                static_cast<std::size_t>(config_.block_count) * cap * kv_dim, 0);
            entry.v_q8.assign(
                static_cast<std::size_t>(config_.block_count) * cap * kv_dim, 0);
            entry.k_q8_scales.assign(
                static_cast<std::size_t>(config_.block_count) * cap * kv_dim / 32,
                0.0F);
            entry.v_q8_scales.assign(
                static_cast<std::size_t>(config_.block_count) * cap * kv_dim / 32,
                0.0F);
          } else {
            entry.k.assign(
                static_cast<std::size_t>(config_.block_count) * cap * kv_dim,
                0.0F);
            entry.v.assign(
                static_cast<std::size_t>(config_.block_count) * cap * kv_dim,
                0.0F);
          }
          for (int layer = 0; layer < config_.block_count; ++layer) {
            for (int pos = 0; pos < cap; ++pos) {
              const std::size_t src =
                  (static_cast<std::size_t>(best_seq) *
                       static_cast<std::size_t>(config_.block_count) +
                   static_cast<std::size_t>(layer)) *
                      static_cast<std::size_t>(context_) *
                      static_cast<std::size_t>(kv_dim) +
                  static_cast<std::size_t>(pos) * static_cast<std::size_t>(kv_dim);
              const std::size_t dst =
                  (static_cast<std::size_t>(layer) *
                       static_cast<std::size_t>(cap) +
                   static_cast<std::size_t>(pos)) *
                  static_cast<std::size_t>(kv_dim);
              const std::size_t scale_dst =
                  (static_cast<std::size_t>(layer) *
                       static_cast<std::size_t>(cap) +
                   static_cast<std::size_t>(pos)) *
                  static_cast<std::size_t>(kv_dim / 32);
              const std::size_t scale_src =
                  (static_cast<std::size_t>(best_seq) *
                       static_cast<std::size_t>(config_.block_count) +
                   static_cast<std::size_t>(layer)) *
                      static_cast<std::size_t>(context_) *
                      static_cast<std::size_t>(kv_dim / 32) +
                  static_cast<std::size_t>(pos) *
                      static_cast<std::size_t>(kv_dim / 32);
              if (kv_q8_) {
                table_store_kv_q8_row(entry.k_q8.data() + dst,
                                      entry.k_q8_scales.data() + scale_dst,
                                      k_cache_q8_.data() + src,
                                      k_cache_q8_scales_.data() + scale_src,
                                      kv_dim);
                table_store_kv_q8_row(entry.v_q8.data() + dst,
                                      entry.v_q8_scales.data() + scale_dst,
                                      v_cache_q8_.data() + src,
                                      v_cache_q8_scales_.data() + scale_src,
                                      kv_dim);
              } else {
                table_store_kv_row(entry.k.data() + dst,
                                   k_cache_.data() + src,
                                   k_cache_half_.data() + src, kv_half_,
                                   kv_dim);
                table_store_kv_row(entry.v.data() + dst,
                                   v_cache_.data() + src,
                                   v_cache_half_.data() + src, kv_half_,
                                   kv_dim);
              }
            }
          }
          entry.last_use = ++prefix_tick_;
          entry.valid = true;
          ++prefix_populates_;
          if (prefix_debug()) {
            if (evict) {
              std::fprintf(stderr, "[cow-mp] EVICT slot=%d\n", slot);
            }
            std::fprintf(stderr,
                         "[cow-mp] POPULATE C=%d layers=%d kv_dim=%d slot=%d "
                         "(batch)\n",
                         cap, config_.block_count, kv_dim, slot);
          }
        }
      }
    }
  }

  for (int token = 0; token < count; ++token) {
    rms_norm(batch_h_.data() + static_cast<std::size_t>(token) * dim,
             batch_x_.data() + static_cast<std::size_t>(token) * dim,
             output_norm_);
  }
  const cpu::Q8Quantized q_out =
      vnni_ ? quantize_activations(batch_h_.data(), count, dim)
            : cpu::Q8Quantized{};
  batch_matvec(output_, batch_h_.data(), logits_batch_.data(), count,
               vnni_ ? &q_out : nullptr, !batch_integer_);
  return logits_batch_.data();
}

int Qwen2::shared_prefix_len(const int* tokens, int count) const {
  if (count <= 0) {
    return 0;
  }
  const int kv_dim = config_.kv_dim();
  int best = 0;
  for (int slot = 0; slot < kMultiPrefixSlots; ++slot) {
    const PrefixEntry& entry = prefix_table_[slot];
    if (!entry.valid || entry.layers != config_.block_count ||
        entry.kv_dim != kv_dim || entry.half != kv_half_ ||
        entry.q8 != kv_q8_) {
      continue;
    }
    const int cached = static_cast<int>(entry.tokens.size());
    int run = 0;
    const int limit = count < cached ? count : cached;
    while (run < limit && tokens[run] == entry.tokens[run]) {
      ++run;
    }
    if (run > best) {
      best = run;
    }
  }
  return best;
}

bool Qwen2::prime_cache_from_table(int sequence, const int* tokens,
                                   int count) {
  if (count < 16 || sequence < 0 || sequence >= sequence_count_) {
    return false;
  }
  const int kv_dim = config_.kv_dim();
  int best_slot = -1;
  int best = 0;
  for (int slot = 0; slot < kMultiPrefixSlots; ++slot) {
    const PrefixEntry& entry = prefix_table_[slot];
    if (!entry.valid || entry.layers != config_.block_count ||
        entry.kv_dim != kv_dim || entry.half != kv_half_ ||
        entry.q8 != kv_q8_) {
      continue;
    }
    const int cached = static_cast<int>(entry.tokens.size());
    int run = 0;
    const int limit = count < cached ? count : cached;
    while (run < limit && tokens[run] == entry.tokens[run]) {
      ++run;
    }
    if (run > best) {
      best = run;
      best_slot = slot;
    }
  }
  if (best_slot < 0 || best < count) {
    return false;
  }
  const PrefixEntry& entry = prefix_table_[best_slot];
  const int cached = static_cast<int>(entry.tokens.size());
  for (int layer = 0; layer < config_.block_count; ++layer) {
    for (int pos = 0; pos < count; ++pos) {
      const std::size_t dst =
          (static_cast<std::size_t>(sequence) *
               static_cast<std::size_t>(config_.block_count) +
           static_cast<std::size_t>(layer)) *
              static_cast<std::size_t>(context_) *
              static_cast<std::size_t>(kv_dim) +
          static_cast<std::size_t>(pos) * static_cast<std::size_t>(kv_dim);
      const std::size_t src =
          (static_cast<std::size_t>(layer) * static_cast<std::size_t>(cached) +
           static_cast<std::size_t>(pos)) *
          static_cast<std::size_t>(kv_dim);
      const std::size_t scale_dst =
          (static_cast<std::size_t>(sequence) *
               static_cast<std::size_t>(config_.block_count) +
           static_cast<std::size_t>(layer)) *
              static_cast<std::size_t>(context_) *
              static_cast<std::size_t>(kv_dim / 32) +
          static_cast<std::size_t>(pos) *
              static_cast<std::size_t>(kv_dim / 32);
      const std::size_t scale_src =
          (static_cast<std::size_t>(layer) * static_cast<std::size_t>(cached) +
           static_cast<std::size_t>(pos)) *
          static_cast<std::size_t>(kv_dim / 32);
      if (kv_q8_) {
        table_load_kv_q8_row(k_cache_q8_.data() + dst,
                             k_cache_q8_scales_.data() + scale_dst,
                             entry.k_q8.data() + src,
                             entry.k_q8_scales.data() + scale_src, kv_dim);
        table_load_kv_q8_row(v_cache_q8_.data() + dst,
                             v_cache_q8_scales_.data() + scale_dst,
                             entry.v_q8.data() + src,
                             entry.v_q8_scales.data() + scale_src, kv_dim);
      } else {
        table_load_kv_row(k_cache_.data() + dst, k_cache_half_.data() + dst,
                          kv_half_, entry.k.data() + src, kv_dim);
        table_load_kv_row(v_cache_.data() + dst, v_cache_half_.data() + dst,
                          kv_half_, entry.v.data() + src, kv_dim);
      }
    }
  }
  if (prefix_debug()) {
    std::fprintf(stderr, "[cow-mp] PRIME seq=%d C=%d slot=%d\n", sequence,
                 count, best_slot);
  }
  return true;
}

#if defined(_MSC_VER)
#define TGE_NOINLINE __declspec(noinline)
#elif defined(__GNUC__)
#define TGE_NOINLINE __attribute__((noinline))
#else
#define TGE_NOINLINE
#endif

TGE_NOINLINE bool Qwen2::grouped_q8_matvec(const Matrix* const* matrices,
                                           const float* input,
                                           float* const* outputs,
                                           int count) const {
  if (count < 2 || count > 3) {
    return false;
  }
  cpu::Q8GemvArgs args[3];
  for (int item = 0; item < count; ++item) {
    if (matrices[item]->type != gguf::TensorType::Q8_0) {
      return false;
    }
    args[item] = {matrices[item]->data, matrices[item]->rows,
                  matrices[item]->cols, input, outputs[item]};
  }
  const cpu::GemvConfig config{decode_threads(), &decode_pool()};
  const std::uint64_t start = clock_ns();
  cpu::gemv_q8_0_group_avx2(args, static_cast<std::size_t>(count), config);
  phase_matvec_ns_ += clock_ns() - start;
  return true;
}

#undef TGE_NOINLINE

#if defined(_MSC_VER)
#define TGE_NOINLINE __declspec(noinline)
#elif defined(__GNUC__)
#define TGE_NOINLINE __attribute__((noinline))
#else
#define TGE_NOINLINE
#endif

// Grouped integer K-quant decode: one fork-join and one activation quantize
// serve wq/wk/wv (all fed by the same hidden state). Returns false for any
// type/shape the grouped kernel does not take; the caller then runs the
// per-matrix matvec calls, so outputs are identical either way.
bool Qwen2::grouped_kq8_matvec(const Matrix* const* matrices,
                               const float* input, float* const* outputs,
                               int count) const {
  if (count < 2 || count > 3) {
    return false;
  }
  cpu::DequantBatchArgs args[3];
  for (int item = 0; item < count; ++item) {
    const Matrix& matrix = *matrices[item];
    cpu::QuantKind kind;
    if (!to_quant_kind(matrix.type, kind)) {
      return false;
    }
    if (kind != cpu::QuantKind::Q4_K && kind != cpu::QuantKind::Q6_K) {
      return false;
    }
    if (matrix.rows <= 0 || matrix.cols != matrices[0]->cols) {
      return false;
    }
    args[item].data = matrix.data;
    args[item].kind = kind;
    args[item].rows = matrix.rows;
    args[item].cols = matrix.cols;
    args[item].input = input;
    args[item].tokens = 1;
    args[item].out = outputs[item];
  }
  const cpu::GemvConfig config{decode_threads(), &decode_pool()};
  const std::uint64_t start = clock_ns();
  cpu::gemv_dequant_kq8_row_grouped_avx2(
      args, static_cast<std::size_t>(count), config);
  phase_matvec_ns_ += clock_ns() - start;
  return true;
}

const float* Qwen2::forward(int token, int position) {
  return forward(0, token, position);
}

const float* Qwen2::forward(int sequence, int token, int position) {
  const bool grouped = config_.embedding_length >= 1024 && !scalar_kernels_ &&
                        !vnni_ && cpu::detect().features.avx2 &&
                        cpu::detect().features.fma;
  return grouped ? forward_impl<true>(sequence, token, position)
                 : forward_impl<false>(sequence, token, position);
}

template <bool Grouped>
TGE_NOINLINE const float* Qwen2::forward_impl(int sequence, int token,
                                              int position) {
  // Guard the public entry point: an out-of-range position would write past the
  // KV cache, an out-of-range token would read past the embedding table, and an
  // out-of-range sequence would address another slot's rows.
  if (token < 0 || token >= config_.vocab_size) {
    throw std::runtime_error("forward: token outside the vocabulary");
  }
  if (position < 0 || position >= context_) {
    throw std::runtime_error("forward: position outside the allocated context");
  }
  if (sequence < 0 || sequence >= sequence_count_) {
    throw std::runtime_error("forward: sequence outside the model");
  }

  const int dim = config_.embedding_length;
  const int kv_dim = config_.kv_dim();
  const int ffn = config_.feed_forward_length;

  dequant_row(token_embd_, token, x_.data());

  // Grouped and sequential decode are separate template specializations, so
  // fallback models contain no grouping branches or temporary arrays in their
  // hot layer loop. Per-layer tensor types still select the exact fallback.

  for (int index = 0; index < config_.block_count; ++index) {
    const Layer& layer = layers_[static_cast<std::size_t>(index)];

    rms_norm(h_.data(), x_.data(), layer.attn_norm);
    const cpu::Q8Quantized q_attn_in =
        vnni_ ? quantize_activations(h_.data(), 1, dim) : cpu::Q8Quantized{};
    const cpu::Q8Quantized* q_attn_in_ptr = vnni_ ? &q_attn_in : nullptr;
    bool grouped = false;
    if constexpr (Grouped) {
      const Matrix* qkv_matrices[] = {&layer.wq, &layer.wk, &layer.wv};
      float* qkv_outputs[] = {q_.data(), k_.data(), v_.data()};
      // Integer K-quant decode first: one fork and one quantize for the
      // triple. Falls through to the Q8_0 group and then the per-matrix
      // calls, which produce identical outputs on their own paths.
      if (kq8d_attn_ && !scalar_kernels_ && cpu::detect().features.avx2) {
        grouped = grouped_kq8_matvec(qkv_matrices, h_.data(), qkv_outputs, 3);
      }
      if (!grouped) {
        grouped = grouped_q8_matvec(qkv_matrices, h_.data(), qkv_outputs, 3);
      }
    }
    if (!grouped) {
      matvec(layer.wq, h_.data(), q_.data(), q_attn_in_ptr, kq8d_attn_);
      matvec(layer.wk, h_.data(), k_.data(), q_attn_in_ptr, kq8d_attn_);
      matvec(layer.wv, h_.data(), v_.data(), q_attn_in_ptr, kq8d_attn_);
    }
    for (int axis = 0; axis < dim; ++axis) {
      q_[static_cast<std::size_t>(axis)] += layer.q_bias[axis];
    }
    for (int axis = 0; axis < kv_dim; ++axis) {
      k_[static_cast<std::size_t>(axis)] += layer.k_bias[axis];
      v_[static_cast<std::size_t>(axis)] += layer.v_bias[axis];
    }

    apply_rope(q_.data(), config_.head_count, position);
    apply_rope(k_.data(), config_.head_count_kv, position);

    const std::size_t layer_base = kv_layer_offset(
        sequence, index, config_.block_count, context_, kv_dim);
    const std::size_t slot =
        layer_base + static_cast<std::size_t>(position) * kv_dim;
    if (kv_half_) {
      std::uint16_t* k_out = k_cache_half_.data() + slot;
      std::uint16_t* v_out = v_cache_half_.data() + slot;
      for (int axis = 0; axis < kv_dim; ++axis) {
        k_out[axis] = cpu::float_to_half(k_[static_cast<std::size_t>(axis)]);
        v_out[axis] = cpu::float_to_half(v_[static_cast<std::size_t>(axis)]);
      }
    } else if (kv_q8_) {
      store_kv_q8(k_.data(), v_.data(), kv_dim, slot, k_cache_q8_.data(),
                  v_cache_q8_.data(), k_cache_q8_scales_.data(),
                  v_cache_q8_scales_.data());
    } else {
      std::memcpy(k_cache_.data() + slot, k_.data(),
                  sizeof(float) * static_cast<std::size_t>(kv_dim));
      std::memcpy(v_cache_.data() + slot, v_.data(),
                  sizeof(float) * static_cast<std::size_t>(kv_dim));
    }

    attention(sequence, index, position, q_.data(), attn_.data());

    const cpu::Q8Quantized q_attn_out =
        vnni_ ? quantize_activations(attn_.data(), 1, dim) : cpu::Q8Quantized{};
    matvec(layer.wo, attn_.data(), h_.data(),
           vnni_ ? &q_attn_out : nullptr, kq8d_attn_);
    for (int axis = 0; axis < dim; ++axis) {
      x_[static_cast<std::size_t>(axis)] += h_[axis];
    }

    rms_norm(h_.data(), x_.data(), layer.ffn_norm);
    const cpu::Q8Quantized q_ffn =
        vnni_ ? quantize_activations(h_.data(), 1, dim) : cpu::Q8Quantized{};
    const cpu::Q8Quantized* q_ffn_ptr = vnni_ ? &q_ffn : nullptr;
    grouped = false;
    if constexpr (Grouped) {
      const Matrix* gate_up_matrices[] = {&layer.w_gate, &layer.w_up};
      float* gate_up_outputs[] = {gate_.data(), up_.data()};
      // Integer K-quant decode first: one fork and one quantize for the
      // pair, mirroring the wq/wk/wv triple above. Falls through to the
      // Q8_0 group and then the per-matrix calls.
      if (kq8d_gate_ && kq8d_up_ && !scalar_kernels_ &&
          cpu::detect().features.avx2) {
        grouped = grouped_kq8_matvec(gate_up_matrices, h_.data(),
                                     gate_up_outputs, 2);
      }
      if (!grouped) {
        grouped =
            grouped_q8_matvec(gate_up_matrices, h_.data(), gate_up_outputs, 2);
      }
    }
    if (!grouped) {
      matvec(layer.w_gate, h_.data(), gate_.data(), q_ffn_ptr, kq8d_gate_);
      matvec(layer.w_up, h_.data(), up_.data(), q_ffn_ptr, kq8d_up_);
    }
    silu_gated(gate_.data(), up_.data(), ffn);
    const cpu::Q8Quantized q_down =
        vnni_ ? quantize_activations(gate_.data(), 1, ffn) : cpu::Q8Quantized{};
    matvec(layer.w_down, gate_.data(), h_.data(),
           vnni_ ? &q_down : nullptr, kq8d_down_);
    for (int axis = 0; axis < dim; ++axis) {
      x_[static_cast<std::size_t>(axis)] += h_[axis];
    }
  }

  rms_norm(h_.data(), x_.data(), output_norm_);
  return output_logits(h_.data());
}

#undef TGE_NOINLINE

const float* Qwen2::prefill(const int* tokens, int count, int start_position,
                            int sequence) {
  // Clear any pending marker left by a previous failed prefill so a throw can
  // never publish logits into a stale or evicted slot.
  prefix_pending_slot_ = -1;
  const float* logits = nullptr;
  try {
    logits = prefill_run(tokens, count, start_position, nullptr, sequence);
  } catch (...) {
    prefix_pending_slot_ = -1;
    throw;
  }
  if (prefix_pending_slot_ >= 0) {
    PrefixEntry& entry = prefix_table_[prefix_pending_slot_];
    entry.last_logits.assign(
        logits, logits + static_cast<std::size_t>(config_.vocab_size));
    prefix_pending_slot_ = -1;
  }
  return logits;
}

const float* Qwen2::prefill_run(const int* tokens, int count, int start_position,
                                float* all_logits, int sequence,
                                bool decode_attention) {
  prefix_pending_slot_ = -1;
  prefill_hint_ = 0;
  short_hint_ = 0;
  mid_hint_ = 0;
  // Reset every tier hint: a stale tiny_hint_ would route later attention
  // (including non-prefill forward_batch) to the tiny pool.
  tiny_hint_ = 0;
  if (count > 128 && count <= 8190 && config_.embedding_length <= 768 &&
      prefill_threads_override_ <= 0) {
    prefill_hint_ = 14;
  } else if (count > 64 && count <= 128 && threads_ == 0 &&
             config_.embedding_length <= 768 &&
             prefill_threads_override_ <= 0) {
    mid_hint_ = 13;
  } else if (count <= 32 && config_.embedding_length <= 768 &&
             prefill_threads_override_ <= 0) {
    // The 8-worker tiny tier now applies to explicit --threads runs too;
    // matvec and attention select the same pool via tiny_hint_.
    tiny_hint_ = 8;
  } else if (count <= 64 &&
             config_.embedding_length <= 768 &&
             prefill_threads_override_ <= 0) {
    // Wave 58: the 12-worker short tier now applies to explicit --threads
    // runs too, matching the tiny tier's routing.
    short_hint_ = 12;
  }
  if (tokens == nullptr || count <= 0) {
    throw std::runtime_error("prefill: empty prompt");
  }
  if (start_position < 0 || start_position + count > context_) {
    throw std::runtime_error("prefill: prompt does not fit in the context");
  }
  for (int index = 0; index < count; ++index) {
    if (tokens[index] < 0 || tokens[index] >= config_.vocab_size) {
      throw std::runtime_error("prefill: token outside the vocabulary");
    }
  }
  const int dim = config_.embedding_length;
  const int kv_dim = config_.kv_dim();
  const int ffn = config_.feed_forward_length;
  const int capacity = static_cast<int>(batch_x_.size() / static_cast<std::size_t>(dim));
  if (all_logits != nullptr && count > capacity) {
    throw std::runtime_error("prefill_run: batched logits need one chunk");
  }

  int consumed = 0;
  // Shared-prefix fast path (H1): when this generate-path call extends the
  // previous prefill_run on the same sequence/start with identical leading
  // tokens, the matching prefix KV rows are already resident, so skip
  // their chunks. Byte-identical by construction (same tokens, same
  // positions, resident rows recomputed nowhere), which the spike proved
  // with 3/3 final-logits memcmp; the verifier path (all_logits) is
  // excluded. Cost when nothing repeats is one integer scan per call.
  {
    std::vector<PrefixRecord>& prefix_records = prefix_records_;
    if (all_logits == nullptr && sequence >= 0) {
      const std::size_t slot = static_cast<std::size_t>(sequence);
      if (prefix_records.size() <= slot) {
        prefix_records.resize(slot + 1);
      }
      PrefixRecord& record = prefix_records[slot];
      if (record.sequence == sequence && record.start == start_position &&
          !record.tokens.empty() &&
          count > static_cast<int>(record.tokens.size())) {
        bool hit = true;
        for (std::size_t i = 0; i < record.tokens.size(); ++i) {
          if (tokens[i] != record.tokens[i]) {
            hit = false;
            break;
          }
        }
        if (hit) {
          consumed = static_cast<int>(record.tokens.size());
        }
      }
      record.sequence = sequence;
      record.start = start_position;
      record.tokens.assign(tokens, tokens + count);
    }
  }
  // Cross-sequence shared-prefix hit: the table holds up to four start-0
  // f32|f16|i8 prefixes (tier-tagged; a snapshot never serves another tier);
  // the longest leading-token run across valid same-geometry slots wins.
  // Requires a common run of at least 16 tokens (one BlockTable block) and
  // a longer prompt, so single-token overlaps never pay the memcmp setup.
  {
    if (all_logits == nullptr && start_position == 0 &&
        sequence >= 0 && consumed == 0) {
      int best_slot = -1;
      int best_run = 0;
      int best_cached = 0;
      for (int slot = 0; slot < kMultiPrefixSlots; ++slot) {
        const PrefixEntry& entry = prefix_table_[slot];
        if (!entry.valid || entry.layers != config_.block_count ||
            entry.kv_dim != kv_dim || entry.half != kv_half_ ||
            entry.q8 != kv_q8_) {
          continue;
        }
        const int cached = static_cast<int>(entry.tokens.size());
        int run = 0;
        const int limit = count < cached ? count : cached;
        while (run < limit && tokens[run] == entry.tokens[run]) {
          ++run;
        }
        if (run > best_run) {
          best_run = run;
          best_slot = slot;
          best_cached = cached;
        }
      }
      const bool exact_hit =
          best_slot >= 0 && best_run >= 16 && count == best_run &&
          static_cast<int>(prefix_table_[best_slot].last_logits.size()) ==
              config_.vocab_size;
      if (exact_hit || (best_slot >= 0 && best_run >= 16 && count > best_run)) {
        // The cached rows are copied for both an exact prompt hit and a
        // longer prompt that extends the cached prefix.
        const int prefix_rows = best_run;
        const PrefixEntry& entry = prefix_table_[best_slot];
        for (int layer = 0; layer < config_.block_count; ++layer) {
          for (int pos = 0; pos < prefix_rows; ++pos) {
            const std::size_t dst =
                (static_cast<std::size_t>(sequence) *
                     static_cast<std::size_t>(config_.block_count) +
                 static_cast<std::size_t>(layer)) *
                    static_cast<std::size_t>(context_) *
                    static_cast<std::size_t>(kv_dim) +
                static_cast<std::size_t>(pos) * static_cast<std::size_t>(kv_dim);
            const std::size_t src =
                (static_cast<std::size_t>(layer) *
                     static_cast<std::size_t>(best_cached) +
                 static_cast<std::size_t>(pos)) *
                static_cast<std::size_t>(kv_dim);
            const std::size_t scale_dst =
                (static_cast<std::size_t>(sequence) *
                     static_cast<std::size_t>(config_.block_count) +
                 static_cast<std::size_t>(layer)) *
                    static_cast<std::size_t>(context_) *
                    static_cast<std::size_t>(kv_dim / 32) +
                static_cast<std::size_t>(pos) *
                    static_cast<std::size_t>(kv_dim / 32);
            const std::size_t scale_src =
                (static_cast<std::size_t>(layer) *
                     static_cast<std::size_t>(best_cached) +
                 static_cast<std::size_t>(pos)) *
                static_cast<std::size_t>(kv_dim / 32);
            if (kv_q8_) {
              table_load_kv_q8_row(k_cache_q8_.data() + dst,
                                   k_cache_q8_scales_.data() + scale_dst,
                                   entry.k_q8.data() + src,
                                   entry.k_q8_scales.data() + scale_src,
                                   kv_dim);
              table_load_kv_q8_row(v_cache_q8_.data() + dst,
                                   v_cache_q8_scales_.data() + scale_dst,
                                   entry.v_q8.data() + src,
                                   entry.v_q8_scales.data() + scale_src,
                                   kv_dim);
            } else {
              table_load_kv_row(k_cache_.data() + dst,
                                k_cache_half_.data() + dst, kv_half_,
                                entry.k.data() + src, kv_dim);
              table_load_kv_row(v_cache_.data() + dst,
                                v_cache_half_.data() + dst, kv_half_,
                                entry.v.data() + src, kv_dim);
            }
          }
        }
        consumed = prefix_rows;
        prefix_table_[best_slot].last_use = ++prefix_tick_;
        ++prefix_hits_;
        prefix_saved_ += prefix_rows;
        if (prefix_debug()) {
          std::fprintf(stderr,
                       "[cow-mp] HIT seq=%d C=%d rows=%d exact=%d hits=%ld "
                       "saved_tok=%ld slot=%d\n",
                       sequence, best_run, prefix_rows, exact_hit ? 1 : 0,
                       prefix_hits_, prefix_saved_, best_slot);
        }
        if (exact_hit) {
          std::memcpy(
              logits_.data(), entry.last_logits.data(),
              sizeof(float) * static_cast<std::size_t>(config_.vocab_size));
          return logits_.data();
        }
      } else if (prefix_debug()) {
        std::fprintf(stderr, "[cow-mp] MISS seq=%d best=%d slot=%d\n",
                     sequence, best_run, best_slot);
      }
    }
  }
  int last_rows = 0;
  const int chunk_limit = count <= 1024 ? capacity : std::min(capacity, 64);
  while (consumed < count) {
    const int chunk = std::min(chunk_limit, count - consumed);
    const int* chunk_tokens = tokens + consumed;
    const int chunk_start = start_position + consumed;
    last_rows = chunk;

    for (int token = 0; token < chunk; ++token) {
      dequant_row(token_embd_, chunk_tokens[token],
                  batch_x_.data() + static_cast<std::size_t>(token) * dim);
    }

    for (int index = 0; index < config_.block_count; ++index) {
      const Layer& layer = layers_[static_cast<std::size_t>(index)];

      for (int token = 0; token < chunk; ++token) {
        rms_norm(batch_h_.data() + static_cast<std::size_t>(token) * dim,
                 batch_x_.data() + static_cast<std::size_t>(token) * dim,
                 layer.attn_norm);
      }

      const cpu::Q8Quantized q_attn_in =
          vnni_ ? quantize_activations(batch_h_.data(), chunk, dim)
                : cpu::Q8Quantized{};
      const cpu::Q8Quantized* q_attn_in_ptr = vnni_ ? &q_attn_in : nullptr;
      batch_matvec(layer.wq, batch_h_.data(), batch_q_.data(), chunk,
                   q_attn_in_ptr, false, true);
      batch_matvec(layer.wk, batch_h_.data(), batch_k_.data(), chunk,
                   q_attn_in_ptr, false, true);
      batch_matvec(layer.wv, batch_h_.data(), batch_v_.data(), chunk,
                   q_attn_in_ptr, false, true);

      for (int token = 0; token < chunk; ++token) {
        float* q = batch_q_.data() + static_cast<std::size_t>(token) * dim;
        float* k = batch_k_.data() + static_cast<std::size_t>(token) * kv_dim;
        float* v = batch_v_.data() + static_cast<std::size_t>(token) * kv_dim;
        for (int axis = 0; axis < dim; ++axis) {
          q[axis] += layer.q_bias[axis];
        }
        for (int axis = 0; axis < kv_dim; ++axis) {
          k[axis] += layer.k_bias[axis];
          v[axis] += layer.v_bias[axis];
        }

        const int position = chunk_start + token;
        apply_rope(q, config_.head_count, position);
        apply_rope(k, config_.head_count_kv, position);

        const std::size_t slot =
            (static_cast<std::size_t>(sequence) * config_.block_count +
             static_cast<std::size_t>(index)) *
                context_ * kv_dim +
            static_cast<std::size_t>(position) * kv_dim;
        if (kv_half_) {
          std::uint16_t* k_out = k_cache_half_.data() + slot;
          std::uint16_t* v_out = v_cache_half_.data() + slot;
          for (int axis = 0; axis < kv_dim; ++axis) {
            k_out[axis] = cpu::float_to_half(k[axis]);
            v_out[axis] = cpu::float_to_half(v[axis]);
          }
        } else if (kv_q8_) {
          store_kv_q8(k, v, kv_dim, slot, k_cache_q8_.data(),
                      v_cache_q8_.data(), k_cache_q8_scales_.data(),
                      v_cache_q8_scales_.data());
        } else {
          std::memcpy(k_cache_.data() + slot, k,
                      sizeof(float) * static_cast<std::size_t>(kv_dim));
          std::memcpy(v_cache_.data() + slot, v,
                      sizeof(float) * static_cast<std::size_t>(kv_dim));
        }
      }

      // Every key and value in this chunk is in the cache before attention
      // runs, so each token sees exactly the causal prefix it should, and the
      // tokens can be attended in parallel.
      if (decode_attention) {
        // Verifier rows must take the same attention path as a sequential
        // decode so an accepted draft can never flip a near tie. The
        // projections are still batched; the grouped schedule runs every row
        // in one dispatch, while short/head/sparse rows stay per row.
        if (uses_gqa(chunk_start) &&
            !uses_sparse(chunk_start + chunk - 1)) {
          attention_gqa_rows(sequence, index, chunk_start, chunk,
                             batch_q_.data(), batch_attn_.data());
        } else {
          for (int token = 0; token < chunk; ++token) {
            attention(sequence, index, chunk_start + token,
                      batch_q_.data() +
                          static_cast<std::size_t>(token) * dim,
                      batch_attn_.data() +
                          static_cast<std::size_t>(token) * dim);
          }
        }
      } else {
        attention_batch(sequence, index, chunk_start, chunk);
      }

      const cpu::Q8Quantized q_attn_out =
          vnni_ ? quantize_activations(batch_attn_.data(), chunk, dim)
                : cpu::Q8Quantized{};
      batch_matvec(layer.wo, batch_attn_.data(), batch_h_.data(), chunk,
                   vnni_ ? &q_attn_out : nullptr, false, true);
      for (int token = 0; token < chunk; ++token) {
        float* x = batch_x_.data() + static_cast<std::size_t>(token) * dim;
        const float* residual =
            batch_h_.data() + static_cast<std::size_t>(token) * dim;
        for (int axis = 0; axis < dim; ++axis) {
          x[axis] += residual[axis];
        }
      }

      for (int token = 0; token < chunk; ++token) {
        rms_norm(batch_h_.data() + static_cast<std::size_t>(token) * dim,
                 batch_x_.data() + static_cast<std::size_t>(token) * dim,
                 layer.ffn_norm);
      }

      const cpu::Q8Quantized q_ffn =
          vnni_ ? quantize_activations(batch_h_.data(), chunk, dim)
                : cpu::Q8Quantized{};
      const cpu::Q8Quantized* q_ffn_ptr = vnni_ ? &q_ffn : nullptr;
      batch_matvec(layer.w_gate, batch_h_.data(), batch_gate_.data(), chunk,
                   q_ffn_ptr, false, true);
      batch_matvec(layer.w_up, batch_h_.data(), batch_up_.data(), chunk,
                   q_ffn_ptr, false, true);
      const std::size_t activation_elements =
          static_cast<std::size_t>(chunk) * static_cast<std::size_t>(ffn);
      silu_gated(batch_gate_.data(), batch_up_.data(),
                 static_cast<int>(activation_elements));

      const cpu::Q8Quantized q_down =
          vnni_ ? quantize_activations(batch_gate_.data(), chunk, ffn)
                : cpu::Q8Quantized{};
      batch_matvec(layer.w_down, batch_gate_.data(), batch_h_.data(), chunk,
                   vnni_ ? &q_down : nullptr, false, true);
      for (int token = 0; token < chunk; ++token) {
        float* x = batch_x_.data() + static_cast<std::size_t>(token) * dim;
        const float* residual =
            batch_h_.data() + static_cast<std::size_t>(token) * dim;
        for (int axis = 0; axis < dim; ++axis) {
          x[axis] += residual[axis];
        }
      }
    }

    consumed += chunk;
  }

  // Shared-prefix populate-only-on-miss: re-scan the table first — a best
  // run >= 16 means this prompt already HIT above, so no populate (no slot
  // waste on hits). On a true miss with >= 16 prompt tokens, fill an
  // invalid slot else the least-recently-used slot. The 16-token floor
  // mirrors the HIT threshold so a 4-token story prompt can never poison a
  // slot for a later 120-token shared prefix.
  {
    if (all_logits == nullptr && start_position == 0 &&
        sequence >= 0 && count >= 16) {
      int best = 0;
      for (int slot = 0; slot < kMultiPrefixSlots; ++slot) {
        const PrefixEntry& entry = prefix_table_[slot];
        if (!entry.valid || entry.layers != config_.block_count ||
            entry.kv_dim != kv_dim || entry.half != kv_half_ ||
            entry.q8 != kv_q8_) {
          continue;
        }
        const int cached = static_cast<int>(entry.tokens.size());
        int run = 0;
        const int limit = count < cached ? count : cached;
        while (run < limit && tokens[run] == entry.tokens[run]) {
          ++run;
        }
        if (run > best) {
          best = run;
        }
      }
      if (best < 16) {
        const int cap = count < kMultiPrefixCap ? count : kMultiPrefixCap;
        int slot = -1;
        for (int candidate = 0; candidate < kMultiPrefixSlots; ++candidate) {
          if (!prefix_table_[candidate].valid) {
            slot = candidate;
            break;
          }
        }
        bool evict = false;
        if (slot < 0) {
          slot = 0;
          for (int candidate = 1; candidate < kMultiPrefixSlots; ++candidate) {
            if (prefix_table_[candidate].last_use <
                prefix_table_[slot].last_use) {
              slot = candidate;
            }
          }
          evict = true;
        }
        PrefixEntry& entry = prefix_table_[slot];
        entry.tokens.assign(tokens, tokens + cap);
        entry.layers = config_.block_count;
        entry.kv_dim = kv_dim;
        entry.half = kv_half_;
        entry.q8 = kv_q8_;
        entry.k.clear();
        entry.v.clear();
        entry.k_q8.clear();
        entry.v_q8.clear();
        entry.k_q8_scales.clear();
        entry.v_q8_scales.clear();
        entry.last_logits.clear();
        if (kv_q8_) {
          entry.k_q8.assign(
              static_cast<std::size_t>(config_.block_count) * cap * kv_dim, 0);
          entry.v_q8.assign(
              static_cast<std::size_t>(config_.block_count) * cap * kv_dim, 0);
          entry.k_q8_scales.assign(
              static_cast<std::size_t>(config_.block_count) * cap * kv_dim / 32,
              0.0F);
          entry.v_q8_scales.assign(
              static_cast<std::size_t>(config_.block_count) * cap * kv_dim / 32,
              0.0F);
        } else {
          entry.k.assign(
              static_cast<std::size_t>(config_.block_count) * cap * kv_dim,
              0.0F);
          entry.v.assign(
              static_cast<std::size_t>(config_.block_count) * cap * kv_dim,
              0.0F);
        }
        for (int layer = 0; layer < config_.block_count; ++layer) {
          for (int pos = 0; pos < cap; ++pos) {
            const std::size_t src =
                (static_cast<std::size_t>(sequence) *
                     static_cast<std::size_t>(config_.block_count) +
                 static_cast<std::size_t>(layer)) *
                    static_cast<std::size_t>(context_) *
                    static_cast<std::size_t>(kv_dim) +
                static_cast<std::size_t>(pos) * static_cast<std::size_t>(kv_dim);
            const std::size_t dst =
                (static_cast<std::size_t>(layer) *
                     static_cast<std::size_t>(cap) +
                 static_cast<std::size_t>(pos)) *
                static_cast<std::size_t>(kv_dim);
            const std::size_t scale_src =
                (static_cast<std::size_t>(sequence) *
                     static_cast<std::size_t>(config_.block_count) +
                 static_cast<std::size_t>(layer)) *
                    static_cast<std::size_t>(context_) *
                    static_cast<std::size_t>(kv_dim / 32) +
                static_cast<std::size_t>(pos) *
                    static_cast<std::size_t>(kv_dim / 32);
            const std::size_t scale_dst =
                (static_cast<std::size_t>(layer) *
                     static_cast<std::size_t>(cap) +
                 static_cast<std::size_t>(pos)) *
                static_cast<std::size_t>(kv_dim / 32);
            if (kv_q8_) {
              table_store_kv_q8_row(entry.k_q8.data() + dst,
                                    entry.k_q8_scales.data() + scale_dst,
                                    k_cache_q8_.data() + src,
                                    k_cache_q8_scales_.data() + scale_src,
                                    kv_dim);
              table_store_kv_q8_row(entry.v_q8.data() + dst,
                                    entry.v_q8_scales.data() + scale_dst,
                                    v_cache_q8_.data() + src,
                                    v_cache_q8_scales_.data() + scale_src,
                                    kv_dim);
            } else {
              table_store_kv_row(entry.k.data() + dst, k_cache_.data() + src,
                                 k_cache_half_.data() + src, kv_half_, kv_dim);
              table_store_kv_row(entry.v.data() + dst, v_cache_.data() + src,
                                 v_cache_half_.data() + src, kv_half_, kv_dim);
            }
          }
        }
        entry.last_use = ++prefix_tick_;
        entry.valid = true;
        prefix_pending_slot_ = slot;
        ++prefix_populates_;
        if (prefix_debug()) {
          if (evict) {
            std::fprintf(stderr, "[cow-mp] EVICT slot=%d\n", slot);
          }
          std::fprintf(stderr,
                       "[cow-mp] POPULATE C=%d layers=%d kv_dim=%d slot=%d\n",
                       cap, config_.block_count, kv_dim, slot);
        }
      }
    }
  }

  if (all_logits != nullptr) {
    for (int token = 0; token < last_rows; ++token) {
      rms_norm(batch_h_.data() + static_cast<std::size_t>(token) * dim,
               batch_x_.data() + static_cast<std::size_t>(token) * dim,
               output_norm_);
    }
    const cpu::Q8Quantized q_out =
        vnni_ ? quantize_activations(batch_h_.data(), last_rows, dim)
              : cpu::Q8Quantized{};
    batch_matvec(output_, batch_h_.data(), all_logits, last_rows,
                 vnni_ ? &q_out : nullptr, false, true);
    const std::size_t last_row =
        static_cast<std::size_t>(last_rows - 1) * config_.vocab_size;
    std::memcpy(logits_.data(), all_logits + last_row,
                sizeof(float) * static_cast<std::size_t>(config_.vocab_size));
    return logits_.data();
  }

  // Only the final prompt token needs logits to seed decoding.
  const std::size_t last = static_cast<std::size_t>(last_rows - 1) * dim;
  std::memcpy(x_.data(), batch_x_.data() + last,
              sizeof(float) * static_cast<std::size_t>(dim));
  rms_norm(h_.data(), x_.data(), output_norm_);
  return output_logits(h_.data());
}

int Qwen2::verify_draft(const int* tokens, int count, int start_position,
                         int* predicted) {
  if (tokens == nullptr || predicted == nullptr) {
    throw std::runtime_error("verify_draft: invalid draft");
  }
  // Single verification path: the logits form computes the same batched pass,
  // and argmax over its rows is exactly what this entry point always did.
  const float* rows = verify_draft_logits(tokens, count, start_position);
  for (int token = 0; token < count; ++token) {
    predicted[token] = argmax(
        rows + static_cast<std::size_t>(token) * config_.vocab_size,
        config_.vocab_size);
  }
  return count;
}

const float* Qwen2::verify_draft_logits(const int* tokens, int count,
                                        int start_position) {
  if (tokens == nullptr || count <= 0 || count > kVerifierMaxRows) {
    throw std::runtime_error("verify_draft_logits: invalid draft");
  }
  const std::size_t required =
      static_cast<std::size_t>(count) *
      static_cast<std::size_t>(config_.vocab_size);
  if (verify_logits_.size() < required) {
    verify_logits_.resize(required);
  }

  prefill_run(tokens, count, start_position, verify_logits_.data(), 0, true);
  return verify_logits_.data();
}

void Qwen2::reset_cache() {
  for (int sequence = 0; sequence < sequence_count_; ++sequence) {
    reset_cache(sequence);
  }
}

void Qwen2::reset_cache(int sequence) {
  if (sequence < 0 || sequence >= sequence_count_) {
    throw std::runtime_error("reset_cache: sequence outside the model");
  }
  const std::size_t per_sequence = static_cast<std::size_t>(config_.block_count) *
                                   static_cast<std::size_t>(context_) *
                                   static_cast<std::size_t>(config_.kv_dim());
  const std::size_t begin = static_cast<std::size_t>(sequence) * per_sequence;
  const std::size_t end = begin + per_sequence;
  if (kv_half_) {
    std::fill(k_cache_half_.begin() + static_cast<std::ptrdiff_t>(begin),
              k_cache_half_.begin() + static_cast<std::ptrdiff_t>(end), 0);
    std::fill(v_cache_half_.begin() + static_cast<std::ptrdiff_t>(begin),
              v_cache_half_.begin() + static_cast<std::ptrdiff_t>(end), 0);
  } else if (kv_q8_) {
    std::fill(k_cache_q8_.begin() + static_cast<std::ptrdiff_t>(begin),
              k_cache_q8_.begin() + static_cast<std::ptrdiff_t>(end), 0);
    std::fill(v_cache_q8_.begin() + static_cast<std::ptrdiff_t>(begin),
              v_cache_q8_.begin() + static_cast<std::ptrdiff_t>(end), 0);
    const std::size_t scale_begin = begin / 32;
    const std::size_t scale_end = end / 32;
    std::fill(k_cache_q8_scales_.begin() +
                  static_cast<std::ptrdiff_t>(scale_begin),
              k_cache_q8_scales_.begin() +
                  static_cast<std::ptrdiff_t>(scale_end),
              0.0F);
    std::fill(v_cache_q8_scales_.begin() +
                  static_cast<std::ptrdiff_t>(scale_begin),
              v_cache_q8_scales_.begin() +
                  static_cast<std::ptrdiff_t>(scale_end),
              0.0F);
  } else {
    std::fill(k_cache_.begin() + static_cast<std::ptrdiff_t>(begin),
              k_cache_.begin() + static_cast<std::ptrdiff_t>(end), 0.0F);
    std::fill(v_cache_.begin() + static_cast<std::ptrdiff_t>(begin),
              v_cache_.begin() + static_cast<std::ptrdiff_t>(end), 0.0F);
  }
}

int Qwen2::argmax(const float* values, int count) {
  if (values == nullptr || count <= 0) {
    throw std::invalid_argument("argmax: null values or empty count");
  }
  static const bool use_avx2 = [] {
    const cpu::Features features = cpu::detect().features;
    return features.avx2 && features.fma;
  }();
  if (use_avx2) {
    return cpu::argmax_avx2(values, count);
  }
  int best = 0;
  float best_value = values[0];
  for (int index = 1; index < count; ++index) {
    if (values[index] > best_value) {
      best_value = values[index];
      best = index;
    }
  }
  return best;
}

}  // namespace tge::models
