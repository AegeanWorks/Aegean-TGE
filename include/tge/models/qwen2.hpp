#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "tge/core/thread_pool.hpp"
#include "tge/cpu/kernels.hpp"
#include "tge/models/gguf.hpp"

namespace tge::cpu {
struct Q8Quantized;
int resolve_decode_threads();
int resolve_decode_threads(std::int64_t parameter_bytes);
}

namespace tge::models {

/// Allocator that default-initializes elements: `vector::resize` allocates the
/// block and constructs each element with no zero store. Large buffers whose
/// every element is written before it is read (KV rows, batched logits,
/// attention score slices, verifier rows) otherwise pay a full memset at load
/// that scales with context — hundreds of MiB at long contexts. Explicit
/// `assign(n, value)` and `std::fill` still initialize, and `Qwen2::reset`
/// keeps its zero fills, so reuse semantics are unchanged.
template <typename T>
struct NoInitAllocator {
  using value_type = T;

  NoInitAllocator() noexcept = default;
  template <typename U>
  NoInitAllocator(const NoInitAllocator<U>&) noexcept {}

  T* allocate(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::bad_alloc();
    }
    return static_cast<T*>(::operator new(count * sizeof(T)));
  }
  void deallocate(T* pointer, std::size_t) noexcept { ::operator delete(pointer); }

  template <typename U>
  struct rebind {
    using other = NoInitAllocator<U>;
  };

  template <typename U, typename... Args>
  void construct(U* pointer, Args&&... args) const {
    if constexpr (sizeof...(args) == 0) {
      ::new (static_cast<void*>(pointer)) U;  // default-init: no zero store
    } else {
      ::new (static_cast<void*>(pointer)) U(std::forward<Args>(args)...);
    }
  }
};

template <typename T>
using NoInitVector = std::vector<T, NoInitAllocator<T>>;

/// How decode attention is scheduled.
///
/// `Auto` uses grouped-query attention over position chunks once the history is
/// long enough to pay for the reduction, and per-head attention below that.
/// `Scalar` is the sequential oracle the fidelity harness compares against.
enum class AttentionMode { Auto, Scalar, Head, Gqa };

/// Static sparse selection: sink + strided middle + window.
///
/// LSA-shaped (§3.2 kept-set geometry: sink + selected long-range + window)
/// but content-blind: the middle keeps every `stride`-th position instead of
/// scored buckets. Opt-in; the dense path is bit-identical whenever the span
/// fits in sink + window, the KV cache is not f32, or the mode is Scalar.
struct SparseConfig {
  bool enabled = false;
  int sink = 4;     ///< First positions always kept (paper Table 2: nsink = 4).
  int window = 512; ///< Most-recent positions always kept (paper: nw = 512).
  int stride = 4;   ///< Every stride-th position kept in between (must be >= 2).
};

/// Sorted unique kept positions in [0, span). Returns the full 0..span-1
/// range (dense) when the span fits in sink + window, so the caller keeps
/// the exact dense path instead of a gathered copy.
std::vector<int> build_sparse_index(int span, const SparseConfig& config);

struct Qwen2Config {
  int block_count = 0;
  int embedding_length = 0;
  int feed_forward_length = 0;
  int head_count = 0;
  int head_count_kv = 0;
  int head_dim = 0;
  int context_length = 0;
  int vocab_size = 0;
  float rms_epsilon = 1e-6F;
  float rope_theta = 10000.0F;
  /// Rotary embedding layout. NeoX pairs the first half of each head with
  /// the second half (Qwen and friends); interleaved pairs consecutive
  /// elements (Llama and friends, ggml NORM). Selected from the model
  /// architecture at load; the wrong layout reads as fluent-looking garbage,
  /// so a new architecture must declare its side here, never silently.
  bool rope_interleaved = false;
  /// YaRN magnitude scale (`rope.scaling.attn_factor`, Phi-3's 1.19024):
  /// llama multiplies every cos/sin table entry by it, sharpening attention
  /// by the square. 1.0 when the file does not name the key, which leaves
  /// every existing model bit-identical.
  float rope_attn_factor = 1.0F;
  /// Original training context for long/short YaRN factor selection (0 =
  /// fall back to `context_length`, mirroring the reference default).
  int rope_orig_context = 0;
  /// YaRN factor tables (`rope_factors_short/long.weight`) are present at
  /// file level. Like the reference, the loader applies per-block factor
  /// tensors when a file carries them and treats absent ones as all-ones;
  /// the file-level tables on the Phi export are vestigial there, so the
  /// flag stays informational: short/long selection only matters past the
  /// original context length, and every shipped file agrees below it.
  bool has_yarn_factors = false;
  /// End-of-sequence and end-of-turn ids from the tokenizer metadata. -1 when
  /// the file does not name one.
  int eos_token_id = -1;
  int eot_token_id = -1;
  /// Every id that ends generation: the file's eos/eot, any `eos_token_ids`
  /// array, and for Qwen the end-of-text token, which is also its BOS.
  std::vector<int> end_token_ids;

  int kv_dim() const { return head_count_kv * head_dim; }
  bool is_end_token(int token) const {
    if (token < 0) {
      return false;
    }
    for (const int id : end_token_ids) {
      if (id == token) {
        return true;
      }
    }
    return false;
  }
};

/// Reads the decoder configuration from a model file. Throws when it is
/// incomplete. Shared by the loader and the memory planner, which needs the
/// geometry without touching weights.
Qwen2Config read_config(const gguf::File& file);

/// A Qwen2-family decoder (Qwen2.5 uses the same graph as Llama with QKV biases
/// and NeoX-style rotary embedding).
///
/// This exists to produce a real tokens-per-second number on real weights. It is
/// deliberately narrow: one token per forward call, greedy by default, with the
/// tokenizer and batching owned by the caller. Prompt tokens go through the
/// shared prefill path.
class Qwen2 {
 public:
  /// Element offset of one (sequence, layer) KV slot block. Shared by the
  /// cache writers and the per-slot reset so the two cannot drift apart.
  static std::size_t kv_layer_offset(int sequence, int layer, int block_count,
                                     int context, int kv_dim) {
    return ((static_cast<std::size_t>(sequence) *
                 static_cast<std::size_t>(block_count) +
             static_cast<std::size_t>(layer)) *
            static_cast<std::size_t>(context) *
            static_cast<std::size_t>(kv_dim));
  }
  /// `context_limit` caps the KV cache allocation. 0 selects the default; the
  /// result is always the smaller of that and the model's own context length.
  ///
  /// `eager_vocabulary` materialises the metadata arrays during the load. The
  /// model body never needs them, but a caller that will build a tokenizer can
  /// have it reuse them instead of parsing the file a second time.
  static std::unique_ptr<Qwen2> load(const std::string& path,
                                     std::string& error,
                                     int context_limit = 0,
                                      bool eager_vocabulary = false,
                                      bool kv_half = false,
                                      bool kv_q8 = false,
                                      int sequences = 1,
                                      bool warm_pages = false,
                                      bool warm_async = false);

  const Qwen2Config& config() const { return config_; }
  int max_context() const { return context_; }
  int vocab_size() const { return config_.vocab_size; }

  /// Tokens one speculative verification pass can check. Five are proposed by
  /// the drafter and one pads the batched kernel's six-token group.
  static constexpr int kSpeculativeBatch = 6;
  /// Upper bound for one verification pass. The draft logits scratch grows
  /// lazily, so the six-row default keeps the startup footprint and only a
  /// widened (adaptive) verifier pays for the wider rows.
  static constexpr int kVerifierMaxRows = 32;

  /// The mapped model file, so a caller can build a tokenizer from the same
  /// vocabulary without reopening it.
  const gguf::File& file() const { return file_; }

  /// Worker threads used by every matrix-vector call. 0 selects the default.
  /// Each model owns its own decode and prefill pools, so concurrent sessions
  /// never publish into a shared worker set.
  /// Configuration contract: setters and pool creation are not synchronized;
  /// configure before the first forward/prefill (the server already serializes
  /// generation and setup with its own lock). A model instance is not
  /// concurrently mutable while inference is running.
  void set_threads(int threads);

  /// Prefill worker override for the phase-specific plan. 0 (default) means
  /// every logical core: prefill is compute-bound. Pass an explicit count to
  /// reproduce the same-thread comparison (e.g. match --threads for a fair
  /// fight against another engine's -t N, or isolate the split in an A/B).
  void set_prefill_threads(int threads);

  /// Decode-worker CPU pinning. Unpinned (default) lets the OS place workers
  /// everywhere: on the measured box this decodes faster with lower run
  /// variance than pinning, singly and under sessions contention (see the
  /// log). Pass --pin-threads 1 to restore P-core pinning.
  void set_pin_threads(bool pin);

  /// Effective worker counts after defaults resolve. Decode uses the
  /// model-size-aware default unless `--threads` is set; prefill takes every
  /// logical core unless the override is set. Reported at load so neither
  /// default is a black box.
  int decode_threads() const {
    return threads_ > 0 ? threads_ : default_decode_threads_;
  }
  int effective_prefill_threads() const;

  /// Attention scheduling. See `AttentionMode`.
  void set_attention_mode(AttentionMode mode) { attention_mode_ = mode; }
  AttentionMode attention_mode() const { return attention_mode_; }

  /// Static sparse selection (sink + strided middle + window). Disabled by
  /// default; when enabled, the per-head decode/prefill paths attend only the
  /// kept positions once the span exceeds sink + window. Requires stride >= 2
  /// (throws otherwise) and applies to the f32 KV cache only: half/int8 and
  /// Scalar mode keep the exact dense path.
  void set_sparse_config(const SparseConfig& config);
  SparseConfig sparse_config() const { return sparse_; }

  /// Force the scalar oracle for rms_norm, RoPE and SiLU even where AVX2 is
  /// available. The fidelity harness sets this on the reference arm so one
  /// number prices the whole vectorisation program, not just attention.
  /// Production paths leave it off.
  void set_scalar_kernels(bool enabled) { scalar_kernels_ = enabled; }

    /// Use the AVX-VNNI Q8_0 batch kernel, quantizing each distinct activation
    /// once per layer and reusing it across the matrices that share it.
    /// Enabling it on a CPU without AVX-VNNI throws instead of executing an
    /// unsupported instruction.
    void set_vnni(bool enabled);
    bool vnni() const { return vnni_; }

    /// Use the integer Q4_K/Q6_K x Q8_K batch kernel (per-row Q8 activation
    /// quant + maddubs dots) for prefill-size batches. Decode (tokens == 1)
    /// always keeps the float path. Benchmark-only until the fidelity price
    /// lands; see measurement-log §54.
    void set_kq8(bool enabled) { kq8_ = enabled; }
    bool kq8() const { return kq8_; }
    /// True only when the requested integer prefill kernel can actually run on
    /// this CPU (AVX2 + FMA). The dispatcher uses this, so a non-AVX2 machine
    /// cannot execute an AVX2 translation unit.
    bool kq8_effective() const { return kq8_ && avx2_fma_; }
    /// Opt-in integer arithmetic for forward_batch rows. Default off: the
    /// continuous-batch contract keeps forward_batch float-only so every row
    /// is occupancy-invariant (the recorded LEAK). Enabling it runs the same
    /// integer Q8_K batch kernels as the default prefill path over decode and
    /// verification rows; it changes near-tie logits, so callers must expose
    /// it as an explicit fidelity trade (bench continuous defaults it on
    /// and labels it; --kernel float restores float-only rows).
    void set_batch_integer(bool enabled) { batch_integer_ = enabled; }
    bool batch_integer() const { return batch_integer_; }

    /// Opt-in integer decode kernels for the LM head, the FFN down
    /// projection, the FFN gate/up pair and the attention projections.
    /// All are lossy on near-tie logits; the measured fidelity tiers and
    /// usage guidance are in the README and measurement log.
    void set_kq8d(bool head, bool down, bool attn = false,
                  bool ffn = false, bool gate = false, bool up = false) {
      kq8d_head_ = head;
      kq8d_down_ = down;
      kq8d_attn_ = attn;
      kq8d_gate_ = ffn || gate;
      kq8d_up_ = ffn || up;
    }
    bool kq8d_head() const { return kq8d_head_; }
    bool kq8d_down() const { return kq8d_down_; }
    bool kq8d_attn() const { return kq8d_attn_; }
    bool kq8d_ffn() const { return kq8d_gate_ && kq8d_up_; }
    bool kq8d_gate() const { return kq8d_gate_; }
    bool kq8d_up() const { return kq8d_up_; }

  /// True when the KV cache is stored as IEEE half.
  bool kv_half() const { return kv_half_; }

  /// True when the KV cache is stored as int8 blocks (one float scale per 32
  /// values). Halves the half-cache footprint; the fidelity harness prices
  /// the quantization the same way it prices `--kv f16`.
  bool kv_q8() const { return kv_q8_; }

  /// `--kv auto` rule: declared context capacity (0 = the loader's 4096
  /// default) above kAutoKvHalfContext selects f16, else f32. i8 is never
  /// auto (size-ladder conditional). Short histories keep the exact f32
  /// path; long histories take the priced f16 tier (1.7e-6, top-1 held).
  static constexpr int kAutoKvHalfContext = 512;
  static bool auto_kv_half(int context_limit);

  /// GPU offload request (`--gpu`, default off). True only *wishes* for the
  /// GPU: dispatch additionally requires the backend ready (`gpu::use_gpu`)
  /// and the static winners (`wants_gpu_*` below). Without an SDK build the
  /// backend reports Unavailable and the request is a silent no-op.
  void set_use_gpu(bool enabled) { use_gpu_requested_ = enabled; }
  bool use_gpu_requested() const { return use_gpu_requested_; }

  /// Placement wishes. Backend readiness is NOT included; the dispatcher
  /// conjoins `gpu::use_gpu()` at the call site, so these stay unit-testable
  /// without a GPU. Batch: tokens >= 8 on Q8_0 with clean flags (no VNNI
  /// activations, no scalar-oracle arm, schedule not forced Scalar).
  /// Everything else keeps the CPU kernels (F32 and K-quants have no GPU
  /// kernel yet). There is no GPU attention shader, so no GQA wish exists.
  bool wants_gpu_batch(int tokens, gguf::TensorType type) const;
  /// Decode-output wish: the single-token 151936-wide projection. Same
  /// conjunctions as batch minus the token floor; Q8_0 only.
  bool wants_gpu_output(gguf::TensorType type) const;

  /// Independent KV slots the model can decode at once.
  int sequence_count() const { return sequence_count_; }

  /// Advances the KV cache by one token and returns `vocab_size` logits. The
  /// pointer is owned by the model and valid until the next call.
  const float* forward(int token, int position);

  /// Same, for one explicitly addressed KV slot. `sequence` must be in
  /// [0, sequence_count()); the two-argument form is sequence 0.
  const float* forward(int sequence, int token, int position);

  /// Decodes one token per sequence in a single weight pass and returns
  /// `count * vocab_size` logits, row `i` for sequence `sequences[i]`.
  const float* forward_batch(const int* tokens, const int* positions, int count,
                             const int* sequences);

  /// Longest leading-token run of [tokens, tokens+count) across valid
  /// same-geometry, same-KV-tier multi-prefix table slots. No side effects;
  /// 0 when the table is empty or holds no matching tier. Lets a batch
  /// admission skip fully-cached prompt rows after priming them (see below).
  int shared_prefix_len(const int* tokens, int count) const;

  /// Memcpy per-layer K/V rows [0..count) from the best table slot into
  /// `sequence`'s cache rows. Succeeds iff the best run covers the whole
  /// [0..count) prompt with count >= 16 in the model's own KV tier
  /// (f32|f16|i8; quantized rows and scales copy verbatim); on success
  /// the caller may skip recomputing rows [0..count-1) and compute only a
  /// trailing row for its logits. Returns false with no effect otherwise.
  bool prime_cache_from_table(int sequence, const int* tokens, int count);

  /// Processes a prompt in one pass and returns the logits for its last token.
  ///
  /// Each weight is read once per chunk instead of once per token, which is the
  /// difference between prompt processing at tens and at hundreds of tokens per
  /// second. Attention itself stays per-token.
  const float* prefill(const int* tokens, int count, int start_position,
                       int sequence = 0);

  /// Runs up to `kVerifierMaxRows` draft tokens at `start_position` in one
  /// batched pass and writes the greedy argmax after each position to
  /// `predicted`. The draft tokens' key/value rows are committed to the cache;
  /// a rejected suffix is simply overwritten by later tokens.
  int verify_draft(const int* tokens, int count, int start_position,
                   int* predicted);

  /// Same batched pass as `verify_draft`, but returns all `count` positions'
  /// logits (`count` x `vocab_size` floats, owned by the model, valid until
  /// the next call) instead of argmax predictions. Powers
  /// distribution-preserving speculative sampling, which needs the full
  /// target distribution at each draft position.
  const float* verify_draft_logits(const int* tokens, int count,
                                   int start_position);

  void reset_cache();

  /// Clears one KV slot. The all-slots form stays available; a recycled
  /// continuous-batch slot can now be purged without disturbing the others.
  void reset_cache(int sequence);

  static int argmax(const float* values, int count);

  /// Phase timers: wall nanoseconds accumulated inside matvec/batch_matvec,
  /// attention, and norms/RoPE/SiLU. Zero arithmetic change; the CLI resets
  /// before a measured region and prints the shares. All counters are
  /// mutated from const methods, so they are mutable.
  void reset_phase_timers() const;
  std::uint64_t phase_matvec_ns() const { return phase_matvec_ns_; }
  std::uint64_t phase_attn_ns() const { return phase_attn_ns_; }
  std::uint64_t phase_norm_ns() const { return phase_norm_ns_; }
  /// GPU offload time (submit + transfers) and bytes moved, accumulated
  /// since the last reset. Zero whenever the CPU path served the token.
  std::uint64_t phase_gpu_ns() const { return phase_gpu_ns_; }
  std::uint64_t phase_gpu_bytes() const { return phase_gpu_bytes_; }

 private:
  struct Matrix {
    const std::uint8_t* data = nullptr;
    int rows = 0;
    int cols = 0;
    gguf::TensorType type = gguf::TensorType::Unknown;
  };

  struct Layer {
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* q_bias = nullptr;
    const float* k_bias = nullptr;
    const float* v_bias = nullptr;
    Matrix wq;
    Matrix wk;
    Matrix wv;
    Matrix wo;
    Matrix w_gate;
    Matrix w_up;
    Matrix w_down;
  };

  /// One shared-prefix snapshot: tokens plus per-layer K/V rows (f32/f16 or
  /// quantized i8 form), tier-tagged. Per-model state, so a snapshot can never
  /// serve another model with the same geometry.
  struct PrefixEntry {
    std::vector<int> tokens;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> last_logits;
    std::vector<std::int8_t> k_q8;
    std::vector<std::int8_t> v_q8;
    std::vector<float> k_q8_scales;
    std::vector<float> v_q8_scales;
    int layers = 0;
    int kv_dim = 0;
    bool half = false;
    bool q8 = false;
    long last_use = 0;
    bool valid = false;
  };

  /// Per-sequence record of the previous prefill_run on this model, used to
  /// skip an already-resident leading prefix when a call extends it.
  struct PrefixRecord {
    int sequence = -1;
    int start = -1;
    std::vector<int> tokens;
  };

  static constexpr int kMultiPrefixSlots = 4;

  Qwen2() = default;

  template <bool Grouped>
  const float* forward_impl(int sequence, int token, int position);
  Matrix matrix(const char* name) const;
  /// Row-range view over one tensor's rows: the same bytes, the same type,
  /// `rows` rows starting at `row_begin`. Fused tensors (`attn_qkv`,
  /// fused `ffn_up`) map onto the split matrices through this; every kernel
  /// consumes the view exactly like a standalone matrix because K-quant
  /// super-blocks never cross a row. Throws on an out-of-range slice.
  Matrix matrix_slice(const char* name, int row_begin, int rows) const;
  const float* vector(const char* name, int expected) const;
  void matvec(const Matrix& weight, const float* input, float* output,
              const cpu::Q8Quantized* quantized = nullptr,
              bool allow_kq8d = false,
              // Per-call scheduling override: the full-vocabulary output
              // projection is far taller than any layer matrix and may want a
              // different pool width. Null/0 keeps the decode defaults.
              core::ThreadPool* pool_override = nullptr,
              int threads_override = 0) const;
  bool grouped_q8_matvec(const Matrix* const* matrices, const float* input,
                        float* const* outputs, int count) const;
  /// Grouped integer K-quant decode (wq/wk/wv share one fork and one
  /// activation quantize). False when any matrix is not Q4_K/Q6_K, sizes
  /// disagree, or count is outside 2..3; callers fall back to per-matrix
  /// matvec, so the outputs are identical either way.
  bool grouped_kq8_matvec(const Matrix* const* matrices, const float* input,
                          float* const* outputs, int count) const;
  /// Pool/pool-width selection shared by batch_matvec and the grouped x2
  /// path, so both pick the same workers for a given token count.
  cpu::GemvConfig prefill_batch_config(int tokens, bool prefill) const;
  /// Grouped integer K-quant prefill (wq/wk/wv share one quantize and one
  /// fork). False when any matrix is not Q4_K/Q6_K, sizes disagree, tokens
  /// <= 1, or the kq8 gate is off; callers fall back to per-matrix
  /// batch_matvec, so outputs are identical either way.
  bool grouped_kq8_batch_matvec(const Matrix* const* matrices,
                                const float* input, float* const* outputs,
                                int tokens, bool float_only) const;
  void batch_matvec(const Matrix& weight, const float* input, float* output,
                    int tokens, const cpu::Q8Quantized* quantized = nullptr,
                    bool float_only = false, bool prefill = false) const;
  /// Final vocabulary projection for one decoded token: the CPU rms_norm
  /// into h_ stays at the call site; this tries the single-sync GPU GEMV
  /// (one H2D + one D2H) when the static winners hold and the backend is
  /// ready, and runs the exact existing CPU matvec otherwise. F32 weights
  /// stay CPU until their GPU twin lands; only Q8_0 rides the device today.
  const float* output_logits(float* hidden);
  void dequant_row(const Matrix& weight, int row, float* output) const;

  /// Quantizes one activation batch for the VNNI kernels. The scratch is owned
  /// by the model, so the result is valid until the next call.
  cpu::Q8Quantized quantize_activations(const float* input, int tokens, int cols);

  /// Shared prefill body. `all_logits`, when non-null, receives one row of
  /// logits per token in the final chunk; the public prefill passes null.
  const float* prefill_run(const int* tokens, int count, int start_position,
                           float* all_logits, int sequence,
                           bool decode_attention = false);

  void rms_norm(float* out, const float* in, const float* weight) const;
  void apply_rope(float* values, int heads, int position) const;
  void silu_gated(float* gate, const float* up, int count) const;
  /// Lazy per-session pools; the decode and prefill sizes differ.
  /// Decode is bandwidth-bound and stays on a few pinned P-core threads;
  /// prefill is compute-bound and takes every logical core, unpinned.
  /// Lazy creation and set_threads() resets are unsynchronized by design
  /// (no lock on the per-token pool path); configure before inference.
  core::ThreadPool& decode_pool() const {
    if (!decode_pool_) {
      create_decode_pool();
    }
    return *decode_pool_;
  }
  core::ThreadPool& create_decode_pool() const;
  core::ThreadPool& prefill_pool() const;
  /// Narrow pool for short chunks on small models; see batch_matvec.
  core::ThreadPool& short_prefill_pool() const;
  /// 8-worker pool for <=32-token prompts on small-width models.
  core::ThreadPool& tiny_prefill_pool() const;
  /// 12-worker pool for 65-128-token chunks on small-width models.
  core::ThreadPool& mid_prefill_pool() const;
  /// 14-worker pool for 129-256-token prompts on small-width models.
  core::ThreadPool& long_prefill_pool() const;
  /// Worker count for prefill work (batch GEMM, chunk attention).
  int prefill_threads() const;
  /// All query heads for one decode token, spread over the pool.
  void attention(int sequence, int layer, int position, const float* queries,
                 float* out);
  /// Grouped-query attention over position chunks, for long decode histories.
  void attention_gqa(int sequence, int layer, int position,
                     const float* queries, float* out);
  /// Batched twin for the speculative verifier: every row keeps its standalone
  /// chunk split, and all rows share one pool dispatch so the tail of each
  /// row's twelve tasks is not paid six times.
  void attention_gqa_rows(int sequence, int layer, int start_position,
                          int rows, const float* queries, float* out);
  /// Attention for every token in a prefill chunk, spread over the pool. Every
  /// key and value in the chunk is cached before this runs.
  void attention_batch(int sequence, int layer, int start_position, int tokens);
  /// One query head against its key/value cache. `scores` holds `position + 1`
  /// values and must not overlap another task's slice.
  void attention_head(int sequence, int layer, int position, int head,
                      const float* query, float* out, float* scores) const;
  /// True when this position takes the grouped-query schedule in decode and
  /// prefill alike; `threads <= 1` keeps the per-head path.
  bool uses_gqa(int position) const;
  /// True when the static sparse path applies at this position: enabled,
  /// f32 KV, non-oracle mode, and the span exceeds sink + window. Checked
  /// before `uses_gqa`, so sparse takes the per-head loop at long context;
  /// GQA keeps the exact dense path whenever sparse does not apply.
  bool uses_sparse(int position) const;
  /// Merges one query head's per-chunk softmax states into its output: one pass
  /// over the chunks against the global maximum, one exp per chunk.
  static void merge_gqa_chunks(const float* maxima, const float* sums,
                               const float* accumulators, std::size_t base,
                               int chunks, int group, int group_head,
                               int head_dim, float* out);

  gguf::File file_;
  Qwen2Config config_;
  int context_ = 0;
  int threads_ = 0;
  int default_decode_threads_ = cpu::resolve_decode_threads();
  int prefill_threads_override_ = 0;
  bool pin_threads_ = false;
  int sequence_count_ = 1;
  AttentionMode attention_mode_ = AttentionMode::Auto;
  SparseConfig sparse_;
  // Shared-prefix cache is per model instance (never process-global): slots
  // belonging to another weight stream or KV tier must never be reused, and
  // concurrent instances must not race on a shared table. Lookup/populate run
  // only on the prefill path, outside the decode hot loop.
  mutable PrefixEntry prefix_table_[kMultiPrefixSlots];
  mutable long prefix_tick_ = 0;
  mutable long prefix_hits_ = 0;
  mutable long prefix_saved_ = 0;
  mutable long prefix_populates_ = 0;
  mutable std::vector<PrefixRecord> prefix_records_;
  // Set by the populate block; prefill() stores the final-row logits into
  // that entry once prefill_run returns them, and clears it on failure.
  int prefix_pending_slot_ = -1;
    bool scalar_kernels_ = false;
    bool vnni_ = false;
    bool kq8_ = true;
    bool batch_integer_ = false;
    bool avx2_fma_ = false;
    bool kq8d_head_ = false;
    bool kq8d_down_ = false;
    bool kq8d_attn_ = false;
    bool kq8d_gate_ = false;
    bool kq8d_up_ = false;
  bool kv_half_ = false;
  bool kv_q8_ = false;
  bool use_gpu_requested_ = false;
  mutable std::unique_ptr<core::ThreadPool> decode_pool_;
  mutable std::unique_ptr<core::ThreadPool> prefill_pool_;
  mutable std::unique_ptr<core::ThreadPool> short_prefill_pool_;
  mutable std::unique_ptr<core::ThreadPool> tiny_prefill_pool_;
  mutable std::unique_ptr<core::ThreadPool> mid_prefill_pool_;
  mutable std::unique_ptr<core::ThreadPool> long_prefill_pool_;
  // Set for the duration of prefill_run; 14 workers for 129-8190 tokens.
  int prefill_hint_ = 0;
  // Physical-core worker count for <=64-token prompts with no explicit --threads.
  int short_hint_ = 0;
  // 8-worker hint for <=32-token prompts with no explicit --threads.
  int tiny_hint_ = 0;
  // 13-worker hint for 65-128-token prompts with no explicit --threads.
  int mid_hint_ = 0;
  // Phase timers are single-session diagnostics: one model instance is used by
  // one generation at a time (the server serializes generation). Plain
  // counters avoid per-matvec atomic cost; do not read/reset them concurrently
  // with inference on the same instance.
  mutable std::uint64_t phase_matvec_ns_ = 0;
  mutable std::uint64_t phase_attn_ns_ = 0;
  mutable std::uint64_t phase_norm_ns_ = 0;
  mutable std::uint64_t phase_gpu_ns_ = 0;
  mutable std::uint64_t phase_gpu_bytes_ = 0;

  Matrix token_embd_;
  Matrix output_;
  const float* output_norm_ = nullptr;
  std::vector<Layer> layers_;
  // Shared zero QKV bias for files that omit bias tensors (e.g. Llama-3.2):
  // layers point here instead of faulting at load.
  std::vector<float> zero_bias_;

  NoInitVector<float> k_cache_;
  NoInitVector<float> v_cache_;
  NoInitVector<std::uint16_t> k_cache_half_;
  NoInitVector<std::uint16_t> v_cache_half_;
  // Int8 KV form: values parallel the float cache element for element, with
  // one float scale per 32 values in matching order.
  NoInitVector<std::int8_t> k_cache_q8_;
  NoInitVector<std::int8_t> v_cache_q8_;
  NoInitVector<float> k_cache_q8_scales_;
  NoInitVector<float> v_cache_q8_scales_;

  std::vector<float> x_;
  std::vector<float> h_;
  // VNNI activation scratch: one batch of rows plus its per-block scales.
  std::vector<std::int8_t> q8_values_;
  std::vector<float> q8_scales_;
  std::vector<float> q_;
  std::vector<float> k_;
  std::vector<float> v_;
  std::vector<float> attn_;
  std::vector<float> gate_;
  std::vector<float> up_;
  std::vector<float> logits_;
  NoInitVector<float> verify_logits_;
  NoInitVector<float> logits_batch_;
  NoInitVector<float> scores_;
  // Grouped-query attention scratch: per-chunk online-softmax state for every
  // query head in every KV group.
  std::vector<float> group_maxima_;
  std::vector<float> group_sums_;
  std::vector<float> group_acc_;
  // Cosine and sine for every position and rotary half, built once at load.
  std::vector<float> rope_cos_;
  std::vector<float> rope_sin_;
  // Interleaved-layout copies with every coefficient doubled
  // ([c0,c0,c1,c1,...]), so the AVX2 kernel loads one contiguous vector per
  // 8 values instead of gathering pairs. Built alongside the tables above.
  std::vector<float> rope_cos_dup_;
  std::vector<float> rope_sin_dup_;

  // Prefill workspace, sized for one chunk of prompt tokens.
  std::vector<float> batch_x_;
  std::vector<float> batch_h_;
  std::vector<float> batch_q_;
  std::vector<float> batch_k_;
  std::vector<float> batch_v_;
  std::vector<float> batch_attn_;
  std::vector<float> batch_gate_;
  std::vector<float> batch_up_;
};

}  // namespace tge::models
