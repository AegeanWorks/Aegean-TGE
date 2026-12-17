# Roadmap

Milestones follow the project specification. A milestone is done only when its
deliverable is compiled, tested and measured on the target machine.

## 0.1 — Native CPU foundation (in progress)

Delivered:

- [x] CMake + Ninja build, GCC 16.2, static executable
- [x] CPUID detection with XCR0 verification
- [x] Windows topology: P/E core classification, cache hierarchy, NUMA
- [x] Scalar reference tensor operations
- [x] AVX2 + FMA GEMM with runtime dispatch
- [x] Numerical correctness tests against the reference
- [x] System RAM detection
- [x] Memory budget manager with pool limits
- [x] Benchmark harness (`tge bench`)
- [x] Hardware audit report (`tge info`)
- [x] Packing and K blocking in the AVX2 GEMM, measured before and after
- [x] Multithreaded GEMM with dynamic work claiming across P and E cores
- [x] Memory bandwidth benchmark (`tge bench mem`), single and multi-threaded
- [x] llama.cpp CPU baseline on identical hardware
- [x] GEMV decode kernel with measured thread scaling (`tge bench gemv`)
- [x] Fixed unguarded AVX2 calls in the bandwidth benchmark

Remaining for 0.1:

- [x] AVX-VNNI batch tier, opt-in (`--vnni`): prefill +14-19% on the best run; accuracy trade priced at mean KL 1.6e-3, top-1 485/497

## 0.2 — Model loading and CPU inference

- [x] GGUF header, metadata and tensor-info parsing, memory mapped
- [x] Q8_0 quantized matrix-vector kernel with runtime dispatch
- [x] Qwen2 decoder: RMSNorm, NeoX RoPE, GQA attention, SwiGLU, KV cache
- [x] Greedy decode loop validated against llama.cpp token for token (pre-vectorisation; see log section 19 for near-ties)
- [x] End-to-end decode at parity with llama.cpp 11624 at short context (45.5 vs 45.1 t/s); behind at 2k (38.3 vs 46.9)
- [x] Batched prompt processing (261-266 t/s against llama.cpp 11624's 352.2 at 512)
- [x] Sampling: temperature, top-k, top-p, min-p, repetition penalty, seed
- [x] Nucleus draw over the kept mass; penalty once per distinct token
- [x] Top-p and min-p without a full-vocabulary sort
- [x] Reference pre-tokenizer splits; USER_DEFINED tokens; opt-out for user content
- [x] Stop on the end-of-generation set (eos, eot, eos_token_ids, Qwen end-of-text)
- [x] RoPE sin/cos precomputed per position
- [x] Spin-then-sleep fork-join pool (handoff 39 us -> 0.5 us)
- [x] Parallel attention across query heads and prefill chunk tokens
- [x] Vectorised attention inner loops (AVX2 dot and value sum)
- [x] Teacher-forced fidelity harness (`tge fidelity`, KL and top-1)
- [x] GQA-aware decode attention over positions and KV groups
- [x] Quantized formats: Q8_0, Q5_0, Q4_0, Q4_K, Q5_K, Q6_K
- [x] Detokenizer: token ids to text
- [x] Tokenizer encoding: text to ids via BPE merges, validated against llama.cpp
- [x] Context selectable up to 32768, default 4096
- [x] Integer-domain Q8 x Q8 inner loop — measured, no gain, reverted (ADR-0006)
- [x] Two-pass GQA decode attention for f32, f16 and int8 KV (int8: +9.5% at 2k, +17.1% at 3.8k on the 0.5B)
- [x] F16C block-scale decode in the kq8, fused K-quant and Q8_0 kernels (kq8 prefill +13-24%, fused q4_K decode +5-8%)
- [x] kq8d per-32 activation layout for Q4_K decode (wave 170): `ffn,down` default, KL 2.897e-04 / 392/399 on 1.5B; the per-32 Q6_K head missed (388/399) and stayed float
- [x] kq8d attn re-priced under the per-16 head (wave 172): the full stack passes 2352/2398 (98.08%), but +1.77% is sub-bar, so attn stays opt-in
- [x] kq8d row scratch is call-local; sessions mirrors generate (wave 174): crash-free 0/20 at 2x6 and 4x6, aggregate +8.20% (8/8, gate cleared)
- [x] kq8d per-16 Q6_K activation layout (wave 171): head+down+gate+up default, `head,ffn,down` KL 7.761e-04 / 390/398 and 999/1022 full corpus on 1.5B; same-binary decode +6.49% (9/12)
- [x] Reused Q8_K activation scratch in the kq8 batch entry (+4.0-8.8% bench, real prefill +1%)
- [ ] Closing the remaining llama.cpp prefill gap. Same-window, same thread
  count, 512-token prompt: tge is at parity on Qwen2.5-0.5B Q8_0 (386.7 vs
  371.3 t/s) and behind on Qwen2.5-1.5B Q4_K_M (184.7 vs 306.8, 0.60x) and
  Llama-3.2-3B Q4_K_M (91.6 vs 124.7, 0.73x). Decode is at or ahead on two of
  the three (40.3 vs 46.9, 20.1 vs 18.5, 86.7 vs 61.8 t/s). The K-quant
  prefill kernel itself runs at 554 GFLOPS effective, which is exactly its
  standalone bench best, and it saturates near eight threads (8 -> 16 threads
  is +4%), so the gap is inside the kernel at roughly 2.2x per thread. Tried
  and rejected, all measured (measurement-log 2026-11-26): eight-row weight
  packing with ggml's AVX2 8x8 GEMV, row-paired dots, token-outer loop order,
  four-token groups, wide-pool routing for K-quant heads, and per-32 activation
  scales feeding a VNNI dot. Kept: two tokens per weight pass for Q4_K and
  Q6_K (+18.6% and +7.6% real prefill). Profiled (wave 119, in-process RIP
  watchdog, 364k samples): the integer MAC work is under a quarter of the
  kernel; the per-token bias-term chain (bsums load + phadd + madd + cvt +
  xmm fmadd, ~27%) and the per-block scalar d/dmin decode (~15%) dominate,
  and the four-token loop spills ~16 ymm per block. Three bit-exact
  restructures (two half-passes; d/dmin hoist; pre-hadd'ed q8s table) all
  measured flat to slightly negative single-threaded (2/6 wins each) and
  were rejected. Next: a 2D kq8 kernel (2 weight rows x 4 tokens per pass)
  that cuts the per-row activation re-read loads ~44%, the same direction
  that gave the float tiled4 kernel +15-51% on wide shapes; register
  pressure (~19-21 live ymm) is the known risk. Two cheaper layout/loop
  levers were measured and rejected (wave 119): the 64B-aligned Q8K scratch
  (flat on three benches, the pad adds 9.6% scratch bytes) and token-tiling
  of the batch loop (flat at 512/4096, -6.4% at 2048), which rules out
  activation L2 residency as the limiter behind the 4096-token GFLOPS
  collapse; the strided output writes (out[token*rows+index], 35 KB stride)
  and TLB/RFO traffic are the next suspects.
- [ ] ~~Fuse QKV and gate/up into single parallel regions~~ — DROPPED, not
  deferred: a fork-join costs ~1–4 µs, so 72 fewer calls save under 0.3 ms
  per token against ~19 ms of weight streaming. Not worth the code.

## 0.3 — System RAM and memory manager

- Memory-mapped GGUF weights (`CreateFileMapping` / `MapViewOfFile`)
- Weight prepacking and shared immutable weights between sessions
- Resident-set monitoring so a mapped model does not page-fault in the hot path
- KV-cache manager with paged allocation and eviction
- Memory pressure monitoring and admission control

## 0.4 — AMD GPU inference

Blocked until an MSVC Build Tools install and a HIP SDK with `gfx1200` support
are verified. Not started, and not claimed.

## 0.5 — Hybrid RAM/VRAM engine

Layer-based placement, transfer scheduling, pinned host buffers, memory-aware
planner. Depends on 0.4.

## 0.6 — Vulkan backend

Requires the Vulkan SDK (headers and `glslc`); the loader and AMD ICD are
already present.

## 0.7 — Advanced inference

Continuous batching, concurrent sessions, speculative decoding, adaptive
planning.

- [x] Concurrent sessions benchmark; per-session thread pools
- [x] Prompt-lookup speculative decoding (greedy, temperature-only sampling,
  repeat penalty; greedy ids bit-identical, sampled distribution preserved)
- [x] Greedy output-period auto-arm (wave 175): a non-repetitive prompt whose continuation locks into a 1-4 token cycle arms the verifier after nine tokens; 3.30x on the test workload with identical ids, prose flat
- [x] Long-period auto-arm + cycle drafter (wave 176): 1-32 token cycles; the 7-token Dragon refrain gains +41.37% A/B (8/8, gate cleared) with identical ids; prose flat
- [x] Fused cycle drafter (wave 177): the fused steady state drafts along the detected cycle; Dragon +53.55% A/B, 1-2 cycle +211%, ids identical, prose flat
- [x] f16 KV cache (`--kv f16`): KV halved; mean KL 1.658e-6, top-1 497/497, ids identical; speed mixed; opt-in
- [x] int8 KV cache (`--kv i8`): KV quartered vs f32; mean KL 3.2e-4, top-1 31/31, text identical; +32% 2048 decode on Llama-3B (5.80 -> 7.63 t/s); opt-in
- [x] Continuous batching: 4 per-sequence KV slots, `forward_batch`, admission; 58.3 vs 42.2 t/s; paged/mixed prefill-decode remains
- [ ] Prefill-side GQA grouping — rejected: 2048 prefill -5%, decode -13% with the token-outer kernel; 510 prefill +33%; the verifier pins per-head instead

## 0.8 — Windows inference platform

OpenAI-compatible server, streaming, CLI, Windows service, packaging.

- [x] `tge serve`: OpenAI-compatible HTTP server (`/health`, `/v1/models`,
  `/v1/chat/completions`, `/v1/completions`, SSE streaming, ChatML template for
  Qwen2.5-family models)
- [ ] Windows service, packaging

## Constraints that shape the order

The target machine has 16 GiB RAM in a single DIMM and only ~2 GiB free during
the audit. Memory-constrained and hybrid modes are therefore the ones that
decide whether this engine is useful on its own development hardware, and RAM
management (0.3) cannot be deferred behind GPU work (0.4).

## Known state limits (2026-11-08)

- Resolved (wave 174): the bench-sessions heap corruption came from the
  kq8d row kernel reusing a thread_local scratch across pool workers. The
  scratch is call-local now; sessions mirrors generate (head+down+gate+up)
  and gains +8.20% aggregate (8/8, gate cleared). Batch/prefill entries
  keep their thread_local scratch as a separate audit item (ADR-091).

These are deliberate gaps recorded by the state-machine audit; they are not
regressions in the shipped paths:

- `--kv auto` resolves from the requested context before the model loads, not
  from the model's clamped context.
- Resolved: the multi-prefix table is now per `Qwen2` instance (tagged by
  geometry and KV tier as well), so a different weight stream can never reuse
  another model's KV rows and concurrent instances cannot race on shared state.
- `decode` silently skips out-of-range or negative ids; a strict variant is a
  separate API.
