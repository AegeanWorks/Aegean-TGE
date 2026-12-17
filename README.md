# Aegean TGE

<!-- aegean:media:start -->
<p align="center"><img src="assets/social-preview.svg" alt="Aegean-Tge social preview" width="100%"></p>
<p align="center"><a href="LICENSE"><img src="https://img.shields.io/badge/license-AL--1.1-2f9e44" alt="License"></a> <a href="https://github.com/AegeanWorks/AIKit"><img src="https://img.shields.io/badge/AIKit-integrated-6f42c1" alt="AIKit Integrated"></a></p>
<!-- aegean:media:end -->


Native Windows hybrid CPU and GPU LLM inference engine in C++20 that treats system RAM and GPU VRAM as one coordinated memory tier.

Aegean TGE (Token Generation Engine) is an independent inference runtime. It owns
its model loading, memory placement and kernels; it does not wrap llama.cpp,
Ollama or any other engine.

**Status: 0.1.0 — CPU inference, opt-in Vulkan offload.** Hardware detection,
the AVX2 kernels, the memory budget manager and the Qwen2 decode path are
implemented and tested. GGUF loading, the tokenizer, sampling and text
generation work end to end; the GPU backend is opt-in (`TGE_HAS_VULKAN=1`
with SDK `glslc`, CPU fallback otherwise).

## ⚡ 30-Second Cold-Start Quick Reference

- **Runtime Prerequisites**: Windows 11 x64. Executables are statically linked, so no runtime DLLs or redistributables are needed.
- **Build Prerequisites**: GCC 13+ or MSVC 19.30+, CMake 3.25+, Ninja. `scripts\env.ps1` adds the per-user winget WinLibs MinGW toolchain (or an existing `g++` on `PATH`) to `PATH`; skip it for MSVC builds.
- **Canonical Regression Shield Gate**:
  ```bash
  scripts\test.cmd
  ```
- **Hardware and kernel report**:
  ```bash
  .\build\release\bin\tge.exe info
  ```

```powershell
. .\scripts\env.ps1
cmake --preset release
cmake --build --preset release
.\build\release\bin\tge.exe info
.\build\release\bin\tge.exe gguf <model.gguf>
.\build\release\bin\tge.exe generate --model <model.gguf> --prompt "The capital of France is" --n 32 --text
.\build\release\bin\tge.exe generate --model <model.gguf> --prompt "Once upon a time" --n 128 --speculative --text
.\build\release\bin\tge.exe serve --model <model.gguf> --host 127.0.0.1 --port 8080 --alias local-model
.\build\release\bin\tge.exe fidelity --model <model.gguf> --corpus docs\architecture.md
.\build\release\bin\tge.exe bench sessions --model <model.gguf> --sessions 4 --tokens 32 --threads 1
.\build\release\bin\tge.exe bench gemv --rows 4096 --cols 4096 --repeat 5
.\build\release\bin\tge.exe bench gemm --m 1024 --n 1024 --k 1024 --repeat 3
.\build\release\bin\tge.exe bench mem --size-mb 256 --repeat 5
```

**Before touching anything, take a snapshot** (project guideline G-001):

```powershell
.\scripts\measure.ps1 > before.txt
# ... make the change ...
.\scripts\measure.ps1 > after.txt
Compare-Object (Get-Content before.txt) (Get-Content after.txt)
```

`measure.ps1` prints the selected kernels and one line per benchmark, so the
diff shows exactly what moved. It is a single snapshot; this machine varies by
up to 20 percent run to run, so take two or three before believing a small
delta. Every change and its before/after numbers are recorded in
[docs/measurement-log.md](docs/measurement-log.md) (guideline G-002).

`tge info` prints the detected CPU, its instruction sets, the P/E core split, the
cache hierarchy, system memory, and the resulting memory budget.

`tge generate` runs real decoding on a GGUF model and reports prefill and decode
token rates. `--tokens` feeds token ids directly (no tokenizer needed for pure
speed runs); `--prompt` and `--prompt-file` tokenize text with the model's tokenizer.
`tge gguf` dumps the metadata and tensors.

`tge serve` runs an OpenAI-compatible HTTP server for one GGUF model:
`GET /health` returns `{"status":"ok"}`, `GET /v1/models` lists the served
alias, `POST /v1/chat/completions` accepts OpenAI chat messages (ChatML
template for Qwen2.5-family models, content tokenized without special-token
matching so user text cannot forge turns) and `POST /v1/completions` accepts a
raw prompt. Both generation endpoints support `max_tokens`
(`max_completion_tokens`), `temperature`, `top_p`, `top_k`, `min_p`,
`repeat_penalty`, `penalty_window`, `seed` (non-negative integer), `stop` (up to
4 strings) and `stream` (Server-Sent Events with `data: [DONE]`, plus
`stream_options.include_usage` for a final usage chunk). `--host`, `--port`,
`--alias`, `--context`, `--threads`, `--prefill-threads`, `--kv`, `--kernel`,
`--kq8d` and `--cors on|off` (CORS headers for browser clients; off by default)
mirror the `generate` options. Connections are handled on worker threads (up to
64 concurrent; beyond that the server answers 503) so `/health` and `/v1/models`
stay responsive while a request generates; model generation itself is
serialized on the single KV cache. Empty prompts and prompts that fill the
context window are rejected with HTTP 400 before any streaming headers are sent.
A request larger than the remaining context is clamped to the window and
finishes with `finish_reason: "length"`.

`tge bench gemv` measures the decode shape in isolation: one activation vector
through a weight matrix, streamed once. `tge bench gemm` measures prompt
processing. `tge bench mem` measures the raw bandwidth ceiling.

## 📦 What's Inside

```text
aegean-tge/
├── .gitattributes            <- LF line endings on every platform
├── .github/                  <- Dependabot configuration
├── .gitignore                <- build output and models excluded
├── CMakeLists.txt            <- CMake 3.25+, C++20, per-TU ISA flags
├── CMakePresets.json         <- release and debug presets (Ninja)
├── cmake/                    <- bin2h.cmake (SPIR-V embed helper)
├── LICENSE                   <- Aegean License 1.1 (AL-1.1): free personal use
├── COMMERCIAL.md             <- Commercial licensing terms
├── LICENSES/                 <- REUSE license texts
├── REUSE.toml                <- Machine-readable SPDX metadata
├── README.md
├── .aikit/                   <- this project's memory: record, ledger, decisions
├── assets/                   <- generated logo and social preview
├── apps/
│   └── cli/                  <- `tge` executable: info, bench, gguf, plan, generate, serve, fidelity
├── include/
│   └── tge/
│       ├── core/             <- detection, dispatch, thread pool
│       ├── cpu/              <- kernel signatures and dispatch types
│       ├── gpu/              <- Vulkan backend selector (SDK-optional)
│       ├── memory/           <- RAM query, allocator, budget
│       ├── models/           <- GGUF reader and Qwen2 decoder
│       └── tensor/           <- reference operation declarations
├── src/
│   ├── core/                 <- cpu detection, dispatch, thread pool
│   ├── cpu/
│   │   ├── avx2/             <- ISA-specific, compiled with -mavx2 -mfma
│   │   └── scalar/           <- portable fallbacks for every ISA tier
│   ├── gpu/                  <- Vulkan compute backend plus CPU-only noop fallback
│   ├── memory/               <- system RAM, aligned allocation, budget
│   ├── models/               <- GGUF reader and the Qwen2 decoder
│   └── tensor/               <- reference operations
├── tests/                    <- dependency-free harness, run by CTest
├── docs/                     <- architecture, roadmap, hardware, benchmarks, measurement log, ADRs
└── scripts/                  <- env.ps1 (toolchain), test.cmd (gate), measure.ps1 (snapshot),
                                measure_startup.py (load/tokenizer latency)
```

## Verified on this machine

| Measurement | Value |
|---|---|
| CPU | Intel Core i5-14400F, 10C/16T (6P + 4E), AVX2 + FMA + AVX-VNNI |
| Best ISA detected | `avx-vnni` |
| RAM | 32 GiB installed (16 GiB when the baseline was first captured), single DIMM, 25-29 GB/s threaded read |
| GPU | AMD Radeon RX 9060 XT, 15.67 GiB VRAM (Vulkan only; no HIP SDK) |
| **Decode, Qwen2.5-0.5B Q8_0** | **45 t/s short context; 38-39 t/s at 2048 (llama.cpp build 11624: 45.1 / 46.9 t/s, 6 threads)** |
| **Prompt, 510 tokens** | **166-254 t/s (machine-dependent; llama.cpp: 352.2 t/s, 6 threads)** |
| **Prompt, 2048 tokens** | **170-200 t/s (this run; llama.cpp: 287.9 t/s, 6 threads)** |
| 2x8 Q8_0 prefill tile | 0.5B: 512 +5.9%, 2048 +4.0%; 1.5B: 512 +11.7%, 2048 +9.0%; generated tokens identical |
| Paired K-quant prefill | Q4_K_M 0.5B: +16.8%/+15.4%; SmolLM2: +13.8%/+11.0%; Q5_K_M: +41.7%/+18.5% at 512/2048; tokens identical |
| Q4_K_M recipe, same window | prefill 88% and decode 80% of Q8_0; first 15 ids identical across models |
| Concurrent sessions, 0.5B Q8_0 | 2 × 6: 47.4 t/s aggregate; 4 × 6: 53.2 this run, tail forward removed; >1 thread/session safe |
| Concurrent sessions, 1.5B Q4_K_M (wave 169) | 2x6: 41.36 -> 47.29 t/s aggregate (+16.22%, 8/8 gate cleared); 4x6: 44.42 -> 53.24 (+18.82%, 6/6); transcripts independent |
| Concurrent sessions, 1.5B Q4_K_M (wave 174) | 4x6: 48.67 -> 52.48 t/s aggregate (+8.20%, 8/8, noise gate cleared), states independent; sessions mirrors generate head+down+gate+up after the call-local row scratch fix (ADR-091) |
| Speculative decode, story prompt | 49.9-56.4 t/s vs 28.1-30.1 normal (1.66-2.00x); ids identical |
| Periodic-output speculative auto-arm (wave 175) | 1.5B Q4_K_M, non-repetitive "Repeat the word yes forever:" prompt: 43.79 -> 144.31 t/s (3.30x); A/B +327% (8/8, ids identical); prose control flat |
| Long-period auto-arm + cycle drafter (wave 176) | 1.5B Q4_K_M, 7-token "Dragon" refrain: 34.41 -> 56.02 t/s (1.63x); A/B +41.37% (8/8, gate cleared, ids identical); 1-2 cycle +147.7%, prose flat |
| Fused cycle drafter (wave 177) | Dragon A/B 35.8 -> 55.16 t/s, +53.55% (8/8, ids identical); 1-2 cycle +211% (gate cleared); prose flat |
| Register-resident 64-wide QK key | architecture.md 3093 tokens: attention -12.61% (6/6), -14.81% (6/6), -15.81% (6/6); ids identical |
| General-period continuous speculation (1-4) | Seed-25 period-3: 23.66 -> 40.42 t/s aggregate (+70.86%, 4/4); transcript identical |
| General-period sessions speculation (1-4) | Seed-25 period-3: 15.66 -> 34.40 t/s aggregate (+119.67%, 4/4); period-3/4 transcripts identical |
| Fused period-2 sessions speculation | Seed-11 alternating: 42.70 -> 63.24 t/s aggregate (+48.10%, 4/4); transcript identical |
| Continuous period-2 speculation | Seed-11 alternating: 22.63 -> 46.06 t/s aggregate (+103.56%, 4/4), transcript identical; fixes bonus double-count |
| Period-2 sessions speculation | Seed-11 alternating workload: 24.59 -> 43.21 t/s aggregate (+75.74%, 4/4); transcript identical |
| Fused sessions speculation | 2 sessions: +32.03% (6/6), +35.73% (6/6), +37.85% (6/6) aggregate over the wave-92 speculator; transcripts identical |
| Period-1 speculation, bench sessions | 2 sessions +90.84%/+91.13% (6/6 each), 4 sessions +84.87% (4/4) aggregate; transcripts identical |
| Zero-weight branch removal in value pass | architecture.md 3093 tokens: attention -0.32% (5/6), -1.13% (6/6), -1.18% (6/6); ids identical |
| Vectorized block-softmax max/normalize | architecture.md 3093 tokens: attention -7.03% (5/6), -6.86% (6/6), -4.61% (6/6); ids identical |
| Grouped i8 prefill attention | --kv i8, architecture.md 3093 tokens: attention -17.93% (5/6), -13.52% (6/6), -13.63% (6/6); ids identical on two models |
| Token x KV-head split for per-token attention | --kv i8, architecture.md 3093 tokens: attention -4.46% (5/6), -4.57% (6/6), -4.38% (6/6); ids identical |
| Wider QK key-range fan-out | architecture.md 3093 tokens: attention -3.97% (5/6), -2.82% (4/6), -6.72% (7/8), -5.74% (5/6); ids identical |
| Three-range QK fan-out | architecture.md 3093 tokens: attention -7.79% (5/6); ids identical |
| Block-attention QK key-range split | architecture.md 3093 tokens: attention -4.45% (5/6), -8.10% (5/6), -3.78% (4/6); ids identical |
| Parallel block-attention value tiles | architecture.md 3093 tokens: attention phase -7.37% (6/6), -7.70% (6/6), -5.24% (5/6); ids identical |
| GQA-native speculative verifier | architecture.md 3093 tokens + 64: 103.18 -> 157.77 t/s (+52.91%, 6/6) and 103.37 -> 155.87 (+50.78%, 6/6) over the head-pinned binary; batched verifier rows +13.40%/+7.90%/+10.31%/+16.25% over per-row (19/24, ids identical); Qwen-1.5B same prompt +9.33% (2/2) |
| Automatic speculation, repetitive greedy prompt | architecture.md 3093 tokens + 64: 11.77 -> 18.37 t/s (+56.1%, 6/6) and 11.24 -> 18.20 (+61.8%, 6/6); Qwen-1.5B Q4_K 400-token prompt +80.7% (2/2); ids identical; unique prompt stays plain |
| Adaptive greedy verifier | isolated one-token exact drafts use 2 rows; 0.5B 22/24 (+9.7%), 1.5B 12/12 (+5.1%), SmolLM2 Q4_K_M 9/12 (+6.4%); ids identical; periodic control 11/12 (+8.1%) |
| Grouped Q8_0 decode projections | Q/K/V and gate/up share one pool dispatch on wide models; Coder-1.5B 11/12 (+2.7%), train-run16a 20/24 (+3.4%); ids identical; small/Q4_K_M paths unchanged |
| VNNI prefill, `--vnni` | 510: 194.5 vs 163.1 t/s (+19%); 2048: +14% on the best run; KL 1.6e-3, top-1 485/497; opt-in |
| f16 KV, `--kv f16` | 2048: 165.9 vs 145.7 t/s prefill, 35.4 vs 21.7 decode on the best run; KL 1.658e-6, top-1 497/497, ids identical; opt-in |
| f16 block-prefill row hoist | 2048: attention 1.054x / prefill 1.068x (6 pairs); 4096: 1.123x / 1.109x (4 pairs); ids identical, fidelity unchanged |
| Block-prefill value-accumulation tile | 2049: attention 1.69x f16 / 1.58x f32 (median, 3 pairs each); 4081: 2.09x / 2.01x (2 each); prefill median 1.14x / 1.31x; ids identical 10/10 |
| Adaptive verifier width (sessions) | Seed-11 p2: +12.75% (1 session) / +18.53% (2) / +21.19% (4) / +24.77% (2x64), 3/3 each; seed-25 p3 +6.81%; transcripts identical to plain generate |
| Prefill admissions + exact-hit logits (long prompts) | 16 slots x 64 tokens, 64-token prompt: 72.63 -> 93.10 t/s (+28.18%, 4/4), slots independent, ids match generate for the same prompt; short prompts unchanged |
| Three-row four-accumulator tile (narrow shapes) | Continuous seed-25: +2.86% (4 slots), +2.38% (8), +4.23% (16), transcripts identical; bit-identical accumulation per row |
| Four-row tile for the FFN down projection | Continuous seed-25: +6.74% (2 slots), +4.27% (4), +5.02% (8), +5.61% (16), transcripts identical; down matrix 64 tokens 8.13 -> 5.39 ms |
| Full batch-row budget (continuous) | Seed-25 p3: +2.62% (1 slot, 6/6), +0.88% (8, 4/4), +1.60% (16, 5/5); uses forward_batch's 128 rows and a 62-row continuous width; transcripts identical |
| Adaptive verifier width (continuous) | Seed-25 p3: +9.79% (2 slots) / +3.70% (4 slots); seed-11 p2 +3.40%; widens to the 64-row budget after two full accepts, resets on a partial; transcripts identical |
| Integer batch rows, `bench continuous` default (wave 120) | 1.5B Q4_K_M, 16 slots x 48 tok, 12 threads: float 30.85 -> kq8 63.52 t/s aggregate median (**+108.85%**, 8/8 pairs, noise gate cleared); sweep: 2 slots +181%, 4 +188%, 8 +166%, 48-token prompt +189%; Q8_0 neutral (200.8 vs 205.2 t/s warm); firsts identical to float on every wave-120 seed workload, slots independent; near-tie fidelity trade remains (wave 104 priced a first-token flip on seed-25), `--kernel float` restores exact float rows |
| Continuous batching, `bench continuous` | 8 × 32: 69.0 t/s at an 8-token prompt vs 62.3 at 1 and 42.2 sessions; ids identical; 4 slots, mixed prompt+decode |
| `scripts/ab-continuous.ps1` (paired A/B harness) | File-redirected interleaved runs with a noise gate (verdict requires |delta| > spread); same-binary self-check: -0.48% vs spread 2.88 -> gated |
| Auto slot cap 32 (continuous bench) | 48 x 6 auto: 48.4 -> 52.6 t/s mean (+7.6%, 3/3); 64 x 4: +28.6% mean (3/3); transcripts identical |
| `--sequences auto` (continuous bench) | 8 × 32: 8 slots at 9.0-9.1 GiB usable; 1.10x median over fixed 4 (3/3 pairs); transcripts identical |
| i8 KV prefix snapshot (continuous bench) | 8 × 32, 48-token shared prompt: wall 2.36 -> 1.29 s, 106.1 -> 192.3 t/s aggregate (1.81x); 1 populate + 7 primes; transcripts identical |
| Heap BPE encode (long pre-tokens) | `a`×8192 single pre-token: prompt ids and generated ids identical; end-to-end wall median 3.89 -> 3.37 s (4096-char run: 141 -> 0.7 ms in the tokenizer phase); prose unchanged |
| No-init KV + scratch buffers | Llama-3B ctx 4096 load median 201.4 -> 36.6 ms (5.5x, 5/5 pairs); ids identical on f32/f16/i8/spec/spec+i8 and the continuous bench; `reset()` still zeroes |
| Tokenizer state cache (`--tokenizer-cache`) | Llama-3B warm: load+tokenizer 64.8 -> 29.9 ms median (2.2x, 5/5 pairs), 83.9 -> 29.9 against the pre-flat build; Qwen-0.5B 52.6 -> 21 ms; warm tokenizer 29.7 -> 21.1 ms; ids identical on prose/CJK/control/Qwen; first run writes a 24.6 MB sidecar (+~115 ms, one-time) |
| Fused Q4_K/Q6_K decode row dot | Llama-3B Q4_K_M 63 tok: Q4_K 6.55 -> 9.20 t/s (1.40x), Q6_K increment 9.36 -> 10.69 t/s (1.14x); ids identical, fidelity 1.157e-11 / 199/199 |
| K-quant decode dots (Q4_K, Q5_0/1, Q5_K, Q6_K) | wider unpack, fused Q5 paths, vector scale factors, 16 bounded bands per worker; vs the pre-change binary, quiet machine, ids identical and bitwise-tested: 0.5B Q4_K_M +23.7%, Q5_K_M +20.4%, SmolLM2-135M +17.2%, Coder-1.5B Q4_K_M +27.5%, 1.5B +25.2%, Llama-3B +28.9%, Phi-3.5-mini +38.1% |
| Q8_0 decode bands | 8 bounded bands per worker; 0.5B +1.7%, Coder-1.5B +1.6%, ids identical (0.5B Q8_0 now about 92% of the measured memory ceiling) |
| Two-pass GQA decode attention (f32 KV) | vector exp with ~1e-7 error replaces per-token scalar exp, single-pass chunk merge on the pool; 0.5B Q8_0 at 2k context +8.9% (attention phase -40%); ids identical on 6 long runs, fidelity KL 7.5e-12, top-1 1023/1023 |
| Two-pass GQA decode attention (int8 KV) | precise vector exp replaces per-token scalar exp, per-32-scaled value sum; 0.5B Q8_0 +9.5% at 2k and +17.1% at 3.8k context (attention phase -38%); ids identical, fidelity KL within noise (940/1023 vs 941/1023, one near-tie) |
| Paired-token K-quant prefill | one decoded Q4_K or Q6_K weight block feeds two activation rows, each token's op order unchanged; 1.5B Q4_K_M prefill +18.6% from the Q4_K pair and +4.3% more from Q6_K, Llama-3B +18.3% and +7.6%, bench up to +42%; bit-identical by exact memcmp tests |
| Q6_K quad dot in integer batch kernel (wave 126) | one Q6_K block decode shared across four activation rows (was pairs; head + ffn_down are Q6_K in Q4_K_M files, ~42% of matvec compute); micro down +8.8%/+13.4%, head +21.3%/+15.7% at 16/64 tokens, Q4 control flat; e2e 16 slots pooled 40 pairs **+4.48%** median (31/40 wins), firsts identical in all 80 runs, suite 204/204 |
| F16C scale decode in the hot quant kernels | `vcvtph2ps` replaces the branchy software half converter for fp16 block scales; kq8 prefill 306.6 -> 346.6-381.6 GFLOPS at 64 tokens and 340 -> 411 GFLOPS at 256, fused q4_K decode +5-8%, real prefill +15% on 1.5B Q4_K_M; bit-identical, ids identical, tests 193/193 |
| Sampled sixth verifier row | 0.5B locked 128 tok: 22 -> 19 steps, 4.86 -> 5.79 accepted/step, 116 vs 93 t/s best; story neutral; sampled ids identical |
| Vectorized softmax max/sum | sampler phase 1.4-1.6x faster (top-p and no-cut); sampled ids identical on every config; greedy unchanged |
| GEMV f32 4096² | 18.4 GB/s on 1 thread, 35.4 GB/s on 16 |
| f32 GEMM 1024³ | 66.8 GFLOPS single-thread, 206.6 GFLOPS on 16 threads |
| Decode defaults (q8 full tail + 4 GQA chunks) | 4k prompt, 63 tokens: 2.62 -> 2.95 t/s (1.13x); attention phase 4-13% faster; ids identical |
| Model-size decode pool | >=1 GiB uses base+2 workers, small models keep base; Qwen-1.5B +4.82% median paired (10/12), Llama-3B +5.39% (6/6), Coder-1.5B Q8 +3.72% (5/6), Phi-3.5 +2.58% (4/4); small/explicit-12 controls flat; ids identical |
| Fused decode bands at 14 threads | 20 bands/worker on large models; direct 8960x1536 +3.3%, 8192x3072 +1.2%; model paired +0.40% to +1.43%, Q8 control -0.10%; ids identical |
| Q8_0 partial-token groups | named 4/6-token accumulators, outlined 2-token helper; fox speculation Qwen +9.64% paired, Coder +8.22% (6/6), 6-tail prefill +1.78%/+0.30%, 2-tail flat; ids identical; Q4_K control -0.53% |
| 2x8 Q8_0 prefill activation reuse | one activation load feeds both weight rows; prefill 512 Qwen +9.15%, Coder +10.67%, prefill 2048 +7.59%/+15.81%; ids identical; Q8 decode control -0.70% |
| Q8_K first-maximum scan | eight AVX2 lanes with first-index tracking and non-finite fallback; direct kq8 +5.2% to +18.9%, 512-token prefill Qwen-1.5B +10.71%, Llama-3B +6.17%, Phi-3.5 +3.26%; Q8_K blocks and ids identical; Q4_K decode control -0.80% paired |
| Q5_K high-bit extraction | exact shift/mask replaces compare chain; direct fused Q5_K +12.86% (8/8) and +20.45% (7/8), Phi decode +1.54% paired, Q5_K_M +0.17%; 4096-case oracle and ids identical; Q4_K/Q8 controls non-regressing |
| 96-wide attention tiling | 64+32 named-register accumulation for head_dim 96 (head_dim 64 untouched, 128 branch rejected); Phi-3.5 2k-context 32-token decode +6.25% rate / +7.08% paired (8/8), ids identical; head-dim-64 control flat |
| Four-token Q4_K x Q8_K dot | one weight decode shared by four activations; direct +6.75%/+9.42% Q4_K, Qwen-1.5B prefill +5.75% paired, Llama-3B +4.02%/+5.60%, ids identical; Q8 control -0.32% |
| Block prefill attention (f32/f16 KV) | 8k prompt: prefill 682.7 -> 475.0 s and 600.9 -> 501.7 s (1.44x / 1.20x), attention 1.63-1.88x; ids identical |
| kq8d opt-in, `--kq8d head` | f32 KV: mean KL 1.874e-4, top-1 393/399 at 399 positions; 2,399 positions top-1 98.83%; head matvec 3.3-3.6x |
| kq8d opt-in, `--kq8d head,down` | f32 KV: mean KL 9.711e-4, top-1 390/399 at 399 positions; 2,399 positions top-1 97.67%; default off |
| kq8d per-16 Q6_K activation layout (wave 171) | 1.5B Q4_K_M `head,ffn,down` KL 7.761e-04 / top-1 390/398 (97.99%) and 7.318e-04 / 999/1022 full corpus, head default on; same-binary decode +6.49% (9/12), transcripts identical; 0.5B KL 1.391e-04 / 393/398; per-32 Q6_K dot removed |
| kq8d per-32 activation layout (wave 170) | 1.5B Q4_K_M `ffn,down` KL 2.897e-04 / top-1 392/399 (98.25%) and 2.474e-04 / 1006/1023 full corpus, default on; same-binary decode +4.20% (6/8); Q6_K head shape -7.2%, narrow Q4_K gate/up +14.6%; head tier still 388/399, stays opt-in |
| kq8d attn re-priced (wave 172) | 1.5B Q4_K_M `head,ffn,down,attn`: 392/398, 1,175/1,198, 2,352/2,398 (98.08%), KL 8.4e-4; +1.77% decode (9/12), fidelity-safe but stays opt-in below the 3% bar |
| kq8d opt-in, `--kq8d attn` | f32 KV: mean KL 1.000e-3, top-1 195/199 at 199 positions; 1,199-position top-1 97.83%; decode median 1.017x at 1.2k, not stackable with head+down |
| kq8d `down,gate` (generate default, waves 144/166) | plain decode +11.85% (down) then +5.94% (gate) median, 12/12 each on 1.5B Q4_K_M; full-corpus KL 8.284e-04, top-1 1004/1023 |
| kq8d opt-in, `--kq8d down,ffn` | plain decode +15.39% median (12/12, gate cleared); KL 2.894e-03 / top-1 248/255 (subset); default off |
| Quantized formats | Q8_0, Q5_0, Q5_1, Q4_0, Q4_K, Q5_K, Q6_K |
| Context | 4096 by default, `--context` up to 32768 |
| Tests | 238 cases, all passing |

Greedy output matched llama.cpp token for token on the original arithmetic, on
Q8_0 and on Q4_K_M (which mixes four quantized formats in one file). On the
current vectorised/GQA schedules a 128-token raw-prompt run matches for ~95
tokens, then a near-tie flips; `tge fidelity` prices the arithmetic at mean KL
~1e-11 against the full-scalar oracle (scalar attention, norms, RoPE and
SiLU). The older "2x decode" result was against
llama.cpp build a91eab6 (15.2 t/s at 6 threads); the installed build 11624 runs
at 45.1 t/s, so short-context decode is now at parity, and prefill is behind.
Prompts can be given as text (`--prompt`), a text file (`--prompt-file`, for prompts
longer than the command-line limit) or token ids (`--tokens`), and output prints as
text with `--text`; the tokenizer was validated against `llama-tokenize` on
punctuation, decimals, contractions and whitespace, including the reference
splitter's optional leading space or punctuation character. Sampling supports
temperature, top-k, top-p, min-p and repetition penalty; top-p and min-p no
longer sort the whole vocabulary, and the benchmarks use greedy so they are
reproducible. CONTROL and USER_DEFINED tokens such as `<|im_start|>` and
`<tool_call>` are matched from prompt text; CONTROL pieces are omitted from
text output, USER_DEFINED pieces are printed, and `encode(..., false)` opts out
for user content. Generation
stops on the model's end-of-generation set (eos, eot, `eos_token_ids`, and
Qwen's end-of-text id) instead of continuing past it. Decode hands work to a
spin-then-sleep pool; at long context decode attention runs in grouped-query
chunks over positions as well as heads, and the prefill stays per-head.
Every run also prints a `resolved :` line with the effective KV tier (and
whether it came from `auto`), attention schedule, decode/prefill thread counts,
kernel path, GPU state and speculation mode. `tge info --json` exposes CPU,
memory, budget, kernels, threads, GPU and the auto rules as one object.
Prefill is compute-bound so it takes every logical core on an unpinned pool.
Prompt chunks are 128 tokens up to 4096 prompt tokens and 64 above: larger
chunks amortize the weight stream (1.18-1.49x at 2048/4096) while long-context
attention makes 128 slower at 8192 (64 won both pairs by 7-11%).
Decode workers are likewise unpinned by default (thread placement left to
the OS beat pinned P-cores on mean and variance here); `--pin-threads 1`
restores P-core pinning. The default decode pool is model-size aware: small
models use the topology base (12 on this 6P+4E box), while models with at least
1 GiB of stored tensor bytes use two additional workers (14), capped at the
logical count. `--threads N` overrides either default. `--prefill-threads N`
overrides the prefill count (match `--threads N` for a same-thread comparison
against another engine).
`--attention head|gqa|scalar` selects the schedule and `tge fidelity` prices a
change against the scalar oracle. Prompt-lookup speculative decoding runs the
verifier through the same per-row attention path as a sequential decode, so it
keeps the selected schedule (Auto's grouped path at long context); greedy
prompts with a repeated 4-gram enable it automatically, and a greedy
continuation that locks into a 1-32 token cycle is armed after nine tokens
even when the prompt has no repeat (a one-line stderr note and the resolved
line show it), `--no-speculative` disables both automatic paths, and
`--speculative` forces it. It engages for greedy decoding (with or without
repeat penalty — penalized positions verify against the penalized argmax
with the same history a sequential decode would see, so ids stay
byte-identical) and for any temperature sampling, including top-k/top-p/
min-p cuts: every verifier row is truncated with the same cut `sample_token`
uses, so the accept rule preserves the truncated distribution exactly (ids
differ from a sequential draw because the rule consumes randomness
differently, but the distribution is identical; repeat penalty is allowed and
applied per position). Measured: 1.66-2.00x greedy on a story prompt with
identical ids; sampled: 4.4x top-p 0.9, 3.2x top-k 40, 2.0x min-p 0.05 on
0.5B, 3.3x top-p on 3B (best-of-pairs, quiet box; 1.5-1.6x when loaded).
Sampling-heavy settings are bounded by the softmax/cut cost (see the log).
Greedy verification adapts only for an isolated one-token exact draft: it
verifies two rows instead of six, while stronger/fallback drafts and periodic
chains keep the full batch. The `spec` summary reports verifier rows so this
work reduction is visible; generated ids stay identical.
Prefill attention for f32/f16 KV runs as a query-block
kernel: one K/V row feeds the whole 64-token chunk instead of one query,
which is neutral below ~2k and 1.6-2.3x on the attention phase at 8k
(ids identical in every test; i8 KV stays on the per-token path because
its 8k working set is cache-resident). Decode defaults also use the full
128-dimension vector tail for the i8 value scan and four GQA history
chunks per KV head above 1k positions. `--kq8d S` is the lossy decode
tier: `head` routes the 308 MiB LM-head projection through the integer
kq8d row kernel, `down` does the same for the FFN down projection,
`attn` routes the four attention projections, `ffn` routes gate+up and
`gate`/`up` either one; in generate `down`+`gate`+`up` default on
(waves 144/166/170; the per-32 activation layout prices `down,ffn` at KL
2.897e-04 / 392/399 and 1006/1023 full corpus on 1.5B), and `head`
defaults on with the per-16 Q6_K layout (wave 171: `head,ffn,down` at KL
7.761e-04 / 390/398 and 999/1022 on 1.5B). `attn` stays opt-in. The
wave-143 per-256 prices at 399 positions are 1.874e-4 mean KL / 393-399
top-1 for `head`, 9.711e-4 / 390-399 for `head,down`, and 1.000e-3 /
195-199 (97.99%) for `attn`; at 2,399 positions the top-1 is 98.83%,
97.67% and 97.83% respectively. The gain is decode-only (head matvec
3.3-3.6x, end-to-end decode about 1.3x at 4k for `head,down`; `attn` is
a standalone near-noise decode scope at ~+1.7% median on a 1.2k prompt,
not additive with head+down — the three-scope stack fails the top-1
bar); `attn` adds +1.77% median on 1.5B and now passes fidelity stacked
on the default (392/398, 1175/1198, 2352/2398 = 98.08%), but stays
opt-in below the +3% default bar. It changes near-tie logits, so a
non-default scope stays opt-in and every scope is priced by
`tge fidelity --kq8d`.
`--vnni` selects the AVX-VNNI batch kernels with one activation
quantization per distinct vector; it lifts prefill 14-19 percent on the best
run at the cost of a measured 1.6e-3 KL and 12/497 top-1 flips, so the default
stays f32 (`--vnni` needs AVX-VNNI). `--kv f16` stores the KV cache as IEEE
half (`--kv f16` needs F16C): it halves KV memory and
prices at 1.658e-6 mean KL with 497/497 top-1 and identical free-running ids,
while its speed is not a uniform win at short context; generate
selects it automatically above ~1024 prompt tokens (wave 168,
`--kv auto` default; `--kv f32` restores). `bench continuous`
keeps four KV slots active in one model and decodes the active requests in one
weight pass; 8×32 measures 58.3 t/s aggregate against 42.2 for four concurrent
models, with identical ids. `--sequences auto` sizes the slots from live memory
headroom at full context instead (8 slots when the budget allows, a warning when
it does not) and never shrinks context to preserve a slot count. `bench sessions` mirrors the shipped generate
scopes (head+down+gate+up) since wave 174; the kq8d row scratch is
call-local, which removed the heap corruption seen with the old reused
thread_local buffer (ADR-091). Numbers:
[docs/measurement-log.md](docs/measurement-log.md);
method and caveats: [docs/benchmarks.md](docs/benchmarks.md).

## 🛠️ AIKit Commands (run from the AIKit folder)

| Role | Command |
|---|---|
| Status, task and gates | `aikit status aegean-tge` |
| Phase 4: every gate | `aikit check aegean-tge` |
| Repair memory and map, then check | `aikit fix aegean-tge` |
| Resume an interrupted task | `aikit resume aegean-tge` |

<!-- aegean:brand-assets:start -->
## 🎨 Brand Assets

> **AI-Generated Brand Artwork.** The banner and logo are **AI-generated brand assets**. They are illustrative and may not literally depict every feature or the full project scope.
<!-- aegean:brand-assets:end -->

## 📜 License

Free for personal use under the Aegean License 1.1 (AL-1.1); see [LICENSE](LICENSE). Any commercial use needs the Aegean Commercial License 1.0 (ACL-1.0); see [COMMERCIAL.md](COMMERCIAL.md).
