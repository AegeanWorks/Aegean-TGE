# Decisions

Why this project is built the way it is, oldest first. One entry per decision that changes a
contract, a dependency, a data format or the architecture; IDs are consecutive and never reused.

<!-- Entry format:
### ADR-NNN: <decision in one line>
- **Date**: YYYY-MM-DD
- **Status**: Accepted
- **Context**: <what forced the decision>
- **Decision**: <what was decided>
- **Consequences**: <what follows, including what it costs>
-->

### ADR-001: Greedy prompt-lookup speculative decoding
- **Date**: 2026-11-01
- **Status**: Accepted
- **Context**: Decode is memory-bound, and prompt-lookup speculation was the remaining speed lever the audits identified. It needs a verifier that returns the model's greedy token after each drafted position, which the existing batched prefill path can compute in one weight pass.
- **Decision**: Add `Qwen2::verify_draft`, which runs up to six tokens (five draft tokens plus one padding token at the batched kernel's group size) through the shared `prefill_run` path, computes logits for all six rows with the batched output projection, and returns the greedy argmax per position. Drafts are the five tokens following the latest earlier match of the last one to three tokens in prompt+output; speculation runs only for pure greedy (temperature 0, repetition penalty 1). Rejected draft suffixes stay in the KV cache and are overwritten by later tokens, so no rollback pass exists.
- **Consequences**: 1.66x decode (30.10 -> 49.92 t/s) on a repetitive story prompt with identical 127-token ids; short non-repetitive answers can lose slightly (ChatML: 24.56 vs 27.15 t/s); each model carries 3.6 MB of verify-logits scratch; sampled and penalized runs keep the original path.

### ADR-002: Speculation pins the per-head attention schedule
- **Date**: 2026-11-01
- **Status**: Accepted
- **Context**: The speculative verifier runs the batched prefill path while decode switches to grouped-query attention at 256 positions. The schedules agree on the fidelity corpus (top-1 497/497, mean KL 5.1e-12) but not by construction, so a near tie could accept a draft the sequential decode would not. Prefill-side GQA would align them, but a token-outer group kernel measured 2048 prefill -5% and decode -13% (510 prefill +33%), and the K/V rows were already in L2.
- **Decision**: `--speculative` sets the per-head schedule on the model (scalar keeps its scalar path), so the verifier and the decode use identical arithmetic. Normal generation keeps auto's grouped schedule. The prefill stays per-head; the group kernel stays head-outer and its comment is corrected.
- **Consequences**: Speculative decode re-measured 2.00x on the repetitive story prompt with identical ids; at 2048 it is 4% ahead of the per-head run but 12% behind auto, and its output agrees with both on the test prompt. The prefill GQA is not shipped, so the 2048 prefill remains the engine's relative weak spot.

### ADR-003: VNNI batch kernels are opt-in, with pre-quantized activations
- **Date**: 2026-11-01
- **Status**: Accepted
- **Context**: The VNNI batch kernel lost end to end because it re-quantized the activation rows on every call, six to seven times per layer. Quantizing each distinct activation once and reusing it across q/k/v and gate/up turns the 510 prefill from 163.1 to 194.5 t/s and the 2048 from 165.6 to 188.2 (the best run; a later 2048 run fell inside the machine noise). The cost is the Q8 activation grid: mean KL 1.568e-3, worst 2.254e-2, top-1 485/497, and free-running ids differ.
- **Decision**: `--vnni` selects the VNNI batch kernels and pre-quantizes once per activation; the default stays the f32 kernels. The decode's single-token VNNI is not claimed (one 510 run lost 29%).
- **Consequences**: Prefill gains 14-19% on the best run, still about 65% of llama.cpp's 2048 rate; the accuracy trade is explicit and opt-in; default output and numbers are unchanged; the fidelity harness can price the option with `--vnni`.

### ADR-004: f16 KV cache is opt-in
- **Date**: 2026-11-01
- **Status**: Accepted
- **Context**: The KV cache is f32 while llama.cpp uses f16, and the 2048 decode is the engine's weak spot. An f16 cache halves the KV (192 -> 96 MiB at 8192 tokens) and reads it with F16C. Measured against the f32 reference over 497 positions: mean KL 1.658e-6, worst 2.446e-5, top-1 497/497, with identical free-running ids on the 2048, story and speculative traces. The speed is mixed (510 prefill +58%, 2048 prefill +14%/-14%, decode -24%/+63% across runs; the machine moves Â±20%).
- **Decision**: Add `--kv f16` (half storage, F16C attention reads); the default stays f32. The plan still prints the f32 KV size, so the budget check stays conservative.
- **Consequences**: The memory case is the reason to use it; the accuracy price is two orders of magnitude below the VNNI's (1.7e-6 vs 1.6e-3 KL); the speed is not a uniform win, so it is not the default; tests 58 -> 60 with the half round-trip and f16 attention differential.

### ADR-005: Continuous batching with per-sequence KV slots
- **Date**: 2026-11-01
- **Status**: Accepted
- **Context**: The sessions benchmark runs N models, so N copies of the weights stream independently. The model can instead own N KV slots and decode one token per slot in one batch pass, sharing the weight read. Eight requests of 32 tokens measure 58.28 t/s aggregate with four slots against 42.21 for four concurrent models (+38%), and the first transcript is token-identical to the single decode.
- **Decision**: Add `sequences` to `Qwen2::load` (default 1), `forward_batch` (one token per sequence with per-token sequence and position), and `bench continuous` (admit into freed slots, prefill the seed per slot, decode the active batch). The scheduler is minimal; there is no paged KV or mixed prefill+decode in one batch.
- **Consequences**: The weights are shared across the decode batch and the KV is `sequences` times the single cache; a newly admitted request's prefill still reads the weights separately; the default single-slot paths are unchanged; the batch parity is checked through the CLI transcript, not a unit test. The follow-up batched a new request's prompt with the active decodes in the same pass (`--prompt-tokens`): 68.98 t/s at 8 prompt tokens vs 62.34 at 1, still identical to `generate`; a 32-token prompt crowds the 64-row batch (54.08), and the KV remains fixed per slot rather than paged.
### ADR-006: int8 KV cache is opt-in
- **Date**: 2026-11-02
- **Status**: Accepted
- **Context**: At 2048 tokens the engine is compute-bound (~12 GB/s effective vs 26 GB/s wall) and the Llama-3B KV is 448 MiB f32. f16 halved it for +14% decode (5.80 -> 6.61 t/s). An int8 block cache (one float scale per 32) halves it again (448 -> 112 MiB) with widen-then-scale attention reads. Measured at 2048: 7.63 t/s (+32% vs f32, +15% vs f16); short-context text identical, long-context prefix identical. Fidelity over 31 positions: mean KL 3.166e-4, worst 1.234e-3, top-1 31/31 â€” between f16 (1.7e-6) and the accepted VNNI (1.6e-3), zero flips.
- **Decision**: Add --kv i8 (int8 storage, widen-then-scale attention reads in head and group kernels, scalar oracle parity); the default stays f32. The plan still prints the f32 KV size, so the budget check stays conservative.
- **Consequences**: The memory case is the reason to use it (long-context, multi-session); at short context the widen+scale is pure overhead (5.20 vs ~9 t/s) so f32 stays faster there; tests 84 -> 86 with head and group int8 differentials.

### ADR-007: Static sparse attention subset (opt-in)
- **Date**: 2026-11-03 (numbered for the `.aikit` sequence; full record lives at `docs/decisions/ADR-0008-static-sparse-subset.md`, whose filename is kept to avoid colliding with the parallel Vulkan `ADR-0007` draft)
- **Status**: Accepted
- **Context**: Latent Sparse Attention (arXiv 2610.42147) selects a kept set per query (sink + selected long-range + window); its indexer (distilled latents, GPU kernels, 10M context) cannot land here. Full record in `docs/decisions/ADR-0008-static-sparse-subset.md`; measurement in `docs/measurement-log.md` Â§50.
- **Decision**: `SparseConfig{enabled,sink=4,window=512,stride=4}` gathered in `attention_head` (f32 KV only), `uses_sparse` before `uses_gqa`, exact dense fallback otherwise; `--sparse` on `generate`/`fidelity`; default off.
- **Consequences**: Fidelity Q8_0 ctx1024: KL 2.6e-02, top-1 975/1023. Generate 8192: prefill attn phase lower both pairs, ids 31/31 identical; 512: ids identical via fallback. Kept opt-in for prefill-bound long prompts.

### ADR-008: Fail-loud error contracts for shapes, params, and schemas
- **Date**: 2026-11-04 (numbered for the `.aikit` sequence; the `docs/decisions/` filename series is separate)
- **Status**: Accepted
- **Context**: Differential testing (scalar vs AVX2, AVX2 vs reference) stays green while both sides compute the wrong thing: truncated block prefixes benchmark as exact, fused BPE merges forge control ids, NaN sampling params and merge ranks degrade silently, unknown GGUF value types desync the cursor, and a throwing test case used to abort the whole suite. Real Qwen/Llama vocabs and model shapes never hit these paths (full byte coverage, whole blocks, valid params), so loud errors cost the hot path one predictable branch and change nothing for valid inputs.
- **Decision**: Throw `std::invalid_argument` (or `runtime_error` at file load) for non-whole-block cols, negative/NaN/out-of-range sampling params, null buffers with size > 0, re-entrant `parallel_for`, attention shapes with stride < head_dim or ragged q8 blocks, unencodable BPE/SPM bytes, unknown GGUF value types, shape overflow, and non-finite SPM scores; exact-fit plan headroom admits weights. The documented "off" sentinels (top_k/top_p/min_p defaults, penalty 1.0, window 0) and degenerate `count <= 0` early-returns are preserved; the CLI catches `std::exception` at its generate path, so bad flags print clean errors. The test harness contains throwing cases and continues the suite.
- **Consequences**: Tests 75 -> 122 with one failing-first test per fix (RoPE odd-dim, alignment cap, plan math, argmax, byte budgets, GGUF strictness x2, sampling validation, seed-0, thread-pool x2, harness containment, BPE forgery/drop, SPM byte/NaN, quant-tail x2, attention shapes, forward smoke); `scripts\test.cmd` and `aikit.py check aegean-tge` stay 4/4 green. Still deferred: CLI numeric strictness (entangled `main.cpp`), VNNI/KQ8 fallback contract, Linux topology stub, GPU cache/loss/threading items, license-text paths, SPM greedy-vs-oracle question.

### ADR-009: kq8d decode scopes are opt-in, default off
- **Date**: 2026-11-08
- **Status**: Accepted
- **Context**: The LM head (3072x128256 Q6_K) and the FFN down projection still ran the float-dequant path. The integer kq8d row kernel is 2.9-3.6x faster on those shapes and decode is matvec-bound, but the activation quantization changes near-tie logits. Block prefill attention, the full q8 value tail and four GQA decode chunks are arithmetic-order or scheduling changes with identical ids, so they can ship as defaults.
- **Decision**: Add `--kq8d head|down|head,down|off` (default off) on `generate` and `fidelity`. `head` routes only `output_logits`; `down` only the single-token `w_down`; prefill batch paths and the attention projections stay float. The defaults ship query-block prefill attention for f32/f16 KV, the full 128-dimension q8 value tail, and four GQA history chunks per KV head above 1k positions; i8 prefill stays per-token.
- **Consequences**: `head`: 399-position mean KL 1.874e-4, top-1 393/399, and 98.83% at 2,399 positions; head matvec 3.3-3.6x, decode about 1.3x at 4k. `head,down`: 9.711e-4 / 390/399 and 97.67% at 2,399 (f16 97.79%); the three-scope stack fails at 97.33%. Default output is unchanged; the opt-in tiers are priced by `tge fidelity --kq8d` and documented in the README and CLI help.
### ADR-010: generate reads long prompts from a file
- **Date**: 2026-11-15
- **Status**: Accepted
- **Context**: The 12k-token prose speculation cell could not be measured because a prompt that long exceeds the Windows command-line limit (about 32k characters) when passed through `--prompt`.
- **Decision**: Add `generate --prompt-file PATH`. The file is read whole, in binary mode, into the same text that `--prompt` sets. A missing, unreadable or empty file, or combining it with `--prompt` or `--tokens`, exits 2 with a `generate:` message. `load_prompt_file` and `prompt_source_conflict` live in `apps/cli/cli_options.hpp` so unit tests can cover them without loading a model.
- **Consequences**: Prompts of any length can be used. The flag is opt-in, so default behaviour is unchanged. Three CLI option tests pin load, rejection and usage text.

### ADR-011: Adaptive greedy verification for isolated one-token drafts
- **Date**: 2026-11-24
- **Status**: Accepted
- **Context**: Greedy prompt-lookup speculation always verified six rows, even when an isolated one-token exact match offered little evidence for a long continuation. Shortening two-token, bigram or gapped matches broke the fused repetitive chain and measured -18.1 percent on the periodic control.
- **Decision**: Only a non-periodic one-token exact match uses a two-row greedy verifier; the second row predicts the successor/correction token. Two-token and longer exact matches, bigram/gapped drafts, period-1/2 locks, sampled speculation and fused steady state keep six rows. Short batches always materialize the correction forward and never enter fused state. The spec summary reports total verifier rows.
- **Consequences**: Generated ids remain byte-identical in interleaved A/B on Q8_0 0.5B/1.5B and Q4_K_M SmolLM2, including periodic and repeat-penalty controls. Natural-prompt decode medians improved 9.7 percent (22/24), 5.1 percent (12/12) and 6.4 percent (9/12); verifier rows fell 72->44, 18->6 and 48->24. Non-speculative and sampled paths are unchanged; weak proposals still pay one correction forward.

### ADR-012: Grouped Q8_0 decode projections for wide models
- **Date**: 2026-11-25
- **Status**: Accepted
- **Context**: Decode performs 169 thread-pool dispatches per token; an empty dispatch measures 4.62 us. Independent same-input Q8_0 projections currently pay separate joins. Grouping improved large Q8_0 models but not the 0.5B model, and inlining the group machinery perturbed fallback paths.
- **Decision**: Add a grouped Q8_0 GEMV kernel that keeps each matrix's row arithmetic and band factor but shares one dynamic-work pool dispatch. Use it for Q/K/V and gate/up only when embedding width is at least 1024, AVX2/FMA is present, and neither scalar kernels nor VNNI is active. Keep the helper out of line, use a stack task fast path with heap fallback, and retain sequential matvec for every other case.
- **Consequences**: Final interleaved decode medians improved 2.8 percent on Qwen2.5-Coder-1.5B Q8_0 (12/12 pairs) and 3.0 percent on train-run16a Q8_0 (11/12), with byte-identical ids. The 0.5B control was neutral at -0.1 percent and the unchanged Q4_K_M control was inside noise at -1.6 percent. Tests increased from 189 to 190 with a bitwise grouped-vs-individual differential and partial-block rejection coverage.

### ADR-013: Separate grouped and sequential decode forward loops
- **Date**: 2026-11-25
- **Status**: Accepted
- **Context**: After grouped Q8_0 dispatch was wired into the shared forward loop, unchanged small/Q4_K_M fallback models showed code-layout and per-layer branch penalties even though their kernels were not called. Moving only the group helper out of line reduced but did not eliminate the effect.
- **Decision**: Select grouped versus sequential decode once at the public forward boundary and instantiate two noinline forward_impl template specializations. The sequential specialization contains no grouping branches, task arrays or group calls; per-layer tensor checks remain only in the grouped specialization.
- **Consequences**: Fallback controls returned inside the noise band: Qwen2.5-0.5B +0.6 percent (6/12) and SmolLM2 Q4_K_M -1.3 percent (6/12), all ids identical. Wide Q8_0 gains remained: Coder-1.5B +2.7 percent (11/12) and train-run16a +3.4 percent (20/24). The source loop stays single-sourced while the generated hot paths are isolated.

### ADR-014: Two-row register-blocked Q8_0 prefill
- **Date**: 2026-11-25
- **Status**: Accepted
- **Context**: The shipped Q8_0 batch kernel processes one output row at a time and reloads the same activation vectors for every row. A two-row tile can reuse those loads, but a 2x4 tile doubles weight-load traffic and a full 2x8 register tile exceeds the 16-YMM budget.
- **Decision**: Add a 2-row by 8-token Q8_0 prefill kernel. Row 0 keeps eight named YMM accumulators; row 1 keeps eight aligned L1 scratch accumulators. Each widened weight block is loaded once per row and each activation load feeds both rows. Use it only for AVX2+FMA, non-VNNI/non-scalar Q8_0 batches with even rows, token counts divisible by eight and at most 16384 rows. The full-vocabulary output projection and every unsupported shape keep the shipped kernel.
- **Consequences**: Bitwise differential coverage passes for tiled and fallback shapes. Final interleaved prefill throughput improved 5.9 percent at 512 and 4.0 percent at 2048 tokens on Qwen2.5-0.5B Q8_0 (11/12 pairs each), and 11.7/9.0 percent on Qwen2.5-Coder-1.5B Q8_0 (8/8 each). Generated tokens were identical. Tests increased from 190 to 191.

### ADR-015: Paired-row K-quant prefill
- **Date**: 2026-11-25
- **Status**: Accepted
- **Context**: The float K-quant prefill kernel dequantized one output row at a time and reloaded every activation vector for each row. Integer KQ8 prefill and fused decode dots were already separate paths and could not share this optimization without changing their arithmetic.
- **Decision**: Add a two-row dequantize-then-dot prefill kernel. Dequantize two weight rows into per-worker scratch, then compute both four-accumulator dots with one set of activation loads. Route only the existing float dequant prefill branch through it when AVX2+FMA is present, rows are even and tokens exceed one. Integer KQ8, decode, scalar and odd-row paths keep their existing kernels.
- **Consequences**: Bitwise differentials pass for Q4_K/Q6_K, even and odd-row fallback shapes, and multiple column/token sizes. Interleaved prefill throughput improved 16.8/15.4 percent on Qwen2.5-0.5B Q4_K_M, 13.8/11.0 percent on SmolLM2-135M Q4_K_M, and 41.7/18.5 percent on Qwen2.5-0.5B Q5_K_M at 512/2048 tokens. Generated tokens were identical. Tests increased from 191 to 192.

### ADR-016: Fused K-quant decode dots use wider unpack with unchanged arithmetic
- **Date**: 2026-11-26
- **Status**: Accepted
- **Context**: K-quant decode ran at 41-56% of the bandwidth ceiling; the Q6_K dot did 8-value 128-bit unpacking and recomputed scale factors, and the Q4_K dot did 14 shuffles per 64 values
- **Decision**: Q6_K unpacks 32 values per 256-bit op with factors hoisted per 128 values; Q4_K widens bytes once with vpmovzxbd for both nibbles; per-accumulator FMA order, lane map and dequant rounding stay identical
- **Consequences**: Bit-identical to dequantise-then-dot (memcmp tests); 1.5B Q4_K_M +5.9% and 3B +3.6% decode, 0.5B flat; fmsub dequant was rejected as no gain

### ADR-017: Add fused single-row decode dots for Q5_0, Q5_1 and Q5_K
- **Date**: 2026-11-26
- **Status**: Accepted
- **Context**: These formats decoded through dequantise-to-scratch then dot_f32, writing and re-reading every weight as float; 0.5B Q4_K_M is mostly Q5_0 and Q5_K_M models are mostly Q5_1
- **Decision**: gemv_q5_fused_avx2 expands the 5-bit values in registers and FMAs each 8-value slice into the dot_f32 accumulator for its lane, with the stored path's dequant arithmetic; routed from Qwen2::matvec behind the existing FMA gate, with batch fallback for tokens > 1 or partial blocks
- **Consequences**: Bit-identical to dequantise-then-dot (memcmp test over three kinds); decode +16-23% on Q5-heavy models, unchanged elsewhere

### ADR-018: Fused decode dots band rows by workers x 16, bounded to multiples of 16
- **Date**: 2026-11-26
- **Status**: Accepted
- **Context**: With four bands per worker the last band on a slow E-core ends every compute-heavy fused matvec; unbounded finer bands made small models write the same output cache line (SmolLM2 -14.2%)
- **Decision**: fused_decode_band_rows uses rows / (threads * 16), at least 16 rows, rounded up to a multiple of 16, for the Q4_K, Q6_K and Q5 fused gemv kernels
- **Consequences**: Partition only, results bit-identical; 1.5B +8.1% and 3B +12.7% decode, small models unchanged

### ADR-019: Shared decode_band_rows helper; Q8_0 decode uses eight bounded bands per worker
- **Date**: 2026-11-26
- **Status**: Accepted
- **Context**: Four bands per worker left the last band on a slow E-core as the tail of every Q8_0 decode matvec; the fused-dot kernels already needed a row-floored finer split
- **Decision**: kernels.hpp exposes inline decode_band_rows(rows, threads, bands_per_worker) with a 16-row floor and 16-row multiples; Q8_0 single and group gemv use 8, fused K-quant/Q5 dots use 16; group task estimate and stack buffer sized to 8 per worker and 512 slots
- **Consequences**: Partition only, results bit-identical; Q8_0 decode +2.3-3.1% on a quiet machine

### ADR-020: Vector scale and minimum factors for fused Q4_K, Q5_K and Q6_K decode dots
- **Date**: 2026-11-26
- **Status**: Accepted
- **Context**: Per 256-weight block the fused dots spent about as many instructions on scalar scale unpacking, multiplies and broadcasts as on the vector body, leaving K-quant decode compute-bound per core
- **Decision**: k_scale_min_factors unpacks Q4_K/Q5_K scales and minimums with 32-bit integer ops and converts and multiplies them as vectors; Q6_K converts its int8 scales as a vector; the dots broadcast factors from a stack array
- **Consequences**: Same integers and same single float multiplies, so bit-identical (memcmp tests); 1.5B Q4_K_M +9.3% and 3B +11.7% decode, small models flat

### ADR-021: Two-pass f32 GQA decode attention with precise vector exp and parallel merge
- **Date**: 2026-11-26
- **Status**: Accepted
- **Context**: At long context the GQA chunk kernel called scalar std::exp per token per head and the chunk merge ran serially with two exps per chunk, so attention ran about 3x off its memory roofline
- **Decision**: attention_group_avx2 uses a two-pass softmax for f32 KV with exp_avx2_precise (about 1e-7 relative, Cody-Waite plus Cephes minimax), value sum in registers at head_dim 64; merge_gqa_chunks does a single pass against the global maximum on the pool; f16 and int8 KV unchanged; the scalar-oracle test tolerance is unchanged
- **Consequences**: Not bit-identical to the streaming kernel but within 1e-7 relative: ids identical in six long runs, fidelity KL 7.5e-12 and top-1 1023/1023; 0.5B Q8_0 +8.9% at 2k context

### ADR-022: Two-pass GQA decode attention also serves f16 KV
- **Date**: 2026-11-26
- **Status**: Accepted
- **Context**: The f16 KV GQA chunk kernel still called scalar std::exp per token per head
- **Decision**: group_head_two_pass is a template over f32 and f16 elements, reusing the f16 key dot of the streaming kernel and the precise vector exp; int8 KV keeps the streaming kernel
- **Consequences**: Scores unchanged, exp differs at 1e-7; ids identical in three long runs, fidelity mean KL unchanged, top-1 1022/1023 versus 1023/1023; 0.5B Q8_0 f16 KV +11.9% at 2k

### ADR-023: Two-pass GQA decode attention also serves int8 KV
- **Date**: 2026-11-26
- **Status**: Accepted
- **Context**: The int8 KV GQA chunk kernel still streamed an online softmax with scalar std::exp per token per head and rescaled the value accumulators whenever the running maximum moved; at a 1,953-token context attention took 23% of decode for i8 KV versus 13-16% for f16/f32
- **Decision**: group_head_two_pass_q8 scores with the streaming kernel's q8 dot, applies exp_avx2_precise to the score array, then accumulates the int8 values widened and scaled per 32-value block with the softmax weight folded into the block scale; head_dim 64 keeps eight value accumulators in registers, other aligned head dims use the generic per-block loop; int8 KV joins the existing two-pass dispatch when head_dim is a multiple of 8
- **Consequences**: Scores are unchanged and only the exp, weight-order and value sum differ at about 1e-7; ids identical in every A/B pair and on Phi-3.5-mini (head_dim 96, 2 pairs) and Qwen2.5-1.5B (head_dim 128, 3 pairs) cross-checks; fidelity against the scalar oracle is unchanged within noise (mean KL 3.450e-2 vs 3.441e-2, top-1 940/1023 vs 941/1023, one near-tie); i8 KV decode +9.5% at 2k context and +17.1% at 3.8k, with the attention phase 38% faster at both; tests stay 193/193 through the existing attention_group_i8_matches_float differential

### ADR-024: F16C half-to-float for hot block-scale decode
- **Date**: 2026-11-26
- **Status**: Accepted
- **Context**: Every K-quant super-block and Q8_0 block stores its scale as fp16; half_to_float is a branchy software converter written for the scalar oracle, and objdump showed its special-case chain inside the per-block loop of the kq8 prefill dots and the fused decode dots, leaving the kernels far below their arithmetic ceiling
- **Decision**: Add tge::cpu::half_to_float_fast, which uses _cvtsh_ss when __F16C__ is defined and falls back to half_to_float otherwise; use it for block scales in the kq8 batch dots, all fused and stored dequantizers in dequant_avx2.cpp and the Q8_0 batch, gemv and VNNI kernels; the reference half_to_float stays the semantics for scalar, oracle and test code
- **Consequences**: Identical bits for every finite value, zero and infinity, because IEEE half-to-float is exact; only a signalling-NaN scale field differs (hardware quiets it), which no GGUF quantizer or test produces. kq8 prefill 306.6 -> 346.6-381.6 GFLOPS at 64 tokens and 340 -> 411 at 256, q6_K +6%, fused q4_K decode +5-8%; real 1.5B Q4_K_M prefill +15% (6/6 pairs, ids identical), Llama-3B +13%, 0.5B Q8_0 +1.5%. Tests stay 193/193 and no assertion changed

### ADR-025: Reuse the Q8_K activation scratch in the kq8 batch kernel
- **Date**: 2026-11-26
- **Status**: Accepted
- **Context**: The kq8 prefill entry allocated a fresh Q8KBlock vector per matvec and value-initialised every 292-byte block before quantize_row_q8k cleared each block again; the single-row entry already kept its scratch thread-local for the same reason
- **Decision**: Keep the batch activation scratch in a thread-local vector sized to the largest call, clear a block in the quantizer only on the zero-maximum path, and read the filled buffer in the band lambda through a plain pointer because a thread_local name resolves to the worker's own empty scratch on pool threads
- **Consequences**: Bit-identical results: non-zero blocks write qs, bsums and d in full and the zero block is still cleared. Standalone kq8 4864x1536 improved 403.9 -> 420.0 GFLOPS at 64 tokens (+4.0%) and 381.6 -> 415.0 at 512 (+8.8%), 3 pairs each, new >= old in all six; real 1.5B Q4_K_M prefill +1.0% median with ids identical, 0.5B flat. Tests stay 193/193

### ADR-026: Two tokens per weight pass in the integer Q4_K prefill kernel
- **Date**: 2026-11-27
- **Status**: Accepted
- **Context**: The kq8 kernel re-decodes every weight block once per token; weight traffic outweighs activation traffic about 37:1, and the three earlier structural experiments all left that ratio unchanged
- **Decision**: Add dot_q4k_q8k_x2, which applies one decoded Q4_K block to two activation rows with each token's operation order unchanged, plus gemv_dequant_batch_kq8_x2_avx2 walking token pairs inside each row band with a single-token tail; route Q4_K prefill to it while Q6_K keeps the single-token entry; reject the four-token variant after measurement
- **Consequences**: Bit-identical output proven by an exact memcmp differential over 2/3/6/7 tokens. Bench 4864x1536 improves 416.0 -> 534.6 GFLOPS at 64 tokens (+28.5%) and 389.9 -> 554.8 at 256 (+42.3%). Real prefill rises +18.6% on Qwen2.5-1.5B Q4_K_M (149.1 -> 176.9 t/s median) and +18.3% on Llama-3.2-3B Q4_K_M, ids identical in all pairs, 0.5B Q4_K_M +5.9% amid noise. The four-token variant was equal or worse (register pressure) and is not kept. Tests 194/194

### ADR-027: Paired-token prefill extended to Q6_K
- **Date**: 2026-11-27
- **Status**: Accepted
- **Context**: Q4_K_M keeps Q6_K for the output head and some attn_v/ffn_down tensors, a large share of weight bytes that still ran one token per weight pass after the Q4_K pairing
- **Decision**: Add dot_q6k_q8k_x2 with the same structure as the Q4_K pair - one decoded block applied to two activation rows, sharing ql/qh loads, six-bit decode and scale shuffles - and extend the paired batch entry to serve both K-quant kinds
- **Consequences**: Bit-identical proven by an exact memcmp differential over 2/3/5 tokens. Bench 3072x1536 Q6_K improves 276.3 -> 391.6 GFLOPS at 64 tokens (+41.7%) and 335.1 -> 438.6 at 256 (+30.9%). Real prefill gains +4.3% on Qwen2.5-1.5B Q4_K_M and +7.6% on Llama-3.2-3B Q4_K_M over the Q4_K-only pairing, ids identical in all pairs. Tests 195/195

### ADR-028: Model-size-aware default decode pool
- **Date**: 2026-11-27
- **Status**: Accepted
- **Context**: The topology-only decode default chose 12 workers on this 10C/16T host. A fresh same-binary 12-vs-14 sweep showed 14 helping large models (+5.1% Qwen-1.5B Q4_K_M, +7.5% Llama-3B Q4_K_M, +3.8% Coder-1.5B Q8_0) while 0.5B Q8_0 lost 3.9% and 0.5B Q4_K_M was flat, with identical ids. The default had no model information to express that split.
- **Decision**: Add resolve_decode_threads(parameter_bytes): models with at least 1 GiB of stored tensor bytes use the topology base plus two workers, capped at the logical processor count; smaller models keep the base. Qwen2 resolves and caches that count from ModelPlan::parameter_bytes at load, then routes its decode pool, matvec and attention scheduling through an inline decode_threads() member select. An explicit --threads value still wins, and resetting it to zero restores the cached model-aware default. Lazy pool construction is split into an inline null-check fast path and a noinline cold helper so the steady-state matvec makes no resolver or pool-creation call.
- **Consequences**: Quiet old/new A/B has identical ids in every pair. Median paired gains: Qwen-1.5B Q4_K_M +4.82% (10/12), Llama-3.2-3B Q4_K_M +5.39% (6/6), Coder-1.5B Q8_0 +3.72% (5/6), Coder-1.5B Q4_K_M +1.25% (3/4), Phi-3.5-mini +2.58% (4/4). Small Q4_K/Q8_0 controls are +1.45%/-0.50% paired median and explicit-12 is +0.10%, all flat. Tests are 197/197; the policy test failed first before implementation. The 1 GiB threshold is a measured heuristic for this hybrid topology, not a universal law.

### ADR-029: Admit all free continuous-batch slots in one forward_batch pass
- **Date**: 2026-11-29
- **Status**: Accepted
- **Context**: The continuous bench admitted one request per step, so an 8-slot run spent seven weight-stream passes carrying only 1..7 rows before steady state. forward_batch is float-only and row-independent, with an exact memcmp differential pinning partial-token groups, so the ramp passes are avoidable work rather than a correctness constraint.
- **Decision**: Collect every free slot that fits the 64-row prefill budget, apply the existing shared-prefix prime per slot, append all admission rows to one batch, take one argmax per row, and finish each slot independently. Long prompts keep a two-phase ramp when a full prompt would exceed the row budget.
- **Consequences**: Interleaved same-window A/B on SmolLM2-135M Q8_0 with identical transcripts and first ids: 8 slots 168.98 -> 203.50 t/s aggregate (+20.43%, 7/8 wins); 4 slots 121.09 -> 141.51 (+16.86%, 6/6); 48-token i8 prefix 178.80 -> 206.56 (+15.53%, 3/6, recorded as noisy). scripts/test.cmd passed with 100% tests. Raw data and baseline binary are in reports/ (local-only).

#### ADR-029 addendum (2026-11-29): admission row index
The first implementation double-counted `active_count` when locating an
admission's trailing logits row. Corrected to use `batch_tokens.size()` via
`tge::cli::admission_last_row`, with a unit test pinning the invariant. The
performance claim in ADR-029 is unchanged: a quiet-box recheck measured
414.07 -> 474.36 t/s aggregate, +14.61%, 8/8 pairs, identical transcripts.

### ADR-030: Raise the --sequences auto ceiling to 16
- **Date**: 2026-11-29
- **Status**: Accepted
- **Context**: After Wave 35 admitted all free slots in one pass, the old 8-slot auto ceiling was the only thing preventing extra decode rows per weight-stream pass. On this host auto computed ~42 slots from 7.5 GiB headroom and 180 MiB KV/session.
- **Decision**: Clamp auto's computed slot count to 16 instead of 8. Explicit --sequences is unchanged up to 64; lower-memory hosts still choose fewer slots from the headroom quotient.
- **Consequences**: Interleaved A/B with identical transcripts: 16 requests +62.56% (8/8), 32 requests +98.72% (8/8), 48-token prompt +84.54% (6/6), i8 KV +49.42% (5/6) aggregate tok/s. scripts/test.cmd passed. Memory use 2.9 GiB KV at 16 slots, within measured headroom.

### ADR-031: Apply the kept priority ladder to every decode command
- **Date**: 2026-11-29
- **Status**: Accepted
- **Context**: The caller-thread and process-class priority steps were kept for single-stream generate but missing from continuous and sessions decode, whose workers were already ABOVE_NORMAL.
- **Decision**: Move both calls into apply_decode_priority() invoked once from dispatch_main, covering all commands; remove the duplicate from command_generate. No higher priority rung is introduced.
- **Consequences**: Interleaved A/B, identical transcripts: SmolLM2-135M Q8_0 +45.16% (9/12) and +51.23% (11/12 with reversed order), combined 20/24 wins; Qwen2-1.5B Q4_K_M +3.00% (7/8). generate text byte-identical. scripts/test.cmd passed.

### ADR-032: Narrow prefill pool for short chunks on small-width models
- **Date**: 2026-11-29
- **Status**: Accepted
- **Context**: A 16-thread prefill pool is slower than the explicit --threads count for <=32-token chunks on 576-dim models, but faster at >=64 tokens and on 1536-dim models.
- **Decision**: Add a prefill-only parameter to batch_matvec and a lazily created short_prefill_pool sized to threads_. Apply only for prefill_run calls with tokens<=32, embedding_length<=768, explicit --threads, and no --prefill-threads override. forward_batch is untouched.
- **Consequences**: pp16 +31.89% (8/8) and pp32 +4.13% (5/8) in the final window, larger gains in earlier windows, continuous +2.29% (9/16), ids identical, 100% tests. Intermediate variants that touched forward_batch regressed and were corrected before delivery.

### ADR-033: Physical-core prefill pool for short chunks up to 64 tokens
- **Date**: 2026-11-29
- **Status**: Accepted
- **Context**: A reviewer-requested 6-8 thread probe showed 6 and 8 lose at 64 tokens while 10 (the physical core count) wins at 32/48/64 with identical ids.
- **Decision**: Size short_prefill_pool from physical cores clamped to logical cores, and extend its guard from tokens<=32 to tokens<=64. Keep the prefill-only, dim<=768, explicit-threads and no-override gates.
- **Consequences**: Interleaved A/B, identical ids: pp32 +14.34% (10/12), pp48 +25.30% (12/12), pp64 +10.55% (11/12); pp96 +3.98% (8/12) and continuous -0.47% (5/12) are noise-level controls. scripts/test.cmd passed.

### ADR-034: 12-worker prefill pool for 65-128-token chunks
- **Date**: 2026-11-29
- **Status**: Accepted
- **Context**: After the 10-worker pool was limited to <=64 tokens, a reviewer-requested sweep showed 12 workers (not 8 or 10) win for 65-128-token chunks on 576-dim models with identical ids.
- **Decision**: Add a lazily created 12-worker mid_prefill_pool_ selected only for prefill_run calls with 65<=tokens<=128, embedding_length<=768, explicit --threads and no --prefill-threads override. Keep the existing 10-worker pool for <=64 and the wide pool elsewhere.
- **Consequences**: Interleaved A/B, identical ids: pp80 +13.42% (11/12), pp96 +13.34% (12/12), pp112 +12.11% (12/12), pp128 +8.43% (12/12). Continuous control flat across 44 pairs; scripts/test.cmd passed.

### ADR-035: Multi-slot greedy speculation in continuous batching
- **Date**: 2026-11-29
- **Status**: Accepted
- **Context**: forward_batch is already a per-sequence, per-position, float_only batched verifier; continuous batching never used it for speculation, and the single-sequence verify_draft path is incompatible with occupancy invariance.
- **Decision**: For active slots with a proven period-1 lock and enough remaining tokens, append draft rows to the same forward_batch within the 64-row budget and accept with the greedy argmax rule; count emitted ids normally.
- **Consequences**: Interleaved A/B, byte-identical ids and token counts: 8-slot/32-token +46.02% (12/12), auto/32-request +46.40% (12/12), 8-token +7.33% (7/8), 48-token prompt +1.91% (5/8). scripts/test.cmd passed. A remaining-token gate was added after the first version regressed short runs.

### ADR-036: Corrected per-slot spec-row budget with bonus-token headroom
- **Date**: 2026-11-29
- **Status**: Accepted
- **Context**: Wave 52 redistributed spare verify rows but capped a slot at tokens-n, emitting one token beyond the requested count; wave 51's uniform division also wasted rows declined by ineligible slots.
- **Decision**: Cap at tokens-n-1 so the bonus token always has a position, and redistribute the remaining 64-row budget to locked slots round-robin. Leave the accept loop unchanged.
- **Consequences**: Interleaved A/B, identical ids and token counts: 8-slot +15.74% (11/12), auto flat across 28 pairs, short +7.41% (6/8), single-stream text/ids identical. scripts/test.cmd passed.

### ADR-037: In-pass d0 pre-check for continuous speculation
- **Date**: 2026-11-30
- **Status**: Accepted (correctness hardening, no speed claim)
- **Context**: Continuous speculation committed a history-locked token without checking the decode row's argmax, unlike the shipped single-stream path; a spurious lock could emit a non-greedy id.
- **Decision**: Compute argmax of the slot's decode row once and fall back to plain decode when it differs from the locked token. No extra forward pass or rows.
- **Consequences**: Byte-identical ids and token counts in every A/B pair; aggregate throughput flat across 28 headline pairs (sign flips between windows). scripts/test.cmd passed. Integer-dot alternatives were all killed by prior art.

### ADR-038: 14-worker prefill pool for 129-256-token prompts
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: A 24-pair interleaved test showed 14 workers beat the default at 256-token prefill on 576-dim models (24/24, +4.64%) while earlier 12-pair data was considered too noisy to ship.
- **Decision**: Add a lazy 14-worker pool selected by prefill_run for 129-256-token prompts on <=768-dim models with explicit --threads and no prefill override; use it for matvec bands and attention_batch. Keep all existing width tiers.
- **Consequences**: pp256 +4.50% (11/12), ids identical; pp64/128/512 and continuous controls flat; scripts/test.cmd passed.

#### ADR-038 addendum (2026-11-30): default invocations
The 129-256-token 14-worker tier no longer requires an explicit --threads flag.
A no-flag A/B gave pp256 890.80 -> 1118.95 t/s (+25.61%, 12/12) with identical
ids; pp128/pp512 and continuous auto32 controls were flat. scripts/test.cmd passed.

#### ADR-038 addendum (2026-11-30): extend to 512 tokens
The 14-worker prefill tier now applies to 129-512-token prompts on <=768-dim
models. Interleaved A/B with identical ids: pp384 +15.90% (10/10), pp512
+26.42% (10/10); pp256 and continuous controls flat; scripts/test.cmd passed.

#### ADR-038 addendum (2026-11-30): extend to 1024 tokens
The 14-worker prefill tier now applies to 129-1024-token prompts on <=768-dim
models, matching the 128-row chunk regime. Interleaved A/B with identical ids:
pp768 +20.03% (24/24), pp1024 +19.88% (23/24); controls flat across windows;
scripts/test.cmd passed.

#### ADR-038 addendum (2026-11-30): extend to 2048 tokens
The 14-worker prefill tier now applies to 129-2048-token prompts on <=768-dim
models, including the 64-row chunk regime. Interleaved A/B with identical ids:
pp1536 +26.94% (24/24), pp2048 +28.03% (24/24); pp1024 and continuous controls
flat within noise across 40 pairs; scripts/test.cmd passed.

#### ADR-038 addendum (2026-11-30): extend to 3072 tokens
The 14-worker prefill tier now applies to 129-3072-token prompts on <=768-dim
models. Interleaved A/B with identical ids: pp3072 +27.13% (24/24); pp2048 and
continuous controls flat; scripts/test.cmd passed.

#### ADR-038 addendum (2026-11-30): extend to 4096 tokens
The 14-worker prefill tier now applies to 129-4096-token prompts on <=768-dim
models, the full default context. Interleaved A/B with identical ids: pp4096
+31.62% (16/16); pp3072 and continuous controls flat; scripts/test.cmd passed.

#### ADR-038 addendum (2026-11-30): extend to 8190 tokens
The 14-worker prefill tier now applies to 129-8190-token prompts on <=768-dim
models, the full usable 8192 context. Interleaved A/B with identical ids:
pp8190 +22.51% (8/8); pp4096 and continuous controls flat within noise;
scripts/test.cmd passed.

### ADR-039: Short prefill tier for default invocations
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: The <=64-token pool required an explicit --threads even though the long tier did not; default invocations paid the wide 16-worker overhead.
- **Decision**: Set short_hint_ to physical-core count for <=64-token prompts on <=768-dim models when no thread override is present, and route matvec and attention to the existing 10-worker short pool. Explicit thread flags keep their prior paths.
- **Consequences**: Interleaved A/B with identical ids: pp32 +48.83% (12/12), pp64 +22.93% (12/12), pp128/pp256 and continuous controls non-regressing. scripts/test.cmd passed.

### ADR-040: Mid prefill tier for default invocations
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: The 12-worker mid pool required an explicit --threads even though the long and short tiers did not.
- **Decision**: Set mid_hint_=12 for 65-128-token prompts on <=768-dim models without thread overrides; route matvec and attention to the existing mid pool. Explicit flags unchanged.
- **Consequences**: Interleaved A/B with identical ids: pp96 +8.99% (12/12), pp128 +8.92% (12/12), pp64/pp256 controls flat; continuous medians negative with ~48% wins over 44 pairs and no reachable code path, recorded as noise. scripts/test.cmd passed.

### ADR-041: 12-worker short prefill pool
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: The short pool was sized at physical cores (10) from wave 47, before the tier was extended to default invocations; a proxy ranked 12 best at pp32.
- **Decision**: Size short_prefill_pool and short_hint_ to 12 (clamped to logical cores), keeping explicit --threads worker counts.
- **Consequences**: Interleaved A/B with identical ids: pp32 +10.42% (10/10), pp64 +13.28% (10/10), --threads 6 variants +5.72%/+11.05%, controls flat. scripts/test.cmd passed.

### ADR-042: 13-worker mid prefill pool
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: The mid pool used 12 workers from wave 48; 13 was never measured and a proxy ranked it best at 65-128 tokens.
- **Decision**: Size mid_prefill_pool and mid_hint_ to 13 (default invocations); keep explicit --threads worker count at 12.
- **Consequences**: Interleaved A/B with identical ids: default pp96 +4.80% (10/12), pp128 +6.64% (12/12), explicit-thread +6.05%/+5.29%, controls flat. scripts/test.cmd passed.

### ADR-043: Split short prefill tier at 32 tokens
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: An actual-source 11-worker short pool won at pp32 but was flat at pp64, so one worker count cannot serve <=64.
- **Decision**: Add an 11-worker tiny_prefill_pool for <=32-token prompts on <=768-dim models without thread overrides; keep the 12-worker short pool for 33-64, with identical selection in matvec and attention.
- **Consequences**: Interleaved A/B with identical ids: pp32 +6.01% (15/16); pp64/pp96 and continuous controls flat; scripts/test.cmd passed.

### ADR-044: 10-worker tiny prefill pool
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: Actual-source A/Bs repeatedly disagreed with flag proxies for pool sizes; 10 workers had never been tested in the <=32-tier.
- **Decision**: Size tiny_prefill_pool and tiny_hint_ to 10 for <=32-token prompts on <=768-dim models without thread overrides; other tiers unchanged.
- **Consequences**: Interleaved A/B with identical ids: pp32 +5.91% (13/16); pp64/pp96 and continuous controls flat within noise; scripts/test.cmd passed.

### ADR-045: 9-worker tiny prefill pool
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: Actual-source A/Bs kept overturning proxy rankings; 9 was the next untested value in the <=32 tier after 10 beat 11.
- **Decision**: Size tiny_prefill_pool and tiny_hint_ to 9 for <=32-token prompts on <=768-dim models without thread overrides; other tiers unchanged.
- **Consequences**: Interleaved A/B with identical ids: pp32 +4.41% (16/16); pp64/pp96 and continuous controls flat within noise; scripts/test.cmd passed.

### ADR-046: 8-worker tiny prefill pool
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: Actual-source tests kept improving the tiny tier as worker count fell (12 -> 11 -> 10 -> 9); 8 was the next untested value.
- **Decision**: Size tiny_prefill_pool and tiny_hint_ to 8 for <=32-token prompts on <=768-dim models without thread overrides; other tiers unchanged.
- **Consequences**: Interleaved A/B with identical ids: pp32 +8.14% (15/16); pp64/pp96 and continuous controls flat; scripts/test.cmd passed.

### ADR-047: Tiny prefill tier for explicit-thread runs; reset all tier hints
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: The 8-worker tiny tier was gated on threads_==0, and tiny_hint_ was the only tier hint not reset in prefill_run (stale-hint correctness risk).
- **Decision**: Reset tiny_hint_ alongside the other hints, and apply the tiny tier to <=32-token prompts on <=768-dim models with no prefill override regardless of explicit --threads.
- **Consequences**: Interleaved A/B with identical ids: pp32 --threads 6 +30.74% (8/8) and +28.53% (8/8); pp48/pp64/default/continuous controls flat; scripts/test.cmd passed. Closes a latent stale-hint bug.

### ADR-048: 12-worker short tier for explicit-thread invocations
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: The 33-64 short tier was default-only; explicit --threads runs used the same 12-worker pool but only 6 workers.
- **Decision**: Apply short_hint_=12 to explicit-thread runs too, with identical matvec and attention selection; mid and tiny tiers unchanged.
- **Consequences**: Two replicated interleaved A/B batches with identical ids: pp48 +8.10%/+7.27% (10/12 each), pp64 +11.13%/+9.35% (12/12 each); pp32/pp96/continuous controls flat; scripts/test.cmd passed.

### ADR-049: Automatic prompt-lookup speculation for repetitive greedy prompts
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: Prompt-lookup speculation is lossless for greedy ids but was opt-in, so repetitive prompts paid full decode cost even though the lookup had an anchor.
- **Decision**: For greedy generation with default Auto attention (no sparse, GPU off), enable speculation automatically when the prompt contains a 4-gram that occurs at least twice; `--no-speculative` disables it and `--speculative` still forces it. Sampled generation stays opt-in.
- **Consequences**: Two interleaved batches on docs/architecture.md with byte-identical ids: +56.07% (6/6) and +61.81% (6/6); a 6567-token random-word prompt has no repeated 4-gram and stays on the plain path; scripts/test.cmd passes 200/200.

### ADR-050: Run speculative verification through the sequential attention path
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: ADR-049's automatic speculation inherited a per-head pin because the six-row verifier used block-prefill attention; on a quiet 3k-token run that pin made spec slower than no-spec.
- **Decision**: `verify_draft_logits` now calls `prefill_run(..., decode_attention=true)`, keeping the projections batched but running each verifier row through the same `attention()` path as a sequential decode. The CLI head pin is removed.
- **Consequences**: Two interleaved batches on docs/architecture.md with byte-identical ids: +52.91% (6/6) and +50.78% (6/6) over the old head-pinned binary; plain auto +9.46% (6/6); Qwen1.5B short-context control -0.51% (1/2); scripts/test.cmd passes 200/200.

### ADR-051: Batch the speculative verifier's GQA rows into one dispatch
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: The GQA-native verifier (ADR-050) dispatched each of its six rows separately, repeating the per-row task tail six times; decode attention was 56% of the speculative phase.
- **Decision**: `attention_gqa_rows` flattens rows x kv_heads x kMaxGqaChunks into one pool dispatch with a row-indexed state stride. Each row keeps its standalone chunk split, so output is bit-identical. Head/scalar/sparse still fall back to per-row `attention()`.
- **Consequences**: 19/24 interleaved pairs over four samples (79%) with ids identical: +13.40%, +7.90%, +10.31%, +16.25%; decode attention share 56% -> 34% on one run; scripts/test.cmd passes 200/200.

### ADR-052: Parallel value pass for block prefill attention
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: The block kernel ran QK, softmax and the value pass serially per head; 9-head models used 9 of 14 prefill workers for the whole phase, and the value pass is roughly half the attention work.
- **Decision**: Split the block kernel into a scores+softmax phase and a value-tile phase; `attention_batch` dispatches `heads` then `heads x ceil(tokens/8)`. The combined entry point stays for tests.
- **Consequences**: Interleaved A/B on docs/architecture.md with identical ids: attention time -7.37% (6/6), -7.70% (6/6), -5.24% (5/6), combined 17/18; scripts/test.cmd passes 200/200.

### ADR-053: Key-range split for the block-attention QK pass
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: After ADR-052 parallelized the value pass, QK+softmax still ran one task per head; 9-head models left 5 of 14 prefill workers idle.
- **Decision**: Split QK and softmax into separate kernels; `attention_batch` dispatches `heads x key_chunks` QK tasks at equal causal-work boundaries, then `heads` softmax, then value tiles. `key_chunks = ceil(workers/heads)` capped at 4 for chunks >=32 tokens.
- **Consequences**: Interleaved A/B on docs/architecture.md with identical ids: attention -4.45% (5/6), -8.10% (5/6), -3.78% (4/6), combined 14/18; scripts/test.cmd passes 200/200.

### ADR-054: Wider QK key-range fan-out
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: ADR-053 used ceil(workers/heads) key ranges (2 at 9 heads/14 workers), leaving a long second-task tail.
- **Decision**: Use ceil(2 * workers / heads), capped at 4 and floored at 2, when heads < workers and the chunk has at least 32 tokens.
- **Consequences**: Interleaved A/B on docs/architecture.md with identical ids: attention -3.97% (5/6), -2.82% (4/6), -6.72% (7/8), -5.74% (5/6), combined 21/26 (81%); scripts/test.cmd passes 200/200.

### ADR-055: Three QK key ranges for 9-head block attention
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: ADR-054 chose ceil(2 * workers / heads) QK key ranges, capped at 4. At 9 heads and 14-16 workers that is 36 tasks: two full claim waves plus a short third wave that leaves most workers idle.
- **Decision**: Cap the QK key_chunks at 3 (floor 2) while keeping the same equal causal-work boundaries. Nine-head models now dispatch 27 tasks, two nearly complete waves on 14-16 workers; 12-head models already chose 3, so their schedule is unchanged.
- **Consequences**: Pinned-core interleaved A/B on docs/architecture.md (3093 tokens, 16 generated tokens, --threads 6), attention phase, ids byte-identical in every pair: median 12300.3 ms -> 11342.1 ms (-7.79%), 5/6 wins. scripts/test.cmd passes 200/200. Raw: reports/ab-wave74-keychunks3-attn.txt.

### ADR-056: Token x KV-head split for per-token attention
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: i8 KV and the sparse/scalar fallback use the per-token kernel; a 128-token chunk gave one task per token, each running all heads over a growing causal prefix.
- **Decision**: When `tokens * kv_heads >= workers`, dispatch one task per (token, KV head) and compute that KV head's query-head group in ascending order. Every (token, head) is still computed once.
- **Consequences**: Interleaved A/B with `--kv i8` on docs/architecture.md, ids identical: attention -4.46% (5/6), -4.57% (6/6), -4.38% (6/6), combined 17/18; scripts/test.cmd passes 200/200.

### ADR-057: Grouped i8 prefill attention
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: i8 KV used one full online-softmax pass per (token, head); at long context the grouped decode kernel already splits keys into chunks.
- **Decision**: For i8 chunks of at least 32 tokens where the grouped schedule applies, call `attention_gqa_rows` over the whole chunk (row x kv_head x key chunk, then merge) and grow the state scratch to `prefill_rows`.
- **Consequences**: Interleaved A/B with `--kv i8` on docs/architecture.md: attention -17.93% (5/6), -13.52% (6/6), -13.63% (6/6), combined 17/18; ids identical on SmolLM2-135M and Qwen2-1.5B; scripts/test.cmd passes 200/200.

### ADR-058: Vectorized softmax max and normalize in block attention
- **Date**: 2026-11-30
- **Status**: Accepted
- **Context**: The block softmax used scalar loops for the prefix maximum and final normalization while the exp loop was already AVX2.
- **Decision**: Use `_mm256_max_ps` plus a horizontal reduction for the max, and `_mm256_mul_ps` by the same scalar for normalization.
- **Consequences**: Interleaved A/B on docs/architecture.md with identical ids: attention -7.03% (5/6), -6.86% (6/6), -4.61% (6/6), combined 17/18; scripts/test.cmd passes 200/200.

### ADR-059: Remove the zero-weight branch in the block value pass
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: The value pass branched on every softmax weight equal to zero; exp yields zero only on underflow and adding a zero product is exact.
- **Decision**: Drop the zero-weight continue in attention_block_head_values_avx2.
- **Consequences**: Interleaved A/B on docs/architecture.md with identical ids: attention -0.32% (5/6), -1.13% (6/6), -1.18% (6/6), combined 17/18; scripts/test.cmd passes 200/200.

### ADR-060: Keep the 64-wide QK key in registers across queries
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: The key-major block QK pass reloaded the same 64-wide key row for every query through `dot_avx2`.
- **Decision**: For f32 `head_dim == 64`, load the key into eight YMM registers once per key and use four accumulator chains in `dot_avx2`'s exact order per query.
- **Consequences**: Interleaved A/B on docs/architecture.md with identical ids: attention -12.61% (6/6), -14.81% (6/6), -15.81% (6/6), combined 18/18; scripts/test.cmd passes 200/200.

### ADR-061: Period-1 speculation for the sessions benchmark
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: `bench sessions` decoded one token per forward per session; its seed transcript locks into a period-1 repeat, so the existing verifier could serve multiple tokens per pass.
- **Decision**: After four equal tokens and a d0 argmax check, each session verifies six drafted copies with `verify_draft`, accepts the matching prefix, emits the bonus, and does one correction forward. Rejected KV rows are overwritten.
- **Consequences**: Interleaved A/B: 2 sessions +90.84% (6/6) worktree and +91.13% (6/6) main, 4 sessions +84.87% (4/4), aggregate t/s; transcripts byte-identical to plain greedy; scripts/test.cmd passes 200/200.

### ADR-062: Fused steady state for sessions speculation
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: ADR-061 emitted the bonus after a full sessions accept but then paid one correction forward to get its successor logits.
- **Decision**: Keep a fused state: after a full accept whose bonus continues the period-1 token, leave the bonus KV row unwritten and write it as feed[0] in the next verify. Partial accepts keep the correction forward.
- **Consequences**: Interleaved 2-session A/B aggregate t/s: +32.03% (6/6), +35.73% (6/6), +37.85% (6/6), combined 18/18; transcripts byte-identical; scripts/test.cmd passes 200/200.

### ADR-063: Period-2 sessions speculation
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: The sessions speculator only recognized period-1 locks; Qwen2-1.5B with seed 11 produces a clean period-2 stream (`16 11 16 11 ...`).
- **Decision**: Detect an alternating four-token history, draft the other token, verify six pattern rows, accept the matching prefix, emit the bonus, and take one correction forward (no fused state for period-2). The default period-1 path is unchanged.
- **Consequences**: Seed-11 construction A/B: 24.59 -> 43.21 t/s aggregate (+75.74%, 4/4); transcript byte-identical to plain generate; scripts/test.cmd passes 200/200.

### ADR-064: Continuous period-2 speculation and bonus double-count fix
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: The continuous scheduler's acceptance loop counted the last extra row's prediction (the bonus) as another accepted draft; period-2 transcripts emitted that token twice (11 11).
- **Decision**: Cap acceptance at rows-1 so the last prediction becomes the bonus, and detect/draft alternating period-2 histories with per-slot pattern state.
- **Consequences**: Seed-11 Qwen period-2 A/B: 22.63 -> 46.06 t/s aggregate (+103.56%, 4/4), transcript identical to plain continuous. Period-1 transcript unchanged; its aggregate drops 11.05% because the old count included the duplicated bonus, so the corrected rate is the honest one. scripts/test.cmd passes 200/200.

### ADR-065: Fused steady state for sessions period-2
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: ADR-063 emitted the period-2 bonus but then paid a correction forward for its successor logits.
- **Decision**: After a full period-2 accept whose bonus continues the pattern, leave the bonus KV row unwritten and write it as feed[0] with pattern {bonus, other} in the next verify. Partial accepts keep the correction forward.
- **Consequences**: Seed-11 Qwen A/B: 42.70 -> 63.24 t/s aggregate (+48.10%, 4/4); transcript byte-identical to plain greedy; scripts/test.cmd passes 200/200.

### ADR-066: General-period sessions speculation
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: ADR-063/065 handled period-2 only; Qwen2-1.5B seeds produce clean period-3 and period-4 streams.
- **Decision**: Detect the smallest period 1-4 supported by two cycles, draft that pattern, verify six rows, accept the prefix, emit the bonus, and keep a fused state with the pattern rotated by the accepted count.
- **Consequences**: Seed-25 period-3 A/B: 15.66 -> 34.40 t/s aggregate (+119.67%, 4/4); transcripts match plain generate for period-3 and period-4 seed 10; scripts/test.cmd passes 200/200.

### ADR-067: General-period continuous-batching speculation
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: Continuous speculation recognized period-1/2 only; Qwen seeds produce clean period-3/4 streams.
- **Decision**: Detect the smallest period 1-4 supported by two cycles and index draft rows, acceptance and emission through a per-slot four-entry pattern array.
- **Consequences**: Seed-25 period-3 A/B: 23.66 -> 40.42 t/s aggregate (+70.86%, 4/4), transcript identical to plain continuous; scripts/test.cmd passes 200/200.

### ADR-068: Opt-in integer batch decode for continuous
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: forward_batch is float-only by the recorded continuous-batch LEAK contract, yet decode batching spends about 95% of its wall clock in batch matvec and the integer Q8_K kernels run about twice the float dots.
- **Decision**: Add `Qwen2::set_batch_integer` and expose it only as `bench continuous --kernel kq8`; the default remains `--kernel float` (float-only rows, transcripts unchanged).
- **Consequences**: Seed-25 Qwen A/B: 69.81 -> 102.74 t/s aggregate (+47.17%, 4/4), slots independent at 2/4/8 slots; the integer trade changes near-tie logits (seed-25 first token 16 -> 15), so it stays opt-in. Default run +0.17% with identical transcripts; scripts/test.cmd passes 201 cases.

### ADR-069: Adaptive verifier width for continuous period speculation
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: The continuous verifier used at most six rows per slot, leaving most of the 64-row budget idle and paying the fixed per-pass weight-stream cost on narrow passes; a fixed wide verifier was rejected earlier because a broken lock would pay a wide pass.
- **Decision**: Keep six rows until a slot has two consecutive full accepts, then widen it to the remaining row budget (cap 32); any partial accept resets the width to six. Share the period detector in `detect_period`, which reads only confirmed cycles.
- **Consequences**: Seed-25 p3: +9.79% (2 slots) / +3.70% (4 slots), 4/4; seed-11 p2 +3.40% (4/4); 8 slots +0.85% (3/3); transcripts identical. The fixed 32-row variant measured +13.73%/+4.40%/-0.31% but is unsafe on a broken lock. The detector fix removes an out-of-bounds read; two-cycle evidence measured -2.4%, so three cycles stay. scripts/test.cmd passes 203 cases.

### ADR-070: Adaptive verifier width for the sessions path
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: The sessions decoder verified a fixed six rows per pass; widening is safe because every draft row is checked, and the continuous path already proved the two-full-accept gate.
- **Decision**: Share `verifier_width` / `spec_streak` with the sessions loop; `verify_draft` accepts up to `kVerifierMaxRows` (32) and grows its logits scratch lazily.
- **Consequences**: Seed-11 p2: +12.75% (1 session) / +18.53% (2) / +21.19% (4) / +24.77% (2 sessions x 64), 3/3 each, transcripts identical to plain generate; 5-pair confirmation +17.51%. Seed-25 p3 +6.81% (4/4). Startup memory is unchanged until a wide pass runs (~19 MB per model at 151,936 vocab). scripts/test.cmd passes 204 cases.

### ADR-071: Full batch-row budget for continuous batching
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: forward_batch accepts 128 rows, but the continuous scheduler capped every pass at 64, starving the adaptive verifier at 8 and 16 slots (8 and 4 rows per slot).
- **Decision**: Use the full 128-row budget for admissions, verifier extras and the auto-slots guard; let the continuous width use up to 62 rows per slot while sessions keeps 32.
- **Consequences**: Seed-25 p3 A/B: +2.62% (1 slot, 6/6), +0.64% (4), +0.88% (8, 4/4), +1.60% (16, 5/5), +0.16% (2, 4/5); transcripts identical. Small because batches are dot-bound, but lossless and positive in every shape. scripts/test.cmd passes 204 cases.

### ADR-072: Four-row tile for the FFN down projection
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: The 128-row continuous pass spends 96% of its wall clock in the batch matvec; the down matrix (cols 8960) is L3-resident and wins from a four-row tile, while the gate/up and head matrices lose.
- **Decision**: Add `gemv_dequant_batch_tiled4_avx2` and dispatch it only for `weight.cols >= 4096`; `bench batch --kernel tiled|tiled4` exposes both float kernels.
- **Consequences**: Seed-25 p3 continuous: +0.90% (1 slot), +6.74% (2), +4.27% (4), +5.02% (8), +5.61% (16), all transcript-identical; seed-11 p2 +1.60% at 8 slots. Down matrix isolation: 64 tokens 8.130 -> 5.386 ms. scripts/test.cmd passes 204 cases.

### ADR-073: Three-row four-accumulator tile for wide verifier passes
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: The 128-row budget now produces ~124-row passes, but the narrow shapes still used the row-pair float kernel; the four-row tile regresses them.
- **Decision**: Add a three-row tile with four accumulators per row (bit-identical per row) and dispatch it for `tokens >= 96` on `cols < 4096`; the down matrix keeps the four-row tile.
- **Consequences**: Seed-25 p3 continuous: +2.86% (4 slots), +2.38% (8), +4.23% (16), transcripts identical. The isolated per-shape readings are noisy; the end-to-end A/B decides. scripts/test.cmd passes 204 cases.

### ADR-074: Prefill admissions with exact-hit logits for long prompts
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: With 64-token prompts every admission recomputed 64 prompt rows in the float batch; the shared-prefix table only served strictly longer prompts and nothing populated it.
- **Decision**: Admit prompts >= 16 tokens through the default prefill path (integer Q8_K, as generate does), populate the table on the first admission, and store the final-row logits so an exact prompt hit copies KV rows and returns the stored logits verbatim. Short prompts keep the float co-batched path.
- **Consequences**: 16 slots x 64 tokens: 72.63 -> 93.10 t/s (+28.18%, 4/4), slots independent, continuous ids match generate for the same prompt; prompt 16 +1.67%; prompt 1 +0.78% with identical transcripts. Long-prompt continuous outputs now use generate's prefill arithmetic (near-tie changes vs the float-admission binary are recorded). scripts/test.cmd passes 204 cases.

### ADR-075: Auto slot cap 16 -> 32
- **Date**: 2026-12-01
- **Status**: Accepted
- **Context**: Wave 39 capped `--sequences auto` at 16 slots before the adaptive verifier; at 16 slots the 128-row budget allows at most 8 verifier rows per slot and the ramp passes dominate short-request runs.
- **Decision**: Raise the cap to 32 slots (4 verifier rows per slot at the full budget), keeping the memory quotient as the lower-headroom limiter.
- **Consequences**: 48 requests x 6 tokens auto: 48.4 -> 52.6 t/s mean (+7.6%, 3/3); 64 x 4: +28.6% mean (3/3); transcripts identical to generate. Host noise was severe; only interleaved pairs decided. Fixed-slot sweeps stay deferred.

### ADR-076: Integer batch rows are the bench-continuous default
- **Date**: 2026-12-06
- **Status**: Accepted
- **Context**: forward_batch batch rows defaulted to float (dequantize-then-dot) in bench continuous, with the integer Q8_K batch kernel behind --kernel kq8. The 2026-12-04 TGE-2DKQ8 entry queued an idle-window A/B and set the landing bar at +3% median with a winning sign test, because integer rows change near-tie logits (wave 104 priced a first-token flip on seed-25).
- **Decision**: bench continuous starts with batch_integer on (batch_kq8 = true) and prints "integer batch rows (fidelity trade)"; --kernel float restores exact float rows. The library default stays off (batch_integer_ = false), so the occupancy-invariant float-only contract holds for library callers.
- **Consequences**: 1.5B Q4_K_M, 16 slots x 48 tokens, 12 threads: same-binary flag A/B +108.85% median (8/8, noise gate cleared); two-binary post-flip A/B +122.64% median (6/6, noise gate cleared, firsts identical); sweep +166% to +189% at 2-8 slots and 48-token prompts; Q8_0 neutral. scripts/test.cmd passes 203 cases.
### ADR-077: Q6_K quad dot in the integer batch kernel
- **Date**: 2026-12-06
- **Status**: Accepted
- **Context**: run_x2_band shared Q4_K block decodes across four tokens but Q6_K only across pairs, while Q4_K_M files elevate the head and ffn_down to Q6_K (~42% of matvec compute on Qwen2.5-1.5B). Q6 micro rates ran 12-24% below Q4 at identical shapes.
- **Decision**: Add dot_q6k_q8k_x4 (one shared six-bit decode, per-token op order identical to x2/single) and take quads for both kinds in run_x2_band; grouped and solo entries inherit it through the shared band body. Q6 memcmp coverage extended to tokens {2..9}.
- **Consequences**: Micro: down +8.8%/+13.4%, head +21.3%/+15.7% at 16/64 tokens (Q4 control flat). E2E pooled over two 20-pair runs at 16 slots: median delta +4.48%, 31/40 wins (per-run noise gate not cleared; pooled sign test p~3e-4), firsts identical in all 80 runs, suite 204/204.
### ADR-078: Fused speculative sweep defaults to 12 rows in generate
- **Date**: 2026-12-06
- **Status**: Accepted
- **Context**: generate's fused speculative steady state (locked repetition) was frozen at a 6-row sweep while bench sessions/continuous widen adaptively to 32/62 under integer verify (wave 129: wide passes are not wasted work under integer rows). Fixed-12 had been killed in sessions vs adaptive-32, but generate's alternative to 12 was 6, never retested.
- **Decision**: Parameterize the fused branch with --fused-width (default 12; baseline lock-entry stays at 6; draft.hpp caps raised 6 -> 31). Non-locked prompts never enter the fused branch and are unaffected.
- **Consequences**: 0.5B locked repetition: +18.59% median decode (12/12 pairs, noise gate cleared, ids prefix-identical, steps 43 -> 23 at identical verifier rows). Llama-3B confirm: +1.68% median (5/6), no regression. Suite 204/204.
### ADR-079: Fused speculative sweep defaults to 16 rows
- **Date**: 2026-12-06
- **Status**: Accepted (supersedes the width in ADR-078)
- **Context**: Wave 133 landed fused width 12 (+18.59% on 0.5B locked). Width 16 vs 12 retested on the same workload.
- **Decision**: Default --fused-width to 16 (baseline lock-entry stays 6; flag restores narrower sweeps).
- **Consequences**: Two independent 12-pair runs: medians +10.97% (10/12, gate failed on a machine-state transition pair) and +10.55% (12/12, gate cleared); ids prefix-identical in all 48 runs. Pooled 22/24 wins.
### ADR-080: Fused speculative sweep defaults to 24 rows
- **Date**: 2026-12-06
- **Status**: Accepted (supersedes the width in ADR-079)
- **Context**: Wave 134 landed width 16 (pooled +10.7% over 12). Width 24 vs 16 retested on the same locked workload.
- **Decision**: Default --fused-width to 24 (baseline lock-entry stays 6; flag restores narrower sweeps).
- **Consequences**: Two 12-pair runs: +4.26% (9/12) and +7.53% (12/12), neither clearing the max-deviation gate alone; pooled median +6.72%, 21/24 wins, ids prefix-identical in all 48 runs. Width curve diminishing: +18.59% (6->12), +10.7% (12->16), +6.72% (16->24) pooled.






### ADR-081: kq8d down scope defaults on in generate
- **Date**: 2026-12-06
- **Status**: Accepted
- **Context**: kq8d integer decode scopes were all opt-in. Wave 142 repriced head,down at +19% plain decode but KL 7.1e-3/top-1 93.2% (not flippable); wave 143 showed head alone carries nearly all of that KL (6.285e-3). Down alone was untested in the current kernel era.
- **Decision**: Default the down scope on in generate only (library set_kq8d stays off; fidelity command unchanged; --kq8d off/head/attn select explicitly).
- **Consequences**: Plain greedy decode +11.85% median (12/12, gate cleared) on 1.5B Q4_K_M, +12.26% median on 3B (4/6, state-swing window); fidelity KL 6.393e-04, top-1 1005/1023 (98.2%) - better than the accepted kq8-prefill default price (1.568e-3 / 97.6%). Greedy streams diverge from float at near-ties (first flip ~token 8 on the pricing prompt); teacher-forced top-1 is the priced metric, per precedent.
### ADR-082: Sampled speculation auto-enables for temperature <= 0.7 on repetitive prompts
- **Date**: 2026-12-06
- **Status**: Accepted
- **Context**: Auto-speculation was greedy-only (temperature <= 0 gate), leaving low-temperature sampling - the common code-generation regime - on the plain path. Sampled speculation is distribution-exact by construction, so the only question was economics vs temperature.
- **Decision**: Widen the auto-spec condition to temperature <= 0.7 under the existing repeated-n-gram anchor; explicit --speculative still forces any temperature, --no-speculative opts out.
- **Consequences**: Paired A/Bs: temp 0.3 locked +78.3% (8/8, gate cleared), temp 0.7 locked +19.58% (5/6), temp 0.8 locked -6.44% (0/6, gate cleared negative - hence the 0.7 gate), temp 0.4 varied prose +4.81% (5/6). Suite 204/204.



### ADR-083: --warm-pages sequential cache warming at load (opt-in)
- **Date**: 2026-12-06
- **Status**: Accepted
- **Context**: First request after idle pays a page-cache cliff on this host (prefill 48-56 s demand-faulted vs ~7 s warm; wave 119). Wave 150's parallel page-fault storm at load measured -195% total cold wall (rejected); single-stream sequential warming was the remaining variant.
- **Decision**: Add warm_sequential to gguf::File::open / Qwen2::load warm_pages (default off everywhere) and a generate --warm-pages flag. No default change: warm-cache cost is ~2 s/load.
- **Consequences**: True-cold A/B (14 GiB eviction protocol): median total wall 54.5 s -> 36.7 s (-32.54%, 4/4 pairs); ids bit-identical. Warm invocations pay ~2 s if the flag is passed - documented opt-in for cold-start-sensitive deployments.

### ADR-084: kq8d gate scope defaults on in generate
- **Date**: 2026-12-11
- **Status**: Accepted
- **Context**: Single-row decode gate/up never took the integer kq8d row kernel (only head/down/attn scopes existed), despite gate/up being ~42% of the decode profile. Wave 166 priced the new scopes: ffn (gate+up) +15.39% plain decode but KL 2.894e-03 subset / worst 0.461; up-only KL 1.568e-03 subset; gate-only full-corpus KL 8.284e-04 / top-1 1004/1023 vs down-only 6.393e-04 / 1005/1023 (wave 144) - silu dampens gate-branch error.
- **Decision**: Default the gate scope on in generate alongside down (library set_kq8d and fidelity stay off unless asked; --kq8d off/down restores float gate). ffn and up stay opt-in at their wave-166 prices.
- **Consequences**: Plain greedy decode +5.94% median (12/12, gate cleared) on Qwen2.5-1.5B Q4_K_M and +5.82% (6/6, gate cleared, ids identical) on Llama-3.2-3B Q4_K_M over the down-only default; no-flag ids byte-identical to explicit down,gate. scripts/test.cmd passed (204/204).

### ADR-085: Generate --kv auto defaults on, keyed on prompt length
- **Date**: 2026-12-11
- **Status**: Accepted
- **Context**: --kv auto keyed on allocated context (4096 default), selecting f16 even for 4-token prompts where conversion can lose (2026-11-21 entry), so f16 stayed opt-in despite quiet-box decode batches +2.0%/+7.8% at 2048 ctx (35W/13L combined) at KL 1.658e-6. Wave 168 cells on 0.5B Q4_K_M: f16 decode +1.93% @531 tok (6/6), +1.56% @1059 (6/8), +3.79% @2115 (7/8, noise gate not cleared under memory pressure; direction corroborated by the quiet batches and wave 167 f16 arm +5.7%).
- **Decision**: Generate defaults to --kv auto resolved on actual prompt length (ids exact; text estimated at ~4 chars/token; threshold >1024 tokens; F16C-guarded f32 fallback). Explicit --kv f32|f16|i8 unchanged; fidelity/sessions/continuous keep requested/context-keyed defaults.
- **Consequences**: Long-prompt decode takes the f16 margin automatically; short prompts stay on the f32 path. Fidelity subset (0.5B Q4_K_M): KL 3.033e-06, top-1 255/255 - ~200x below the wave-144 down-scope price. Free-running ids can flip at near-ties (token 6 at 2115 tok), per wave-144 doctrine. scripts/test.cmd passed (204/204).

### ADR-086: Bench sessions adopts generate kq8d defaults (down+gate)
- **Date**: 2026-12-11
- **Status**: Accepted
- **Context**: bench sessions never called set_kq8d, so its single-row decode ran the float fused path while generate ships integer down+gate (waves 144/166) - the bench measured a configuration no product path uses and under-reported concurrent throughput by the down+gate margin.
- **Decision**: command_sessions_bench sets down+gate per session model, mirroring generate defaults exactly. Library (set_kq8d) and fidelity defaults stay off; explicit generate scopes unchanged.
- **Consequences**: Interleaved A/B on 1.5B Q4_K_M (--tokens 64, --threads 6): 2 sessions aggregate +16.22% median (8/8, noise gate cleared), 4 sessions +18.82% (6/6, gate cleared); session independence held in every run. Fidelity price is waves 144/166 evidence (KL 8.284e-04 full corpus for down+gate). scripts/test.cmd passed (204/204).



### ADR-087: kq8d decode uses per-32 activation scales; the up scope defaults on
- **Date**: 2026-12-11
- **Status**: Accepted
- **Context**: The kq8d single-row decode kernel quantized activations per 256 values while the K-quant weights carry 6-bit per-32 scales. The per-32 layout was measured report-only on 2026-11-11 (ffn,down 6.015e-4 / 392/399, ~1.25x) but never integrated. The FFN up projection could not default on under per-256 (up/ffn KL 1.568e-03/2.894e-03 subset, under the 97.6% class bar).
- **Decision**: Add Q8K32Block, quantize_row_q8k32, dot_q4k_q8k32 and dot_q6k_q8k32; the single-row and grouped-row kq8d entries use per-32 for Q4_K and Q6_K. Generate defaults to down+gate+up (= down+ffn); the head stays float. Batch/prefill keep per-256 Q8_K.
- **Consequences**: On 1.5B Q4_K_M, ffn,down prices at KL 2.897e-04 / 392/399 (98.25%) and 2.474e-04 / 1006/1023 (98.34%) at the full corpus (wave-166 down,gate: 8.284e-04 / 1004/1023), passing the class bar. Same-binary decode is +4.20% median (6/8; the noise gate did not clear under host load, and the wave-166 up direction +6.8% corroborates). Per-32 improves Q6_K shapes (-7.2% on the head shape) and costs +14.6% on the narrow Q4_K gate/up shape. The head tier still fails (388/399), so head stays opt-in; per-16 Q6_K activation scales are the queued fix. Suite 204/204.

### ADR-088: kq8d Q6_K uses per-16 activation scales; the head scope defaults on
- **Date**: 2026-12-12
- **Status**: Accepted
- **Context**: Q6_K weights carry one 6-bit scale per 16 values, while wave 170's activation layout scaled per 32. That mismatch left `head,ffn,down` at 388/399 (387/398 on the pre-edit run here; both 97.24%, KL 1.310e-03) - two flips short of the 97.6% class bar - so the 308 MiB LM-head projection stayed float although its matvec is 3.3-3.6x faster.
- **Decision**: Add `Q8K16Block`, `quantize_row_q8k16` and `dot_q6k_q8k16`; the single-row and grouped-row kq8d entries quantize Q6_K per 16. Q4_K keeps wave-170 per-32 and batch/prefill keep per-256. The unused per-32 Q6_K dot and its sums are removed. Generate defaults to head+down+gate+up; `--kq8d` retains the previous scopes.
- **Consequences**: On 1.5B Q4_K_M, `head,ffn,down` prices at KL 7.761e-04 / 390/398 (97.99%) and 7.318e-04 / 999/1022 (97.75%) full corpus, clearing the class bar; 0.5B Q4_K_M prices 1.391e-04 / 393/398 (98.74%). The default `ffn,down` tier does not regress: KL 2.109e-04 / 1006/1022 (98.43%) against wave 170's 2.474e-04 / 1006/1023. Same-binary decode is +6.49% median (9/12) with 12/12 identical transcripts; the noise gate did not clear because two base samples stalled on host load (18.11 and 13.68 t/s against a 33-37 t/s field). The head shape runs 1.4-1.8x faster in isolation (the float arm varies with host load). Shipped default ids equal explicit `--kq8d head,ffn,down`. Suite 204/204.

### ADR-089: the attn scope passes fidelity under the per-16 head but stays opt-in (+1.77%)
- **Date**: 2026-12-12
- **Status**: Accepted
- **Context**: Wave 145 killed the kq8d full stack at 2,399 positions (top-1 97.33%) and the README recorded `attn` as non-additive. Wave 171's per-16 Q6_K head cut the head error, so the stack was re-priced on the current tree.
- **Decision**: Keep `attn` opt-in. Fidelity now passes stacked on the default: `head,ffn,down,attn` on 1.5B Q4_K_M is 392/398 (KL 8.604e-04) at 398, 1175/1198 (KL 8.384e-04) at 1,198, and 2352/2398 (98.08%, KL 8.467e-04) at 2,398. The 0.5B result is unchanged (393/398) because its attention tensors are not Q4_K/Q6_K. Generate keeps the wave-171 defaults (head+down+gate+up).
- **Consequences**: The full stack is now fidelity-safe and available with `--kq8d attn`, but its clean same-binary decode gain is +1.77% median (9/12, 12/12 identical transcripts) - below the +3% default bar - so `attn` stays opt-in. A 12-pair run under host load showed +16.83%; a same-code control on the same box was -1.04%, so the loaded figure is discarded. The README's "three-scope stack fails the top-1 bar" claim is corrected. Suite 204/204.

### ADR-090: bench sessions keeps down+gate; the kq8d head crashes concurrent multi-row speculation
- **Date**: 2026-12-12
- **Status**: Accepted
- **Context**: Wave 173 tried to align bench sessions with the shipped generate defaults (head+down+gate+up). With the head scope on, two 6-thread sessions at 64 tokens crashed with exit 0xC0000374 (STATUS_HEAP_CORRUPTION). Stress: the wave-169 base ran 0/25 at 64 tokens and 0/12 at 192 tokens with verify-max 32; head-only failed 3 times in 24 runs at 2x64x6 (0/15 with one session, 0/15 at verify-max 1); an up-only build (down+gate+up) also failed 1/20. A read-only review confirmed the verifier path never calls the kq8d head (verify_draft_logits goes through batch_matvec) and the row entry's hoisted thread_local pointer is join-safe. The head changes the greedy token stream: for seed 128 it diverges at the 11th token (69077 vs 36278). The fault is in the sessions bench's fused multi-row speculation path when a particular token sequence is accepted, not in the per-16 layout or the row kernel; extra kq8d scopes only steer the stream into it. One session or verify-max 1 is clean; two concurrent sessions at verify-max 32 is the exposure.
- **Decision**: Keep bench sessions at the wave-169 down+gate scopes. Do not enable the kq8d head or up scopes there until the concurrency bug is localized and fixed.
- **Consequences**: Concurrent-session throughput stays at the wave-169 level; the single-session generate path keeps the head+up defaults. The repro matrix is in reports/w173-sessions-crash.txt. No debugger or ASan runtime is available in the toolchain, so the exact write is not localized. Suite 204/204.
- **Amendment**: Superseded by ADR-091 (wave 174). The kq8d row scratch is call-local; the sessions crash is gone and sessions mirrors generate (+8.20%).

### ADR-091: kq8d row scratch is call-local; sessions mirrors generate (+8.20% aggregate)
- **Date**: 2026-12-12
- **Status**: Accepted
- **Context**: Wave 173 recorded exit 0xC0000374 (heap corruption) in bench sessions with four 1.5B models. Wave 174 isolation at 4x6x64: the down+gate TLS build failed 5/20 and 6/20 in separate runs; all-kq8d-off was 0/20; down-only 2/20; gate-only 2/20; worker-owned per-band quantization 0/20 but -2.84%; a plain call-local heap scratch was 0/68 and +0.52% (5/8). The row kernel reused a thread_local activation buffer and passed its pointer to pool workers; that reuse/lifetime was the corrupting factor.
- **Decision**: Replace the reused thread_local scratch in `gemv_dequant_kq8_row_avx2` and the grouped row entry with a plain call-local `std::vector`; `parallel_for` joins before returning, so the buffer outlives every worker read. The batch/prefill entries keep their existing scratch pending a separate audit. With the crash gone, bench sessions mirrors the shipped generate scopes (head+down+gate+up).
- **Consequences**: 4x6 and 2x6 sessions stress 0/20 each (fixed base 0/20); sessions aggregate 48.67 -> 52.48 t/s (+8.20%, 8/8, max pair deviation 3.17, noise gate cleared), states independent, generate ids identical, suite 204/204. ADR-090 is superseded.

### ADR-092: generate arms greedy speculation on a periodic output
- **Date**: 2026-12-12
- **Status**: Accepted
- **Context**: Automatic speculation armed only on repeated prompt n-grams, so a non-repetitive prompt whose continuation locked into a short cycle got no speculation even though the verifier drafts from generated history. `Repeat the word yes forever:` (no repeated 4-gram in the prompt) produces ` Yes.` forever.
- **Decision**: When the prompt gate did not arm and the request is greedy, Auto attention, GPU-off and no sparse, scan the generated tokens from nine tokens on; if three cycles are confirmed and the next-token argmax equals the period's next token, set `speculative`/`speculate` for the rest of the run. `--no-speculative` still disables it. Also, when the locked-period draft's first token misses, fall back to `prompt_lookup_draft` instead of suppressing it - the two drafters can disagree on phase.
- **Consequences**: The periodic workload goes 43.79 -> 144.31 t/s (3.30x) with ids identical; an interleaved 8-pair A/B measured +327% median (8/8 ids identical; host-load variance failed the strict noise gate). A non-periodic prose control is flat (30.67 -> 31.86 t/s, 3/4, no arming), and a prompt-gated workload still arms and improves. Suite 204/204.
- **Amendment**: Extended by ADR-093 (wave 176): generate's detector covers 1-32 cycles and drafts along the detected cycle.

### ADR-093: generate arms on longer output cycles and drafts along the cycle
- **Date**: 2026-12-12
- **Status**: Accepted
- **Context**: ADR-092's detector capped at four tokens, so a seven-token refrain still got no speculation even though `prompt_lookup` drafts from a repeated 4-gram. The arm simply never happened.
- **Decision**: Add `detect_period_up_to` (1..32 confirmed cycles) for generate's output arming; the sessions/continuous loops keep the 1-4 detector and their four-entry pattern arrays. When the armed period is greater than two, draft the next six tokens directly along the detected cycle before the locked/lookup drafters; a first-token miss falls through to the existing lookup fallback.
- **Consequences**: The 7-token `Dragon` refrain goes 34.41 -> 56.02 t/s (1.63x) in a paired run; the interleaved A/B is 12.86 -> 18.11 t/s, +41.37% median, 8/8 wins, max deviation 1.62 (noise gate cleared), ids identical. The 1-2 cycle workload stays +147.7% (2/2, gate cleared); the non-periodic prose control is -0.13% (3/6, no arming). Suite 204/204.
- **Amendment**: Extended by ADR-094 (wave 177): the fused steady state also drafts along the detected cycle.

### ADR-094: the fused speculative steady state drafts along the detected cycle
- **Date**: 2026-12-12
- **Status**: Accepted
- **Context**: Wave 176's cycle drafter served only the non-fused six-row path. After the first full accept the fused steady state fell back to the 4-gram lookup, so a long refrain could not chain at the full fused width.
- **Decision**: When `auto_output_period` is known, fill the `fused_width - 1` fused draft slots along the cycle (`generated[n - period + i % period]`) instead of calling the lookup drafter; the lookup remains the fallback when no cycle is known. The verifier still decides every row.
- **Consequences**: Dragon (7-cycle) A/B 35.8 -> 55.16 t/s, +53.55% median, 8/8 wins, ids identical (host-load variance failed the strict gate; max deviation 25.21). The 1-2 cycle workload goes 36.59 -> 113.82 t/s, +211.08% (2/2, gate cleared), ids identical. The non-periodic prose control is +1.14% (3/4, no arming). Suite 204/204.
