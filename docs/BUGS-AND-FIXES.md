# Bugs Found and Fixed

This document tracks every bug discovered, investigated, and fixed in modelai-llama.cpp — both in our compaction code and in upstream llama.cpp.

We believe transparency about bugs is a quality signal, not a weakness. Every entry says what went wrong and what was done about it. The ones since 2026-12-24 also name the test.

**Total: 124 entries: 50 Critical/Major and 26 Minor/Infra up to 2026-12-23, and 48 of every severity since then.**

---

## Critical and Major Bugs

### Post-Compaction Crash on Stale Prompt Cache

| Field | Value |
|-------|-------|
| **Severity** | Critical (crash) |
| **Status** | Fixed |
| **Affected** | All models after `reclaim_live_kv()` when slot reuses prompt cache |
| **Commit** | `4b6af8b02` |

**What happened:** After `compacted_prefix_reclaim_live_kv()` removed live KV positions, the slot's `prompt.tokens` still held old positions. On the next request, `update_slots()` found a matching BOS prefix, set `n_past > 0`, but `pos_min` was `-1` because the KV positions no longer existed. Crash.

**Fix:** Clear `slot->prompt.tokens` after reclaim so the slot treats the next request as a fresh prompt.

**Later:** Post-Compaction Amnesia (below) keeps the token record again, and the sequence's position range includes the compacted prefix (F-M-01), so `pos_min` is no longer -1 after a reclaim.

---

### BUG-I01: Nonuniform Pipeline Catastrophic Quality Loss at 8K

| Field | Value |
|-------|-------|
| **Severity** | Critical |
| **Status** | Fixed |
| **Affected** | DeepSeek-R1-14B at 8K, potentially all models at large context |
| **Commit** | `3d5132b1` |

**What happened:** The nonuniform pipeline allocates per-head KV budgets based on attention entropy. When per-head selections are highly disjoint, the union of selections exceeds the target count. After truncation, >50% of heads lost ALL selected tokens, producing beta = -infinity and V = zeros. Logit cosine dropped to 0.211 (near-random).

**Fix:** After union truncation, if >50% of heads are fully masked, fall back to the `select` pipeline with a warning.

---

### Nonuniform NaN Propagation After Union Truncation

| Field | Value |
|-------|-------|
| **Severity** | Critical |
| **Status** | Fixed |
| **Affected** | All models using nonuniform pipeline when heads lose all positions |
| **Commit** | `df895bed7` |

**What happened:** When union truncation dropped all of a head's selected positions, `-inf` beta flowed into `fit_values()`, producing NaN in V output. NaN propagated through subsequent attention computation.

**Fix:** All-masked heads now get zero V instead of `-inf` beta flowing into the fitting stage.

---

### Q/K Norm Mismatch in Self-Study Solver

| Field | Value |
|-------|-------|
| **Severity** | Critical |
| **Status** | Fixed |
| **Affected** | All models using self-study or prefill-Q pipelines |
| **Commit** | `bcced551` |

**What happened:** Query norms (~16) were ~1.8x smaller than key norms (~28) due to different learned scales. Without normalization, the attention softmax peaked incorrectly, NNLS produced extreme beta weights (~356), and cosine similarity was 0.710.

**Fix:** Per-head Q normalization — scale Q by `k_norm / q_norm`. After fix: cosine 0.988–0.995, beta norm down 40%, fit residual down 63–78%.

---

### Prefill-Q seq_rm Range Calculation

| Field | Value |
|-------|-------|
| **Severity** | Critical |
| **Status** | Fixed |
| **Affected** | All models using prefill-Q pipeline when `p0 > 0` |
| **Commit** | `909b6055d` |

**What happened:** `seq_rm()` was called with range `(p0, n_tokens)` instead of `(p0, p0 + n_tokens)`, clearing wrong KV positions when the starting position wasn't zero.

**Fix:** Correct range to `(p0, p0 + n_tokens)`.

---

### BUG-I02: Compacted Decode 3.4x Slower Than Baseline at 32K

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed |
| **Affected** | All models using compacted prefix at 32K+ |
| **Commit** | `3d5132b1` (B5 fix) |

**What happened:** The compacted prefix `set_input_*` functions used host pointer swap (`dst->data = staging_buffer`) which forced ggml to treat tensors as host-backed. When concatenated with GPU-backed live KV tensors, this caused 80+ Metal GPU↔CPU sync stalls per decode batch. Decode throughput dropped from 6.8 to 2.0 tok/s at 32K.

**Fix:** Added `ggml_backend_tensor_set()` upload after host-side materialization in all three `set_input_compacted_prefix_k/v/kq_b` functions. Tensors now route to Metal/CUDA/CPU automatically.

**Later:** This upload ran for every ubatch, which was slow itself: see "Every Token After a Compaction Copied All Compacted Tokens" below. Since then the tensors stay on the device.

---

### BUG-M01: Self-Study Q-Capture Memory Exceeds 16 GB

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed |
| **Affected** | All models with self-study pipeline (Qwen3-14B: 4.9 GB at default config) |
| **Commit** | `8639040b7` |

**What happened:** During self-study Q-capture, all layers capture Q simultaneously during each decode step. With default config (n_generate=2000, n_rounds=3), Qwen3-14B projected 4.9 GB for Q alone, pushing total system memory to 16.4 GB — exceeding the 16 GB target.

**Fix:** Added `max_q_capture_mb` config (default 1 GB). Before generation, the pipeline computes projected allocation and auto-reduces `n_generate` or `n_rounds` to stay within budget. Total drops from 16.4 GB to 12.5 GB.

---

### Post-Compaction Amnesia

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed |
| **Affected** | All models when using `/compact` with `reclaim:true` |
| **Commit** | `e312c450` |

**What happened:** After `/compact` with `reclaim:true`, the server cleared `slot->prompt.tokens`, causing the next `/completion` request to find 0 prefix match and re-evaluate from scratch — as if the conversation history was lost.

**Fix:** Preserve the token record so prefix matching recognizes the compacted context. Also fixed KV stats (`/props`, `/compact` response) to include compacted prefix tokens in `active_n_kv` counts.

---

### seq_cp Not Copying is_imrope Flag

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed |
| **Affected** | IMROPE models (Qwen3.5, Qwen3.5-MOE) after sequence copy |
| **Commit** | `b44d4cd1e` |

**What happened:** `seq_cp()` did not copy `is_imrope` from source to destination. After seq_cp on IMROPE models, the copied sequence had `is_imrope=false`, causing `can_execute()` to silently reject `is_pos_2d()` batches. Compacted execution silently stopped working.

**Fix:** Copy `is_imrope` flag in `seq_cp()`. Also fixed `clear()` to reset `is_imrope` to false.

---

### is_imrope Not Serialized in State Save/Restore

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed |
| **Affected** | IMROPE models after save+restore cycle |
| **Commit** | `d3a5759ab` |

**What happened:** `state_write`/`state_read` did not include the `is_imrope` flag. After a save+restore cycle, IMROPE sequences lost their flag, causing `can_execute()` to reject batches.

**Fix:** Bump state version to 2. Serialize `is_imrope` as `uint8_t` between execution flag and positions array.

---

### Solver Bugs Per arXiv:2602.16284 Review

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed |
| **Affected** | All models using solver/on-policy pipelines |
| **Commit** | `3572cde30` |

**What happened:** Three bugs found by auditing against the reference paper:
1. **Max-shift inconsistency:** Full-key and compact-key exp-scores used different per-query shifts, distorting the NNLS optimization objective.
2. **Beta lower bound too low:** `1e-12` vs paper's `e^{-3}` (0.05). Near-zero weights destabilize value fitting (Appendix C.2).
3. (Third fix in same commit — solver stabilization.)

**Fix:** Unified shift computation, raised beta floor to paper's value.

**Later:** The V2 solver returned to the reference implementation's NNLS floor (`1e-12`). With it, the V fit can exceed what an F16 cache holds; see "Fitted V Beyond the Cache Type's Range Produced NaN Logits".

---

### Nonuniform Budget Infeasibility at Extreme Ratios

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed |
| **Affected** | Small models at high compression (e.g., stories15M at 8x with 36 KV heads) |
| **Commit** | `294a03b6c` |

**What happened:** When `min_per_head * n_heads > total_budget`, the nonuniform pipeline couldn't allocate any valid budget.

**Fix:** Auto-reduce `min_per_head` to `max(1, budget/n_heads)` when the constraint is infeasible.

**Later:** `ae691cb20` (GAP-K) replaced the reduction with a refusal below 2 tokens per KV head; the warning names the largest ratio it accepts.

---

### Biased K Norm Sampling in Chunked Self-Study

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed |
| **Affected** | All models using chunked self-study pipeline |
| **Commit** | `07fae7f4d` |

**What happened:** K norm estimation used only the first 256 positions. BOS/system-prompt tokens have systematically different K norms than document body, biasing Q normalization for later chunks.

**Fix:** Uniform strided sampling across the full prefix.

---

### Infinite Loop in Nonuniform Under-Allocation

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed |
| **Affected** | All models using nonuniform pipeline when all heads are at max budget |
| **Commit** | `909b6055d` |

**What happened:** When all heads were at `max_budget`, the allocation loop kept incrementing past the cap without terminating.

**Fix:** Break when all heads are at max.

---

### Stale Residual in Iterative Quality Gate

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed |
| **Affected** | All models using iterative on-policy pipeline |
| **Commit** | `b7bfe9d0e` |

**What happened:** When the quality gate triggered on regression, stats reported the previous iteration's residual while the current (worse) result was already committed. API clients overestimated compaction quality.

**Fix:** Update `r_prev = r_cur` unconditionally before the quality gate check.

---

### F16 Mask Cast Guard for Non-Flash Models

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed |
| **Affected** | ALiBi models using compacted prefix with non-flash attention |
| **Commit** | `52b8871e0` |

**What happened:** The per-layer F16 mask cast fired whenever `zero_beta && flash_attn`, even when the model had a non-nullptr `kq_b` (ALiBi). Passed F16 mask to standard attention unnecessarily.

**Fix:** Add `kq_b_combined == nullptr` guard.

---

### Ablation Flags Dead Code

| Field | Value |
|-------|-------|
| **Severity** | Major (testing infrastructure) |
| **Status** | Fixed |
| **Affected** | Benchmark tooling — `--no-beta` and `--no-cv` flags |
| **Commit** | `da87e6397` |

**What happened:** `--no-cv` was parsed but the env var was never checked (dead code). `--no-beta` was conflated with eviction, routing to `select` instead of the solver pipeline.

**Fix:** Added `skip_beta_fit()` (via `LLAMA_COMPACT_NO_BETA=1`) to all 5 solver paths.

---

### CI Billing Drain from Inherited Workflows

| Field | Value |
|-------|-------|
| **Severity** | Major (operational) |
| **Status** | Fixed |
| **Commits** | `6d8688f06`, `4e618aac9` |

**What happened:** Forking llama.cpp inherited 21+ GitHub Actions workflows. These ran on every push, consuming CI minutes and attempting to queue on self-hosted runners that don't exist in the fork. A second wave of 14 more workflows arrived when upstream split `build.yml` into per-platform files.

**Fix:** Renamed all inherited workflows to `.disabled`. Only `modelai-ci`, `modelai-server-smoke`, and `modelai-perf-smoke` remain active.

---

### BUG-U05: Qwen3.5 Required-Tool Parser Failed on Text Before `<tool_call>`

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed upstream on 2026-05-04 ([#22654](https://github.com/ggml-org/llama.cpp/pull/22654)) in the same way as in the fork (issue [#20260](https://github.com/ggml-org/llama.cpp/issues/20260)) |
| **Affected** | `peg-native` required-tool flows on Qwen3.5 thinking/tool-calling turns |
| **Commit** | `edba5ae49` |

**What happened:** The post-generation PEG parser required the full assistant output to begin at `<tool_call>`. Qwen3.5 often emits a short natural-language bridge sentence between reasoning text and the first tool call, so the parser rejected an otherwise valid tool call and returned HTTP 500.

**Fix:** Required-tool PEG parsers now allow a short text transition before the first tool call instead of hard-failing on any pre-tool content. Regression coverage was added in `tests/test-chat.cpp`.

---

### BUG-U06: Gemma 4 Tool Arrays Could Collapse Into Stringified JSON

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed locally. Upstream had fixed its issue [#21384](https://github.com/ggml-org/llama.cpp/issues/21384) before ([#21418](https://github.com/ggml-org/llama.cpp/pull/21418), 2026-04-04). What is left, and fixed here: a model that writes the list or the object itself as quoted text |
| **Affected** | Gemma 4 PEG tool calling when schema-declared arrays/objects contain `{` or `}` in string values |
| **Commit** | `edba5ae49` |

**What happened:** Completed PEG parses preserved some schema-declared array/object arguments as JSON-encoded strings when the values themselves contained braces. Strict clients then saw a type mismatch between the tool schema and the returned arguments.

**Fix:** Completed PEG parses now coerce stringified JSON back into schema-declared arrays and objects, with a guard that avoids rewriting union types that still legitimately allow `string`.

**2026-12-25:** the coercion of the complete message only broke streaming (`Invalid diff`). It now runs on every parse, see "A Streamed Tool Call With a Stringified Argument Ended With `Invalid diff`" below.

---

### BUG-U07: Qwen3.5 Long-Input Tokenization Could Stack-Overflow

| Field | Value |
|-------|-------|
| **Severity** | Critical (crash) |
| **Status** | Fixed upstream 2026-05-14 ([#21919](https://github.com/ggml-org/llama.cpp/issues/21919)); the local splitter was dropped in `7443c3856`, the regression test stays |
| **Affected** | Long tokenization requests on all `LLAMA_VOCAB_PRE_TYPE_QWEN35` tokenizers |
| **Commit** | `edba5ae49` |

**What happened:** The Qwen3.5 combining-mark split regex missed the custom unicode splitter and fell through to the `std::regex` backtracking path. Sufficiently long inputs could recurse deeply enough to overflow the stack and crash the process.

**Fix:** Added a custom splitter path for the Qwen3.5 combining-mark regex in `src/unicode.cpp` and a regression test in `tests/test-unicode-split.cpp`.

---

### BUG-U08: Short Hybrid / SWA Sessions Forced Full Prompt Re-Processing

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed upstream on 2026-05-25 ([#22929](https://github.com/ggml-org/llama.cpp/pull/22929)), which replaced the fork's fix (issues [#21831](https://github.com/ggml-org/llama.cpp/issues/21831), [#21903](https://github.com/ggml-org/llama.cpp/issues/21903)) |
| **Affected** | `llama-server` follow-up turns on short hybrid/SWA/recurrent sessions, including tool loops |
| **Commit** | `edba5ae49` |

**What happened:** Server checkpoint creation depended on hard `64`-token thresholds. Short prompts on hybrid/SWA models often failed to retain any reusable checkpoint, so the next turn forced full prompt re-processing and the model appeared to forget the prior turn.

**Fix:** The fork replaced the hard `64`-token cutoff in `edba5ae49`; upstream removed it on 2026-05-25, and its checkpoint code has been in use since the sync of that day (`63ff93d8f`). The fork's helper then only ran in its own unit test, so the 2026-12-24 sync dropped both. `test_short_session_on_a_hybrid_model` checks the server itself: with prompts of 18 and 40 tokens the next turn reuses all but the last 4.

---

### BUG-U09: Metal Flash Attention Rejected Practical Mixed Quantized K/V

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed locally (upstream issue [#21450](https://github.com/ggml-org/llama.cpp/issues/21450), closed without a fix) |
| **Affected** | Apple Metal `FLASH_ATTN_EXT` with practical mixed K/V layouts such as `K=q8_0`, `V=q4_0` |
| **Commit** | `d9fa2c6ff` |

**What happened:** Metal Flash Attention support gating, pipeline lookup, and kernel instantiation all assumed K and V had the same type. Practical mixed-cache layouts like `q8_0/q4_0` were rejected even on the FA path.

**Fix:** Added explicit mixed-type support for `q8_0` paired with `q4_0`, `q4_1`, `q5_0`, and `q5_1` on the Metal FA path, plus runtime validation and a new `test-metal-flash-attn-types` regression. The non-Flash-Attention fallback path is still unsupported.

---

### BUG-U10: Qwen3.5 / OpenClaw Could Fail on Repeated XML Tool Calls

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Fixed locally. Upstream reads several calls since 2026-04-22 ([#22217](https://github.com/ggml-org/llama.cpp/pull/22217)). The fork also accepts them when the request has `parallel_tool_calls: false` |
| **Affected** | `peg-native` tagged XML tool-calling on Qwen3.5 / OpenClaw-style turns with multiple `<tool_call>` blocks |
| **Commit** | `14600dfbe` |

**What happened:** Qwen3.5 can emit multiple tagged XML tool calls in one assistant turn even when `parallel_tool_calls` was not explicitly enabled. The tagged PEG parser only accepted a single `<tool_call>...</tool_call>` block in that mode, and the partial parse path could backtrack far enough to "forget" the first completed call while the second one was still streaming. In practice this showed up as OpenClaw parse failures or `Invalid diff: now finding less tool calls!`.

**Fix:** The tagged XML PEG parser now tolerates repeated `<tool_call>` blocks during parse, and partial parse recovery reparses the longest matched prefix so streaming tool-call diffs remain monotonic. Regression coverage was added in `tests/test-chat.cpp` using the exact OpenClaw-style `exec(command)` shape.

---

### Compacted-Prefix Beta Applied Before the Softmax Scale

| Field | Value |
|-------|-------|
| **Severity** | Major (wrong results) |
| **Status** | Fixed |
| **Affected** | Every compaction with non-zero beta (solver, omp, nonuniform, chunked, on-policy, self-study) |
| **Commit** | `c11cfd786`, then `2d3da676e` |

**What happened:** The solver fits beta as a logit added after the softmax scale: `kq_scale * (q . k) + beta` (`llama_kv_compact_fit_beta`, `llama_kv_compact_fit_values`). The graph added `kq_b` to `q . k` before `ggml_soft_max_ext` applied `kq_scale`, so the runtime used `kq_scale * beta` (beta / sqrt(d), about 1/11 of it for d = 128) with a V fitted for the full beta.

**Fix:** `c11cfd786` divided the compacted part of `kq_b` by `kq_scale` before it entered the graph. The last sync checkpoint (`2d3da676e`) replaced that: upstream now adds the attention bias to the KQ mask after the scale, so beta goes in unscaled. With ALiBi, `ggml_soft_max_ext` multiplies the mask, and so the bias, by each head's slope, so beta is divided by that slope when it is materialized. Models whose attention has a relative-position bias of its own (T5, Inkling2) are refused (`relative_position_bias`). `test-kv-compact-beta-units` checks an identity that holds only when beta lands after the scale and unscaled by the slope: a key carried twice with beta `c` must equal one copy at `c + ln 2` next to a copy at `-inf` (with ALiBi the expected value includes the slope's distance term). It runs on stories15M and bloom-dense (ALiBi). Before the fix: 7.2e-2 relative logit difference; after: 2.3e-5 (Metal; 0 on CPU).

---

### A Leading `-inf` Beta Turned the Live Keys' Bias Into NaN

| Field | Value |
|-------|-------|
| **Severity** | Critical (NaN output) |
| **Status** | Fixed |
| **Affected** | Compactions whose first compacted entry is masked with beta `-inf` (per-head masking in the nonuniform pipeline) |
| **Commit** | `c11cfd786` |

**What happened:** With no live `kq_b`, the zeros for the live keys were built as `ggml_scale(first element of the compacted kq_b, 0)`, repeated. `-inf * 0` is NaN, which reached every live key and every logit. `USE_NONUNIFORM` quality runs returned a NaN cosine, on the pre-sync tree as well.

**Fix:** The live part is zero padding (`ggml_pad`), not derived from beta. Variant W of `test-kv-compact-beta-units` (NaN before, equal to X after); the nonuniform 2x cosine went from NaN to 0.998995.

---

### `llama_kv_cache_compact()` Read the KV Cache Before the Backend Finished Writing It

| Field | Value |
|-------|-------|
| **Severity** | Critical (corrupted compacted prefix) |
| **Status** | Fixed |
| **Affected** | Library callers that compact right after `llama_decode()` on an asynchronous backend (Metal, CUDA) without reading logits first; and the server, whose `/compact` did not synchronize either (fixed in f564acde5: the server does not synchronize after a prefill without outputs, so another slot's decode could still be running). |
| **Commit** | `c11cfd786` |

**What happened:** `llama_decode()` can return while the backend still writes the KV cache, and compaction reads the cache from the host. On Metal the compacted prefix picked up partly written K/V, and the same run gave different logits from one execution to the next.

**Fix:** `llama_kv_cache_compact()` synchronizes the context first. `test-kv-compact-beta-units` decodes its prompt without logits and compacts through the public API; a repeated run must reproduce itself exactly (before: intermittent differences up to 8.8e-3, and every comparison moved between executions).

---

### Fitted V Beyond the Cache Type's Range Produced NaN Logits

| Field | Value |
|-------|-------|
| **Severity** | Critical (NaN output) |
| **Status** | Fixed |
| **Affected** | V fitting (solver, omp, nonuniform, chunked, on-policy, prefill-Q, self-study) with an F16 or quantized V cache. The server only allows `select` unless `LLAMA_COMPACT_ALLOWED_METHODS` enables more. |
| **Commit** | `c11cfd786` |

**What happened:** The V2 solver uses the reference implementation's NNLS floor of 1e-12, so near-zero weights leave some compacted values almost unconstrained, and the least-squares V fit can return values far beyond F16's 65504 (stories15M: thousands of entries per layer). Stored as F16 they became inf, and attention over them NaN. The existing fallback only caught non-finite F32 results, and only in self-study.

**Fix:** `compacted_payload_representable()` round-trips a fitted V through the cache type; when any value does not come back finite, the head takes the existing fallback (original V at the selected positions), and the single-layer refit reports failure. On stories15M the solver went from NaN to 0.999851 / 0.999912 / 0.999960 (2x / 4x / 8x); omp, chunked and on-policy are now in ctest (`test-kv-compact-quality-*`).

---

### Compaction With an F32 KV Cache Aborted

| Field | Value |
|-------|-------|
| **Severity** | Critical (crash) |
| **Status** | Fixed |
| **Affected** | Any compaction with `-ctk f32` / `-ctv f32` |
| **Commit** | `c11cfd786` |

**What happened:** The compacted-prefix store accepts F32 caches, but `write_compacted_payload()` converted through `from_float_ref`, which F32 does not have, and asserted.

**Fix:** F32 rows are copied as they are. `test-kv-compact-quality-f32-cache` (aborted before).

---

### `test-kv-compact-quality` Passed on NaN

| Field | Value |
|-------|-------|
| **Severity** | Major (test gap) |
| **Status** | Fixed |
| **Affected** | `tests/test-kv-compact-quality.cpp` |
| **Commit** | `c11cfd786` |

**What happened:** The thresholds were checked as `cos < threshold`; a NaN cosine never satisfies that, so NaN passed. This is how the NaN output of every beta-fitting pipeline went unnoticed.

**Fix:** The checks are `!(cos >= threshold)`, and the beta-fitting pipelines run under it in ctest.

---

### Hybrid Models Never Fed the Compacted Prefix to Attention

| Field | Value |
|-------|-------|
| **Severity** | Critical (compacted context lost, wrong output) |
| **Status** | Fixed |
| **Affected** | Hybrid attention + recurrent models: Qwen3.5 / 3.6, Qwen3-Next, Jamba, Nemotron-H, Falcon-H1, Granite hybrid, PLaMo-2, LFM, MiniMax-01, Inkling2 (hybrid iSWA) |
| **Commit** | `c11cfd786` |

**What happened:** `build_inp_mem_hybrid()` created the compacted-prefix inputs (mask, K, V, beta), but `llm_graph_input_mem_hybrid::set_input()` never uploaded them, so attention read whatever the buffers held. `build_inp_mem_hybrid_iswa()` did not set the prefix up at all, so it was dropped. Either way, once the live cells were reclaimed, the compacted context was gone. `test-kv-compact-beta-units` showed it as beta having no effect at all (every variant bit-identical) on 16 hybrid architectures.

**Fix:** The hybrid inputs upload the compacted prefix through the attention input's own `set_input_compacted_prefix()`, the hybrid iSWA builder sets it up with the same helper as the iSWA builder, and both hybrid inputs are rebuilt rather than reused while a prefix is active. `test-kv-compact-beta-units-{qwen35-dense,inkling2-moe}` (main label).

---

### K-only (MLA) Caches Accepted Compaction and Dropped the Prefix

| Field | Value |
|-------|-------|
| **Severity** | Critical (compacted context lost; glm5-next crash) |
| **Status** | Fixed (refused) |
| **Affected** | Caches without V tensors: DeepSeek2 / V3, Kimi-K3 / K3.1 / Linear, Mistral4, GLM-5 Next, Xing4 |
| **Commit** | `c11cfd786` |

**What happened:** The gate checked SWA, M-RoPE, FP8 and n-gram history, but not caches without V. Their attention runs on the K-only graph path, which has no compacted-prefix input, so compaction succeeded and the prefix was ignored; on glm5-next the reclaimed cells then tripped an assertion in the hybrid index memory.

**Fix:** The gate refuses caches with a layer that has no V tensor (`k_only_cache`). `test-kv-compact-arch-gate` checks deepseek2.

---

### A Compacted Prefix Whose Cells Were Not Reclaimed Was Attended Twice

| Field | Value |
|-------|-------|
| **Severity** | Major (wrong results) |
| **Status** | Fixed |
| **Affected** | Every compaction whose replaced cells stay in the cache: `reclaim: false` (library API and server), a reclaim refused on a shared cache (next entry), a pending K-shift |
| **Commit** | `a74ef05a5` |

**What happened:** Enabling the compacted prefix concatenates it in front of the live cells, but nothing removed the original cells it replaces from the attention mask. Until a reclaim deleted them, the sequence attended the full original prefix and the compacted copy of it. On stories15M the next-token logits moved by up to 0.39 (cosine 0.99967).

**Fix:** While a compacted prefix runs, the sequence's cells in the replaced range `[range_pos0, live_suffix_pos0)` are masked (`compacted_prefix_hide_replaced_cells()`); a reclaim now only frees memory. `test-kv-compact-shared-cache` compares compaction without reclaim, through the internal API and through `llama_kv_cache_compact()` with `reclaim = false`, with the reclaimed result (0.39 before, 8.8e-5 after).

---

### Reclaim Was Refused on a Cache Shared by Several Sequences

| Field | Value |
|-------|-------|
| **Severity** | Major (no memory freed; wrong results with the entry above) |
| **Status** | Fixed |
| **Affected** | Unified KV caches with more than one active sequence, which includes the server's default `-np auto` (4 slots, `kv_unified`) whenever two conversations are cached |
| **Commit** | `a74ef05a5` |

**What happened:** `compacted_prefix_reclaim_live_kv()` packed the stream only if every used cell belonged to the compacted sequence and returned false otherwise. The server reported `"reclaimed": false` and left compaction on, so the slot attended its prefix twice; the library API ignored the result. `test-kv-compact-parallel-slots` failed on it (a known failure since 2026-06).

**Fix:** The reclaim removes the sequence from the cells of its replaced range (a cell shared with another sequence stays for it). In a stream other sequences share, it frees the cells in place; only a stream the sequence owns is packed to its front, as before. (An intermediate version, `a74ef05a5`, packed shared streams too: that moved other slots' cells while their decode could still be in flight, and copied every cell of the cache; the independent review caught it before release, and f564acde5 frees in place and makes `/compact` synchronize first.) It refuses only while a K-shift is pending, and the library API logs that. `test-kv-compact-shared-cache` checks that seq 0 keeps exactly its live suffix, seq 1 all of its cells, that both decode as when alone, and that a reclaim during another sequence's unsynchronized decode leaves it intact (0.37 with the packing version).

---

### A Batch With Several Sequences Dropped the Compacted Prefix

| Field | Value |
|-------|-------|
| **Severity** | Major (wrong results) |
| **Status** | Fixed |
| **Affected** | Several slots generating at once while one runs a compacted prefix (the server batches its slots) |
| **Commit** | `a74ef05a5` |

**What happened:** The compacted prefix runs only in a ubatch of a single sequence, but a unified cache split batches with `split_simple` (and a multi-stream cache with `split_equal`), which put tokens of several slots in one ubatch. For those ubatches the compacted prefix was skipped, and after a reclaim the slot attended only its live suffix.

**Fix:** On a unified cache (one attention stream) the compacted prefix of one sequence now runs in a ubatch shared with other sequences: their rows get -inf on its columns. `init_batch` of every memory type (KV cache, iSWA, hybrid, hybrid iSWA) splits by sequence only for a batch with two sequences that run a compacted prefix, or on a multi-stream cache. (`a74ef05a5` split every such batch by sequence, which made each slot's decode several times slower while one slot was compacted; f564acde5.) `test-kv-compact-shared-cache` decodes a batch with a token of each sequence, with one and with two compacted sequences and on a multi-stream cache, and compares it with the same tokens decoded one sequence at a time (0.20 with the shared ubatch disabled); it runs on stories15M and on generated llama, gemma3 (iSWA), qwen35 (hybrid) and lfm3 (hybrid iSWA) models.

---

### The Next Decode Was Refused After Compacting a Whole Prompt (Server HTTP 500)

| Field | Value |
|-------|-------|
| **Severity** | Critical (request failure on the default server path) |
| **Status** | Fixed |
| **Affected** | Compactions that leave no live suffix (`live_suffix_tokens = 0`, the server and library default) or a prompt that diverges inside the compacted range; with `select`, which keeps the earliest positions, the last token is never kept |
| **Commit** | `a74ef05a5` |

**What happened:** The sequence's last position was the highest kept token, and removing a tail that held the live-suffix boundary reset the boundary to -1. The next token, at the original next position, failed the batch check `Y = X + 1` (`decode: failed to initialize batch`). On the server, chat → `/compact` → next chat returned HTTP 500 "Invalid input batch". `test-kv-compact-quality-multi` failed on it (a known failure since 2026-06), and `test_compact_continue_after_chat` passed only because the endpoint was not enabled in its fixture.

**Fix:** The compacted range bounds the sequence: its last position is at least `live_suffix_pos0 - 1`, and removing a tail that holds the boundary moves the boundary to the start of the removed range; removing a range that holds `range_pos0` moves it past that range, so a context shift keeps the replaced cells hidden (f564acde5). `test_compact_continue_after_chat` (HTTP 500 with the old rules, 200 now), `test-kv-compact-quality-multi`, and the store unit test (`test_range_and_bounds`).

---

### Compaction With `p0 > 0` Deleted the Tokens Before `p0`

| Field | Value |
|-------|-------|
| **Severity** | Major (context lost) |
| **Status** | Fixed |
| **Affected** | `/compact` and `llama_kv_cache_compact()` with `p0 > 0` (for example to keep a system prompt as is) |
| **Commit** | `a74ef05a5` |

**What happened:** The pipelines compact `[p0, live_suffix_pos0)`, but the reclaim kept only cells at or after `live_suffix_pos0`, so the tokens before `p0`, which no compacted token stands for, were deleted.

**Fix:** The compacted state stores `range_pos0` (saved states are version 3; a version 2 state loads only if its first kept position is 0, where the range certainly started, and is rejected otherwise, 7a164e2ab); the reclaim and the mask leave cells below it alone. `/compact` computes its target and reports `original_tokens` and `compression_ratio` from `[p0, live_suffix_pos0)`, and rejects a `p0 > 0` at or after the live suffix (f564acde5; an empty range at `p0 = 0` stays the no-op it was, 7a164e2ab). `test-kv-compact-shared-cache` checks `p0 = 16` against an oracle that does not use the compaction code: `select` with zero beta equals the uncompacted cache with the dropped tokens removed (max difference 7e-6 after the reclaim; 0.061 with the range ignored).

### Reading the Server Stats During a Decode Could Crash the Server

| Field | Value |
|-------|-------|
| **Severity** | Critical (crash) |
| **Status** | Fixed |
| **Affected** | `/slots`, `/metrics` and `/props` of a server that is processing a request, from the 2026-12-02 sync (`2d3da676e`) on |
| **Commit** | `2abd9cbe3` |

**What happened:** Since [#27041](https://github.com/ggml-org/llama.cpp/pull/27041) the server answers these requests on the thread of the task queue while the main thread decodes, and upstream reads only server state there. The fork's KV numbers (positions, state size, buffer sizes) read the KV cells and the compute buffers, which the decode changes at that moment. The result was a segmentation fault in `llama_kv_cache::state_write()`, or numbers that do not belong together (`active_n_kv` 911 next to `seq_pos_max` 911).

**Fix:** The server copies the numbers at the start of each yield to the queue (`server_queue::on_yield()`), and the requests read only that copy. An idle server still reads the current state. During a decode the positions are those from before it; the byte sizes need a walk over all cells (about 2 ms for 4 slots with 64k cells), so they are updated for at most 0.1% of the time, but every 10 s. `test_kv_stats_while_decoding` polls the three endpoints while 4 slots decode, and compares the numbers with the token counters of the slot: before the fix all 9 runs failed (6 of them crashed). ThreadSanitizer reports 34 data races in the KV cells for the old behavior and none for the fix. The lookup of the cache for these numbers no longer logs a warning, which each request did for a model without a KV cache, such as an embedding model (`test_stats_of_a_model_without_kv_cache`).

### Query Capture Missed a Reused Graph, and a Removed Callback Could Still Run

| Field | Value |
|-------|-------|
| **Severity** | Critical (use of freed memory), only with methods outside the default `/compact` allowlist |
| **Status** | Fixed |
| **Affected** | `self_study` and the other methods that capture queries; every caller of `llama_set_eval_callback()` |
| **Commit** | `905f4992b` |

**What happened:** `llama_set_eval_callback()` only stored the callback, and the scheduler got it when the next graph was built. The context reuses the last graph for a decode of the same shape, as between the one-token decodes of a generation. After a normal generation `self_study` therefore captured 0 queries and used `select` instead (a warning in the log, while the result still named `self_study`). In the other direction, a callback that its owner had removed was still called by the next decode of the same shape, with user data that no longer existed. The tests ran `self_study` only right after a prompt, where the first one-token decode builds a new graph.

**Fix:** The setter drops the reusable graph and gives the callback to the scheduler at once. `test-kv-compact-shared-cache` checks both directions on 5 models (before: 0 of 8 queries captured, and 95 to 225 calls after the removal).

### A Copy of a Compacted Sequence Lost the Replaced Context

| Field | Value |
|-------|-------|
| **Severity** | Major (context lost) |
| **Status** | Fixed |
| **Affected** | `llama_memory_seq_cp()` from a compacted sequence: the children of an `n > 1` completion on a compacted slot, and, with the prompt sharing of the 2026-12-24 sync, a request that shares a prefix with a compacted slot |
| **Commit** | `158987403` |

**What happened:** `seq_cp` copied the compacted tokens but not the flag that runs them. After a reclaim the replaced cells are gone, so the copy went on without that context, and nothing reported it. A copy that ended inside the replaced range also lost the end of that range, and its next decode was refused.

**Fix:** The copy runs its compacted prefix when the source does, and a copy that ends inside the replaced range ends its own replaced range there. The version of the uploaded tensors moves on a copy as well (since 2026-12-28 a name, `data_id`): a target that had run a compacted prefix of the same size would otherwise have used its old tensors. `test-kv-compact-shared-cache` compares copies (whole, partial, to another stream, onto a used sequence) with their source; `test_n_cmpl_on_a_compacted_slot` covers the server.

### The Server Ignored Beta After a Compaction With a Solver

| Field | Value |
|-------|-------|
| **Severity** | Major (lower quality than the method gives), only with methods outside the default `/compact` allowlist |
| **Status** | Fixed |
| **Affected** | `solver`, `omp`, `self_study` and the other methods with a non-zero beta, after any `llama_memory_seq_rm()` or `llama_memory_seq_cp()`. The server calls `seq_rm` at the start of every request, so it never used beta. `select` has zero beta and is not affected |
| **Commit** | `819eda5ec` |

**What happened:** Each layer of the store remembers whether all its beta are zero, and the graph leaves beta out if so. `seq_rm` and `seq_cp` rebuild the layers. They copied the beta values, but the new layer kept the default "all zero". Quality numbers of these methods that were measured through the server are numbers without beta; the tests and benchmarks that decode right after the compaction did use it. The fix brought up a second error: with a quantized cache, a non-zero beta gave NaN on Metal and wrong values on the CPU, because the path without flash attention transposes V, which does not work on quantized blocks.

**Fix:** The rebuild updates the flag, and a quantized V is converted to F32 before it is transposed. `test-kv-compact-shared-cache` checks that a removal of no tokens and a cut keep beta in use (before: logits off by up to 0.25, equal to those without beta), and runs on a `q8_0` cache as well.

### A Position Shift Did Not Rotate the Compacted K

| Field | Value |
|-------|-------|
| **Severity** | Major (wrong attention) |
| **Status** | Fixed |
| **Affected** | A compacted sequence after `llama_memory_seq_add()` or `llama_memory_seq_div()`: the server with `--context-shift` or `--cache-reuse` (both off by default) |
| **Commit** | `2847f968c` |

**What happened:** The K of a token carries the rotation of its position. After a shift the next decode rotates the K of the live cells. The compacted tokens got their new positions, but their K kept the old rotation, so the model saw them at the wrong distance. The test for a shift compared a run with a reclaim to one without, and both were wrong in the same way.

**Fix:** The store records how far each token has moved, and the memory update that rotates the live cells rotates the compacted K too. `test-kv-compact-shared-cache` now compares the shift with the same tokens in a cache without compaction (before: logits off by 0.03, now by less than 2e-4); `test_moved_compacted_tokens` covers both server features.

### A Compaction Did Not Wait for a Pending Shift or Copy

| Field | Value |
|-------|-------|
| **Severity** | Major (wrong context) |
| **Status** | Fixed |
| **Affected** | `llama_kv_cache_compact()` right after `llama_memory_seq_add()` or a copy to another stream; the server with `--no-kv-unified`, when a `/compact` waits for the first slot of an `n > 1` request |
| **Commit** | `511163b05` |

**What happened:** The K-shift, and the copy of K and V to another stream, run with the next decode. A compaction before that read K without the rotation, or cells of the copy that were not filled yet. The reclaim also moved the cells of a source that its copy had not read: if the first completion of an `n > 1` request ended with its first token and a `/compact` was waiting for that slot, the other completions went on with wrong cells.

**Fix:** Both entry points run the pending updates first, and the reclaim refuses while a copy is pending, as it did for a shift. Covered by `test-kv-compact-shared-cache` and `test_compact_a_slot_that_is_still_copied`.

### Gemma 4 Stopped the Server at the First Request After a Compaction

| Field | Value |
|-------|-------|
| **Severity** | Critical (crash) |
| **Status** | Fixed |
| **Affected** | Gemma 4 models whose last layers reuse the KV of earlier ones (E2B, E4B), from the 2026-12-02 sync on |
| **Commit** | `19eb038ee` |

**What happened:** Since [#31356](https://github.com/ggml-org/llama.cpp/pull/31356) the graph of these models drops the tokens without output before the layers that reuse KV. The mask and the tensors of a compacted prefix have a row for every token, so the shapes did not match and ggml aborted. A decode of one token did not abort, but it never got the compacted K and V. `test-kv-compact-beta-units` had failed on the generated Gemma 4 models, and the first version of the 2026-12-24 documentation put that down to chance (random weights whose logits barely depend on attention). It was this bug.

**Fix:** The graph keeps all tokens while a compacted prefix runs. The new `test-kv-compact-archs` compacts every generated model that the gate accepts and compares the logits with a cache from which the same tokens were removed. It runs in the main gate, and without the fix it stops at Gemma 4.

### Compaction Was Accepted on Qwen4Exp

| Field | Value |
|-------|-------|
| **Severity** | Critical (crash) |
| **Status** | Fixed (refused) |
| **Affected** | Qwen4Exp models without n-gram embeddings (PLE), from the 2026-12-02 sync on |
| **Commit** | `9835a81c6` |

**What happened:** The memory of this architecture keeps a second cache for its indexer, with a row for each KV cell, also when no layer uses the indexer. A reclaim freed the KV cells only, and the next decode found different cells in the two caches and aborted. Without a reclaim, a batch with tokens of several sequences ran without the compacted prefix, because this memory does not split such a batch.

**Fix:** The memory refuses compaction for its KV cache (`qsa_attention`). `test-kv-compact-arch-gate` checks a model with and one without an indexer; it had expected the second one to be supported.

### Tensor Split Gave the Heads of a Compacted Prefix to the Wrong GPU

| Field | Value |
|-------|-------|
| **Severity** | Critical (wrong attention without a message, or a crash) |
| **Status** | Fixed (refused) |
| **Affected** | `-sm tensor` on several GPUs, from the 2026-04-09 sync on |
| **Commit** | `9835a81c6` |

**What happened:** With this split mode each GPU holds the K and V of some of the attention heads. The compacted K and V are graph inputs, which every GPU gets as a whole, so each GPU used the compacted heads from the first one on (logits off by up to 14.6 on stories15M). This split mode also cannot run the attention path that beta needs: with `819eda5ec`, which made the server use beta, the next request after a compaction with a solver stopped the server (not in a published version).

**Fix:** The gate refuses a cache that is split over several GPUs (`tensor_split`). A state with a compacted prefix that another configuration saved (a slot file, the disk cache) does not load there either: the server answers a slot restore with an error, and processes the prompt again instead of using the disk cache. `test-kv-compact-arch-gate` checks one and two GPUs and such a state; on a Mac Metal emulates the second GPU (`GGML_METAL_DEVICES=2`).

### An Old Beta Stayed in Use After a Cut

| Field | Value |
|-------|-------|
| **Severity** | Major (wrong attention), only with methods outside the default `/compact` allowlist |
| **Status** | Fixed |
| **Affected** | A sequence that was compacted with a solver, after a removal of some of its compacted tokens. Before `819eda5ec` such a removal switched beta off, so no published version has this bug |
| **Commit** | `c8a6b6dfc` |

**What happened:** The beta that was uploaded for the last ubatch was used again if it had the right size. Beta has a value for each compacted token and each token of the ubatch, so 32 compacted tokens with a ubatch of 1 need as much space as 16 with a ubatch of 2. Only the first layer was updated then, because one guard served all layers. In a test over HTTP, 3 of 232 pairs of requests that should give the same answer did not.

**Fix:** A `seq_rm` that removes compacted tokens moves the version of the uploaded tensors, and the guard is per layer. `test-kv-compact-shared-cache` cuts the compacted tokens from 32 to 16 between a ubatch of 1 and one of 2. Since 2026-12-28 beta has one value for each compacted token and head, whatever the ubatch is.

### A Compaction Ran Pending Updates Without the Preparation of a Decode

| Field | Value |
|-------|-------|
| **Severity** | Critical (crash, wrong results) |
| **Status** | Fixed |
| **Affected** | `llama_kv_cache_compact()` directly after `llama_memory_seq_add()`. The error came with `511163b05` and was found before that commit was published |
| **Commit** | `8c17a1b29`, `846c4a549` |

**What happened:** `511163b05` made a compaction run the K-shift that waits for the next decode. A decode does two things before that, and the compaction did neither: it waits for a draft context, which can still compute in the same compute buffers (wrong logits in the target and the draft), and it reserves larger graphs if a setting changed, such as a sampler or a LoRA (abort). A failed K-shift was not noticed either: the compaction went on with K that was not rotated. The first commit reserves the graphs, which throws if there is no memory for them. The decode loop of the server catches that, but nothing did for a compaction, so the server stopped (second commit).

**Fix:** Library and server share `llama_kv_compact_settle_cache()`, which reserves, runs the updates, synchronizes and reports a failed reservation or update. `test-kv-compact-shared-cache` covers a busy draft context, a changed sampler, a K-shift that fails and a sampler that needs more memory than there is.

### A State Load Could Mix Two Texts or Leave a Hole

| Field | Value |
|-------|-------|
| **Severity** | Critical (wrong context without a message) |
| **Status** | Fixed |
| **Affected** | Programs that load states with the library functions (`llama_state_seq_set_data()` and the others) into sequences that were compacted, or from them, since `7a81a1396`. Not the server: it clears a slot after a failed load, and removes the old cells behind the loaded text before it decodes |
| **Commit** | `fad451d6f` |

**What happened:** A load dropped the compacted tokens of the destination first, and replaced its cells only if the state had cells. A sequence that was compacted with the default parameters has none left after the reclaim. Loaded over a longer text, its compacted tokens were followed by the rest of that text. The state of an empty sequence did not empty the destination either. A load that failed, for example because the state came from a cache with another number of streams, left the destination without its compacted tokens, and the cells that they had replaced were gone.

**Fix:** A load now replaces the cells and the compacted tokens of a sequence together. If it fails in this KV cache, the sequence there stays as it was or is empty. An iSWA or a hybrid memory loads its parts one after the other. Since `ce2311da0` a load that fails in one part leaves none with a half: see "A Checkpoint That Failed to Load Removed the Whole Sequence". `test-kv-compact-state-load` loads every kind of content over every other kind, for one sequence and for whole contexts, and cuts states off in many places, on four kinds of KV cache. On a Llama model the published version fails 184 of its checks.

### A Compaction Did Not Wait for a Draft With Its Own Compute Buffers

| Field | Value |
|-------|-------|
| **Severity** | Major (wrong logits of the draft) |
| **Status** | Fixed |
| **Affected** | Programs that call `llama_kv_cache_compact()` on a Gemma 4 target while its draft (`gemma4-assistant`) computes. Until the 2026-12-24 sync every draft had its own compute buffers; now only one with `LLAMA_SHARE_COMPUTE_BUFFERS=0`, other devices, pipeline parallelism, tensor split or the MoE cache |
| **Commit** | `6496e5696` |

**What happened:** This draft has no K and V of its own, it reads the cells of its target, and a reclaim can move them. `8c17a1b29` made a compaction wait for a draft that shares the compute buffers of the target. A draft with its own buffers was still computing and read cells that moved: in all of three runs its logits were off by up to 0.9% of the largest one. The target checks the tokens of a draft, so this costs accepted tokens and does not change the text.

**Fix:** A context knows the contexts that read its state, and a compaction waits for all of them. `test-kv-compact-draft` makes a small draft model and compacts the target while the draft computes, with shared and with own compute buffers.

---

## Minor Bugs

### BUG-R01: Exception Safety in Tensor Staging

**Commit:** `63cd5d9a6` | If a compacted prefix exec function threw, `dst->data` was left pointing to the host staging buffer. Added try/catch guards to restore before re-throwing.

### BUG-R02: Thread Safety of Static Warning Flags

**Commit:** `63cd5d9a6` | `compacted_prefix_runtime_supported()` used non-atomic `static bool` flags. Changed to `std::atomic<bool>` with `exchange()`.

### Subsampling Truncation for GQA Models

**Commit:** `0b0a3a570` | Q subsampling truncated incorrectly when n_head_q != n_head_kv. Fixed slice bounds.

### Q-Capture Overwrite Strategy

**Commit:** `b4c1e547f` | Hot-path allocation in Q-capture overwrite. Fixed allocation strategy.

### Rollback on Post-Configure Failure

**Commit:** `45d7f29a2` | `configure_seq()` didn't roll back on partial failure. Added rollback.

### seq_id Assert and Pending Cleanup

**Commit:** `c01982747` | Missing seq_id bounds check in compaction dispatch. Added assert and cleaned up pending state.

### ask-Phase n_dims Bug in Self-Study

**Commit:** `90f87173b` | Self-study ask-phase used wrong `n_dims`. Fixed dimension calculation.

### Quantized K Spec Drift

**Commit:** `0989d6db9` | Quantized K extraction spec diverged from implementation. Aligned spec and code.

### /compact Endpoint Review Findings

**Commit:** `41526d93d` | Multiple findings from adversarial review of `/compact` endpoint. Fixed validation, error handling.

### Stale /props Assertions

**Commit:** `5510b88cb` | `/props` response didn't reflect compacted prefix state. Fixed assertions.

### Chunked Budget Overshoot

**Commit:** `3214e6e89` | Chunked pipeline budget exceeded target when `n_chunks > target_tokens`. Fixed with excess distribution and `n_selected` cap.

### GQA Divisibility Assert in Self-Study Q-Capture

**Commit:** `3214e6e89` | Missing divisibility check in Q-capture regroup for GQA models. Added assert.

### Zerobeta Warning Gating

**Commit:** `14c61a053` | Warning only fired for layer 0/head 0. Now fires on first occurrence in any layer/head.

### Misleading Flash Attention Warning

**Commit:** `2017770e5` | Warning said flash was fully disabled. Updated to reflect per-layer eligibility (zero-beta layers still use flash).

### clear() Not Resetting is_imrope

**Commit:** `b44d4cd1e` | `clear()` didn't reset `is_imrope` to false. Inconsistent with clear contract.

### Two Compaction Tests Asserted Outdated Behavior

**Commit:** `a74ef05a5` | `test-kv-compacted-prefix-pack` expected the sequence to start at 256 after compaction, which the position range stopped reporting when it began to include the compacted prefix (F-M-01); it now checks the live cells directly. `test-kv-compact-quality-gate` decoded position 320, saved the state, restored it and decoded 320 again, which the batch check rejects; it now saves first, so its save/restore round trip (cosine 1.0, now required ≥ 0.99999) and its 2x/4x/10x gate run for the first time.

### Server Contract Tests Never Reached `/compact`

**Commit:** `a74ef05a5` | `/compact` is opt-in (`--endpoint-compact`), and the fixtures of `test_modelai_contract.py`, `test_api_contract.py` and `test_compact_chat.py` did not enable it. Three tests failed with 404, and four passed only because a 404 counts as "a 4xx" or because the response was not checked. The fixtures enable the endpoint; `test_chat_completion_contains_id_slot` expected `id_slot` in OpenAI chat responses, which m-18 made verbose-only and `snapshots/chat_completion.json` omits, and now checks that it is absent.

### `test-kv-compact-quality` Counted Nonuniform's Designed Refusal as a Failure

**Commit:** `a74ef05a5` | Nonuniform refuses a target below 2 tokens per KV head (GAP-K, `ae691cb20`): stories15M has 36, so 4x and 8x of a 256-token prefix are refused. The test now checks that refusal at those ratios and the quality bar elsewhere, and runs in ctest as `test-kv-compact-quality-nonuniform`.

### Tests Compacted Right After an Asynchronous Decode

**Commit:** `a74ef05a5` | `test-kv-compacted-prefix-perf`, `test-kv-compact-longctx` and `test-kv-compact-workload` called the compaction pipelines without synchronizing the context, so on Metal they could read a half-written cache, and their prefill and decode timings stopped before the GPU finished. They synchronize first.

### A Refused Reclaim Was Silent in the Library API

**Commit:** `a74ef05a5` | `llama_kv_cache_compact()` ignored the result of the reclaim. It now logs a warning; the replaced cells stay masked.

### The Relative-Position Refusal for T5 Was Not Tested

**Commit:** `a74ef05a5` | The generator cannot save T5 models (`llama_arch_supports_save`), so `test-kv-compact-arch-gate` covered only inkling2. The condition is now one helper, `llama_compacted_prefix_has_relative_position_bias()`, used by both gate functions and checked in `test-kv-compacted-prefix-exec` with the T5 and inkling2 fields.

### `LLAMA_KV_COMPACTION=OFF` Did Not Build

**Commit:** `5ee193d9c` | The option was documented, but about 400 references to the compacted prefix in upstream files (KV cache, graph, context, server) were never guarded. Configuring with `OFF` now stops with an error that points to upstream llama.cpp.

### The Web UI Version Came From the Fork's Commit Count

**Commit:** `5ee193d9c` | The prebuilt UI was requested as `b<fork commit count>` (b13291), which upstream never publishes, so it always fell back to `latest`, which can be newer than the server. It is now `b<commit count of the upstream base>` (b12930), the merge-base with `upstream-master`, which `/props` also reports as the upstream base.

### Fixes From the Independent Review of `a74ef05a5`

**Commit:** `f564acde5`, `7a164e2ab`, `56cd3c2d7` | Besides the entries above: `seq_add` aborted when a shift took only `range_pos0` below 0 (it is a threshold: it now moves to 0, or to the end of the shifted range when every shifted replaced cell is dropped, so live cells below it stay visible); a compacted prefix runs only if its K and V are finite and every beta is -inf or within +/-1e4 (checked when it is enabled, after a compaction or a restore, 56cd3c2d7): in a ubatch shared with other sequences its K, V and beta reach their attention; in a shallow clone the web UI version was the shallow commit count (the build number is now skipped there); `include/llama.h` still described the `OFF` build, and its stub file was dead; the shared-cache test now also runs on generated iSWA, hybrid and hybrid iSWA models.

### Documentation Described `select` as Attention-Score Selection

**Commit:** this documentation update (after `7443c3856`) | The algorithm, integration, design-decision and highlights documents described `select` as top-k by attention score. Since `6f33d3c5c` it keeps the earliest positions of the compacted range.

### Minor Fixes (Bundled in Earlier Commits)

| ID | Description | Fix |
|----|-------------|-----|
| m-02 | Per-round RNG seed was fixed at 42 for all rounds | Per-round unique seed |
| m-03 | `partial_sort` bound excess (`k_select + i` vs `k_select`) | Corrected bound |
| m-04 | Missing `isfinite` check in OMP Cholesky solver | Added guard |
| R1-Minor-2 | All-negative-infinity logits in temperature sampling | Guard added |
| R1-Minor-3 | JSON parser key validation (missing digit requirement) | Require digits, consume full key |

---

## Reviews and Syncs Since 2026-12-24

Of every severity, the newest last. A finding number belongs to an independent review.

### New Upstream Features That Did Not Fit Compaction (2026-12-24 Sync)

**Commits:** `158987403`, `4dc992a19` | Found before the sync was published. A busy slot now shares its prompt prefix with new requests; a compacted slot does not, because those requests did not ask for a lossy context (`test_busy_compacted_slot_keeps_its_prefix`). The key of the disk prompt cache (`--cache-disk`) includes the version of the compacted state, so a file from an older format is not offered (`test-state-restore-compacted-prefix`). Compaction is refused on Nemochonk (`qsa_attention`): its indexer picks the cells that a query attends to, and a compacted token has no indexer key (`test-kv-compact-arch-gate`).

### Compaction Was Accepted on a Draft Context That Uses the Cells of Its Target

**Commit:** `9835a81c6` | Library only. The KV cache of a Gemma 4 draft model (`gemma4-assistant`) has no cells of its own. A compaction of the draft context therefore freed cells of the target, which had no compacted prefix in their place. Now refused (`shared_cells`, `test-kv-compact-arch-gate`). A compaction of the target with such a draft attached works.

### A Compaction Read the KV Cache One Cell at a Time

**Commit:** `62f7369dc` | Each read waits for the GPU if its memory is not visible to the CPU: on an M2 Pro with private Metal buffers a compaction from 1024 to 256 tokens (stories15M) took 2.7 s with `select` and 12 s with the solver. Neighbouring cells now share one read: 19 ms and 0.8 s. With shared buffers, the default on Apple Silicon, nothing changes (3.6 ms and 0.8 s). `test-kv-compact-shared-cache` compacts cells that alternate with those of another sequence, have a block of them in between, or wrap around the end of the cache.

### The Test of All Architectures Missed Small Errors

**Commit:** `97ab4f9bd` | `test-kv-compact-archs` allowed half of what one missing token changes. With a wrong compacted K in one layer only 7 of the 125 accepted models failed, with the V of two tokens swapped 3, and a gate that refuses too much was not noticed. The tolerance is now 3%, above the rounding that was measured on Metal and on the CPU, and the test has a list of the refused models: 122 and 74 models fail with these errors. The integration guide had also counted Llama Embed as tested. Its graph does not read the KV cache, so the comparison compared zeros, which now fails too.

### A Copy or a Removal Could Bring Back What a Compaction Dropped

**Commit:** `175f8d5a1` | Findings F1 and F2 of the independent review of `660f7c105`. The store kept one range of replaced positions per sequence. `llama_memory_seq_cp()` from a sequence that has no compacted token in the copied range, also a copy of nothing, erased the compacted prefix of its destination: with the replaced cells still in the cache the sequence attended to all of its original tokens again, and after a reclaim it had lost its start (in the reviewer's case its first position moved from 0 to 128). Removing the last kept token switched the prefix off while the cells of the dropped tokens were still there, so they came back (logits off by 1.06). The store now has the replaced positions and the positions whose cells are still hidden as two sets, and every sequence operation keeps one rule: the sequence attends to what an uncompacted cache would hold without the dropped tokens (integration guide, Replaced Range, Masking and Reclaim). A copy adds to its destination, a removal of the last compacted token frees the hidden cells first, a token of several sequences counts for its first one, a reclaim needs a prefix that is in use, and `seq_add` and `seq_div` drop or merge positions as the cells do, where they used to throw. Saved states are version 4. `test-kv-compact-seq-ops` (new, main gate) runs fixed and random histories of operations on a context that masks, on one that reclaims and on one without a compaction; `test-kv-compact-shared-cache` has the reviewer's cases, each also after a save and a restore; `test-kv-compacted-prefix` checks the position sets and the merge. On `660f7c105` 30 histories of the first and 20 checks of the second fail.

The three contexts of `test-kv-compact-seq-ops` have their cells at different places, so the test first measures, without any compaction, whether the logits of a model depend on that: a sequence gets its next tokens behind its cells in one context and in front of them in another. Full-precision weights differ in the last bits (2e-6 of the largest logit). With quantized weights the CPU backend quantizes the activations as well, and a last bit that tips one of them becomes a few percent of a logit: for stories15M-q4_0 on the CPU 457 of 1500 such trials differ, by up to 3.2e-2, the size of the 37 differences that the reviewer saw in the random histories of that model. The same weights on Metal, and the same model with F32 weights on the CPU, have no trial above the limit and pass all 21,302 checks of those histories. The test refuses a model that fails the control and does not compare it (`-c` sets the number of trials).

### The Server Reported Positions, Cells and Compacted Tokens as One Number

**Commit:** `bff041d41` | Findings F4 and C1 to C6 of the same review. `/slots` gave the position where the compacted range ends as the number of compacted positions (48 instead of 40 for a compaction that starts at position 8), and `active_n_kv` was the span between the first and the last position of the memory, which is 1 on a hybrid model for any chat. `/props` did not tell whether the `/compact` route exists, so a client offered a compaction that answered 404. A request that changed nothing looked like one that did. Now `kv` has `logical_tokens`, `cells`, `compacted_tokens` and `active_n_kv_compacted` (the replaced positions), `/props` has `endpoint_compact` and `compacted_prefix.endpoint_enabled`, and `/compact` answers with `applied` and `outcome` (integration guide, Compacted Slots in the Server). The contract version is 0.2.0. A saved compacted slot is covered by tests, so `save_restore.validated_for_compacted_path` is true. `test_compact.py::test_compact_p0_counts_only_the_compacted_range` reads `/slots`, repeats the request, cuts the prompt inside the range and restores the slot; `test_compact_props_tell_that_the_route_is_off` and `test_compact_slots.py::test_hybrid_slot_counts_positions` are new. A compaction still frees cells and compute, not positions: a slot ends at its context size as before.

### A Streamed Tool Call With a Stringified Argument Ended With `Invalid diff`

**Commit:** `699a37d28` | Finding F3 of the same review. The fork turns a stringified array or object back into the type that the schema of the tool declares (BUG-U06), and did so for the complete message only. The arguments of the last partial parse (`{"edits":"[{\"newText\"...`) were then not the start of the final ones (`{"edits":[{"newText"...`), and the server, which sends the difference between two parses, ended the stream with the error `Invalid diff`, without a finish reason and without `[DONE]`. Gemma 4 was the reported case; Qwen2.5, Qwen3.5 and Muse failed in the same way. The coercion now runs on every parse and on the text of the arguments as the model wrote it: a closed string where the schema asks for an array or an object, and not for a string, is replaced by its JSON, everything else is kept byte for byte, and while such a string is still open the arguments end before it. What a longer text gives therefore starts with what a shorter one gave. The schemas are parsed once per request and not with every token (3.8 µs per chunk before and 4.3 µs now for a short call, 29 and 36 µs for a call of 6.7 KB with 30 tools).

What a client sees: while a stringified argument is generated nothing arrives, then the value in one piece. A string that is not JSON of the declared type stays the string that the model wrote, also under a schema that asks for an array. A stream that `max_tokens` cuts inside such a string ends with the string as written, not typed. In the Responses API such a cut stream sends deltas that are only the start of its final, incomplete item, because the final Responses events of upstream carry no deltas.

`test-chat`: the Gemma 4 case of BUG-U06 runs with the check of incremental diffs that was switched off for it, nine more Gemma 4 cases (two calls, brackets, quotes and escapes in the values, an empty array, strings that must stay strings), 58 cases of `test_stringified_tool_arguments` (four formats, a cut after every chunk, splits inside escapes and multi-byte characters, an escaped key, nested arrays and objects), and the chunks that the server sends for them, streamed and not. With the library of `660f7c105` 20 of the 58 fail.

### Defects of Upstream That the Fork Now Fixes (2026-12-25)

**Commits:** `4b9a59ea4` (sliding window), `353a22f1c` (states, shifts, copies), `7fbc9a7d0`, `1887c0fca`, `7576dcdd4`, `831878b31`, and `ea623eec2` by the reviewer (pull request 25) | Found during the 2026-12-24 sync, by the tests above and by the reviewer. Not reported upstream.

- **Sliding window and several ubatches (Gemma 3 and 4, EXAONE 4).** `llama_kv_cache::prepare()` places every ubatch of a decode call to see whether they fit, and did not put back the cells that `apply_ubatch()` purges when it reuses the cell of a token that is out of the window. The window of a later ubatch ends later, so tokens of an earlier ubatch lost a part of theirs. It needs a removal that has moved the head of the cache back, which the server does with every request. `test-kv-cache-ubatches` (new): on generated models 5 of 20 histories with a second sequence were wrong for Gemma 4 (logits off by up to 4% of the largest one) and for EXAONE 4, none now.
- **`llama_kv_cells::pos_div()`** recorded the move of a cell with the wrong sign, so the K-shift after `llama_memory_seq_div()` rotated K the wrong way (logits off by 0.29 on stories15M).
- **A state saved while an update waits.** `llama_memory_seq_add()` and a copy to another stream change K and V with the next decode. A state that was saved before it had the new positions and the old K. `llama_context::state_settle()` runs the updates before a state is written or read. A save that cannot do that fails before it opens the file. (That protected the old file from this one failure only. A write that failed later still destroyed it, see "A Failed Save Destroyed the Last Good File" below.)
- **A slot file that is cut off** aborted the process in `state_seq_load_file()`: the POSIX `llama_file::read_raw()` read past the end without an error. It throws now, as the Windows one does.
- **A failed load of an iSWA or hybrid memory** left the parts that had loaded already next to those that had not. The sequence was removed from all of them (`llama_context::state_read_memory()`), which was wrong for a checkpoint: see "A Checkpoint That Failed to Load Removed the Whole Sequence" below.
- **`llama_memory_seq_keep()`** kept the tokens of the other streams of a cache with one stream per sequence.
- **A K-shift that the abort callback stopped** between two layers rotated the layers that were done once more on the next try (logits off by 0.38 on stories15M). A memory update no longer asks the callback; the decode after it does.
- **`server_queue::start_loop()`** wrote the idle timer without the lock that every other writer holds. **`server_response::add_waiting_task_id()`** and `remove_waiting_task_id()` read the number of waiting tasks for the debug log before they took their lock (fixed later, in `515f5e50c`; only with `--verbose`).
- **A copy of nothing emptied its destination.** Where a stream or a recurrent state is copied as a whole, `llama_memory_seq_cp()` took an empty range for all of the sequence: with one stream per sequence, and in the recurrent part of a hybrid model. The last position of a compacted sequence went from 191 to -1. The reviewer's `ea623eec2` returns before the memory is asked, for every empty range. A part of a sequence that has no state (positions 150 to 180 of an empty sequence) still took the recurrent state from the destination of a hybrid model, next to the cells that its attention layers kept; `llama_memory_recurrent::seq_cp()` leaves the destination alone now. A copy of all of an empty sequence empties the destination as before, where a copy replaces it.
- **`ggml_set` and `ggml_acc` on Metal** copied only the first 1024 values of every row of their first argument when they do not run in place: the kernel copies one value per thread and the dispatch had one threadgroup per row. Chameleon sets the logits of its image tokens that way, in rows of 65536 values.
- **A reservation that fails to grow a buffer** (`ggml_gallocr_reserve_n()`) freed it and left the other buffer ids of the same buffer type with the freed pointer: `ggml_gallocr_get_buffer_size()` read it and `ggml_gallocr_free()` freed it again. BLAS and CPU are two such ids in a scheduler.
- **Chameleon aborted on a ubatch without outputs**, which is every prompt longer than one ubatch: `ggml_set_1d` on the empty logits.
- **PLM aborted when a context was created with flash attention** (the default), because it gave V to the KV cache as a 2D view, and with `-sm tensor` on several GPUs. V keeps its three dimensions, and PLM is refused for a tensor split like the other MLA models.

Tests: `test-kv-compact-state-load` (saved right after a shift or a copy, files and states that are cut off, in all parts of the memory; it also runs on models that cannot be compacted), `test-kv-compact-seq-ops` (division, `seq_keep` with one stream per sequence, the last position after every kind of copy of nothing, in all three contexts and on hybrid models), `test-kv-compact-shared-cache` (abort during the shift, the reviewer's empty copies), `test-backend-ops` (`SET` and `ACC` with rows of 1024 to 65537 values, compared exactly), `test-alloc` (`test_reserve_fail_same_buffer_type`), `test-llama-archs-chameleon` and `test-llama-archs-plm` (new in the main gate; the test of all architectures had skipped both models).

### A Failed Save Destroyed the Last Good File

**Commit:** `0c2695fb9` | Finding R1 (Critical) of the independent review of `996427333`. `llama_state_save_file()`, `llama_state_seq_save_file()` and the server's slot save opened the old file for writing, which empties it, and only then wrote the new state. With a full disk the answer was 500 and the last good save was gone. With room for all but the last byte it was worse: the last bytes are written when the file is closed, nobody looked at that result, the server answered 200 with a size that the file did not have, and no process could load it. The context checkpoints and the draft state, which follow the state in a slot file, had the same problem: a failure there left a file with some of its parts.

A state is now written to a new file next to the old one, which replaces it when it is complete, has the right size and is on the disk (`src/llama-file-replace.h`; integration guide, Slot files). The server writes all parts of a slot file to one new version. Two changes come with it. A restore that reads the parts while another process replaces the file fails, where it could put the checkpoints of one conversation next to the state of another. And `llama-completion --prompt-cache` no longer says that it saved a session when it did not.

What is different for users: the directory must be writable and have room for both versions, and a single file that is mounted into a container cannot be replaced (mount its directory).

`test-state-file` (new, main gate) fails the save after 0, 1, 4096, half and all but one of the bytes and compares the old file byte by byte, loads it in a new context, and checks permissions, access control lists, links, devices, long and UTF-8 names, and three writers next to a reader. `test_slot_save_failed.py` (new) does it through the server, for every part of the file, and restores in a new process. On `996427333` 46 of 118 checks and 9 of 10 tests fail.

### A Copy Could Give a Hybrid Model the State of Another Conversation

**Commit:** `6f6bbf210` | Finding R2 (Critical) of the same review. `llama_memory_seq_cp(mem, 1, 0, 64, 96)` with a sequence 1 that ends at position 11 has nothing to copy. On a hybrid model (Qwen3.5, LFM3, Nemotron-H, Jamba) it copied no attention cells and did replace the recurrent state of sequence 0: its last position went from 191 to 11, its state was the one of the other conversation, and a saved copy of it had the same mix. Upstream's `llama_memory_recurrent::seq_cp()` ignores the range. The fix of 2026-12-25 (`353a22f1c`) had only covered a source without any state, and its tests used only empty sources and empty ranges.

One rule now holds for every memory, and it is decided before any part of a memory changes (integration guide, Copies of a whole): a range without a token of the source changes nothing, a recurrent state is copied if the range has the last token of its sequence, and a range that ends before it logs an error and changes nothing. The same rule replaced three assertions of upstream that stopped the process: a copy of nothing between two streams of a plain KV cache, `[0, n)` with all `n` tokens between two streams, and a range that ends early on DeepSeek V4 and on models with an indexer. `[n_ctx - 1, inf)` between two streams copied the whole sequence.

`test-seq-cp` (new, main gate) checks 16 models, which cover all ten memory classes. The first 14 all fail on `996427333`, 13 of them with an abort.

### A Copy Lost the Rollback of Its Source

**Commit:** `fb261a785` | Found while fixing R2, in upstream's code. With speculative decoding the last tokens of a recurrent state can be taken back. `seq_rm()` notes which snapshot is meant, and the next decode reads it. A copy in between did not take the note along: it went on from the state with the tokens that had been taken back (logits off by 18% of the largest one on a generated LFM3), on LFM2, LFM2 MoE, LFM3, Nemotron-H, Nemotron-H MoE, Inkling2, DeepSeek V4 and V4.1. On the first six a save of the whole context then stopped the process (`cannot write shared recurrent state with different rollback indices`). Programs that use the library with `n_rs_seq` and copy sequences get there directly. In the server the only such copy is `copy_prompt_to()`, which decision requests (`/v1/systemone`) use, so it takes a hybrid decision model with speculative decoding; it was not reproduced through the server. A note could also outlive its state (`llama_memory_seq_keep()`, a removal of `[0, n)`, a token that two sequences share), and the next text of that sequence started from a stale snapshot. The note now belongs to the state (integration guide, Rollbacks). Tested by `test-seq-cp` at three rollback points: 10 comparisons of the logits of the twelfth token after the rollback with the same text that was never rolled back (the copy and its source, in both orders, after other sequences moved the cell, and after a save and a load), and 4 of a sequence that lost its state.

### A Compaction With BF16 Activations Did Not See the Queries

**Commit:** `3ac7b3ae6` | Upstream's `--act-type bf16` (fa786e7e98) makes the queries BF16, and the capture read F32 only: the methods that use the queries of the model fell back to the keys, with a warning. It converts BF16 now. `test-kv-compact-self-study` captures both types, and refuses one that no query has. Only CUDA devices with BF16 use these activations, so a whole compaction with them has not run on a device yet.

### A Late `/compact` or Save Could Hit Another Conversation

**Commit:** `0e4de4765` | Named by the independent review of `996427333` as what the server needs before a client may compact on its own. A client knows the number of its slot, not what is in it. Between the end of its turn and its `/compact`, a request of another client could take the slot: the compaction answered 200 with `applied: true` and dropped tokens of the other conversation, a save wrote that conversation into the file of the first one, a restore or an erase replaced it. Positions, cells and sizes do not show the difference, two conversations of the same length have the same ones. A slot number that was not one still named a slot: `"id_slot": "1"` was slot 0, `1.5` was slot 1, `/slots/0abc` was slot 0.

Every state of a slot now has a name that is never used again, `slot_revision`, and the requests act on exactly the state that they name or answer 409 and change nothing (integration guide, The right conversation; server README, `slot_revision`). A request without a name acts on whatever the slot holds, as before. The contract version stays 0.2.0, `/props` has the flag `slot_revision`.

`test_slot_revision.py` (new, 50 tests): every action after another client took the slot, a request that overtakes one that waits, the same prompt again, failed starts (also of a second answer, after the prompt cache had put another conversation into the slot of the first one, `22d4e0ddc`) and failed compactions, a restart, a sleep, slots that moved to the prompt cache, clients that share the slots, every result format with and without streaming, and values that are not a name. Clients that share two slots without names hit the wrong conversation in this test, with names never.

### A Decision Could Read a Lossy Copy of Its Question

**Commit:** `9312b8cf2` | Found while testing which requests read compacted tokens. A decision (`/v1/systemone`) that landed on a compacted slot with the same start, or got a compacted state from the prompt cache, continued from the compacted tokens like the next turn of a chat. It is an answer about its whole prompt, and only the positions of its outputs were always evaluated. It now clears such a slot and evaluates the whole prompt. `test_compact_slots.py::test_decisions_and_compacted_slots` compares the probabilities with those of an empty slot. The same file now tests that an embedding request never reads compacted tokens, and that a compacted chat comes back from the prompt cache as it was.

### The Methods That Decode Worked on Slot 0 Only

**Commit:** `e254d85d5` | `self_study`, `chunked_self_study`, `on_policy`, `sequential_on_policy` and `context_prefill` generate a text or evaluate the prompt again in the context that they compact. The server allows only `select` by default, so this needed `LLAMA_COMPACT_ALLOWED_METHODS`. The rules that came out of it are in the integration guide, Methods that decode.

- They only knew sequence 0. On another slot `context_prefill` stopped the server (`GGML_ASSERT(seq_id == 0)`), the self-study methods answered 500, and the on-policy methods answered 200 without their own step.
- The generated text was removed from the KV cache only. In the recurrent state of a hybrid model it stayed, so the chat went on as if it had said it, and on a model with a sliding window it pushed the tokens of the chat out of the window.
- They used the logits, the adapters and the output kind that the last decode had left in the context. With two slots these can be the ones of the other slot.
- `context_prefill` with a batch size below 512 failed after it had removed the prompt: the next request stopped the server.
- The second fit of a layer (`sequential_on_policy`) took the live tokens before `p0` into the range as well, so they counted twice. A fit that failed left the layer half written, and a failed pass of `on_policy` was reported as its previous result.
- The callback that captures the queries asked the scheduler for every node of the graph, which then computed and synchronized each one alone. On stories260K, 300 tokens take 0.6 s with `self_study` instead of 5.1 s, 0.3 s with `on_policy` instead of 2.1 s.
- The queries of the on-policy methods and of `context_prefill` had no memory limit, a decode of several ubatches could write past the end of the capture buffer, and an early return leaked the Metal context of the scoring.
- `LLAMA_COMPACT_CONTEXT_Q_CAPTURE` is removed. It captured the queries of every prefill, and the slot dropped them when the request ended, before a compaction could use them.

Tests: `test-kv-compact-archs --decoding` (new in the main gate) on all 126 generated models that the gate accepts, both sequences. `test_compact_decoding.py` (new, 59 tests) through the server: every slot, small batches, another slot's logits, adapters and embeddings, a hybrid model, a sliding window, a full cache.

### `/compact` Took Wrong Parameters and Reported Its Target as the Result

**Commit:** `e254d85d5` | A parameter of a wrong type or out of range became another number: `"ratio": "4"` and `"target_tokens": -5` were the default ratio 2, `"target_tokens": 4294967346` was 50, `"n_generate": -1` filled the whole slot with generated text, and a million iterations of the fit kept the server busy for 53 s on the smallest test model. They answer 400 now and change nothing. `compacted_tokens` was the number of tokens that the request had asked for. `nonuniform` keeps the union of what its heads select, which can be less (35 for a target of 60), so the number was too high and the ratio too low; `llama_kv_cache_compact()` returned the target too. Both return the stored number now. A tenfold compression that was asked for with `target_tokens` got the fit for small ratios. The parameters and the result of `/compact` are documented in the server README, which had not mentioned the route.

### A Checkpoint That Failed to Load Removed the Whole Sequence

**Commit:** `ce2311da0` | A regression of the fork, from `353a22f1c` (2026-12-25), so it was in `996427333` and `5a9e29e87`. Major in the library; the server never got there. Found on 2026-12-28 by running the test of upstream pull request 34974, which fixes the same defect of upstream, against the fork.

A context checkpoint (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`) has only the sliding window or the recurrent state. The other cells of the sequence stay in the cache while it is loaded. When such a load failed, the fork removed the sequence from every part, the cells that the checkpoint did not have included, and its compacted tokens. The next checkpoint, an older and good one, then loaded without an error into a sequence that had lost the rest of its text: wrong logits, off by 2.2% of the largest one on a generated Gemma 3, 48% on Gemma 4 and 40% on LFM3, where upstream is right. (On Qwen3.5 both were wrong, by 21%.) Upstream is wrong after a failed load of a whole state, which is what `353a22f1c` had fixed.

The rule is now the one of the pull request, and the code is too: each memory clears what the failed load was about to replace. A whole state that fails leaves the sequence as it was or empty in every part. A checkpoint that fails clears the parts that a checkpoint has and leaves the others alone, with the compacted tokens. `llama_context::state_read_memory()` is gone. The server needs no change: it evaluates the prompt again when a checkpoint does not load.

`test-kv-compact-state-load` cuts a checkpoint at 35 places, then loads an older one and compares the logits, on ten models that cover the ten kinds of memory. On `5a9e29e87` 27 of the 35 are wrong for Gemma 3, Qwen3.5 and LFM3. The test of the pull request (`test-llama-context`, `rf`) failed 63 of 161 models on the fork and fails none now.

### A Short Chat on a Model With a Sliding Window Computed Its Last Reply Again

**Commit:** `a627942fb` | Upstream's defect, and upstream's fix (pull request 35292, not merged yet). Speed only, no wrong text. On Gemma 3 and 4 and every other model with a sliding window, a chat that is shorter than the window did not go on from what its slot held. The server went back to the checkpoint before the last user message, so each turn computed the last question and the last reply once more, until the chat was longer than the window.

`server_prompt::get_reuse()` accepts the live state if the window that it needs is still in the cache. For a short chat that window starts at position 0, and the test for it, `0 < 0`, was false. A cache that still has position 0 has lost nothing, and is now accepted. In a chat of 420 tokens on a generated Gemma 3, 399 tokens come from the cache instead of 295, as on a model without a window.

`test_prompt_reuse.py` (new, 4 tests) compares how many tokens the next turn takes from the cache with the number on a model without a window, also with an image in the chat and after a restore. Three of the four fail without the fix. 140 random turns around the size of the window, on two slots, gave the same text with and without the cache.

### Cache Reuse Brought Removed Text Back on Recurrent and Hybrid Models

**Commits:** `34ed4f8fa`, tests `6abf3a85f` | Upstream's defect, and upstream's fix (pull request 34757, not merged yet). Major: wrong text, also text of another client. Only with `--cache-reuse` or `n_cache_reuse`, which are off by default.

Cache reuse takes a part out of the middle of the cached prompt and shifts the rest. A recurrent state (Mamba, RWKV, Jamba, Nemotron-H, Granite hybrid) cannot give up what it has read. The server went on from a checkpoint of the old prompt, so the model still knew the text that is not in the new one, and did not know a part of the text that is. The option is switched off for these models now, with a warning, and the parameter is ignored.

The test of the pull request has one hybrid model and did not notice when the condition for purely recurrent models was missing. `test_prompt_reuse.py` compares the probabilities on mamba2, jamba and nemotron_h with those of a prompt that never had the text.

### Every Shift Made the Cached Keys Larger

**Commits:** `c0280daf7`, tests `02b1e8b0e` | Upstream's defect (issue 35930), and upstream's fix (pull request 36012, which upstream merged on 2026-12-28, after the last sync here). Major: lower quality on models with a RoPE magnitude factor (YaRN, LongRoPE), after a context shift or cache reuse.

The cached keys already have the factor from their first rotation. The function that shifts them multiplied by it again, each time: 1.19 on Phi-3.5, 1.14 with a YaRN factor of 4. A shift goes over all cells, so the keys of the other conversations grew too, and so did the compacted ones, which use the same function.

Upstream's test for shifts (`test-llama-archs --kv-shift`) did not show this. It scaled the positions linearly, where the factor is 1, and passes on the faulty code (123 of 123). The pull request adds cases with YaRN and with a factor of 1.25: 244 of 248 cases fail without the fix. Upstream starts this test only from one of its workflows, which are disabled in the fork, so it is a part of the main gate now. `test-kv-compact-shared-cache` shifts a plain and a compacted sequence three times.

### A Shift Moved the Text of Another Answer

**Commit:** `8ab694512` | Upstream's defect; upstream knows how the library behaves (issue 34885), not what it does to the server. Major: wrong text. Needs a unified cache (the default), several answers to one request (`n` or `n_cmpl` above 1), and `--context-shift` or cache reuse.

The answers to one request share the cells of their prompt. When the first one ends, its slot is free. If the next request on it shifted these cells, they moved for every sequence, under an answer that was still being generated. On upstream's server, 20 of 20 answers were wrong after a cache reuse, with probabilities off by up to 0.2, and 16 of 20 after a context shift.

The server asks `llama_kv_cache::seq_shares_cells()` before it shifts. Cache reuse is ignored for such a request, and a context shift waits until the other answer has ended. This cannot lock up: only the slot of the first answer waits, and the others neither shift nor get paused. The open pull request 34910 changes the library instead: it copies cells inside `llama_memory_seq_add()`. That fails when the cache is full, and the function cannot report it.

`test_shared_cells.py` covers both ways, and `/compact` and erase, which were right. `test-seq-cp` compares the new function with the cells that a shift really moves, on every kind of memory.

### A Request With Several Answers Ended All Others When the Cache Was Nearly Full

**Commit:** `92cbd836a` | Upstream's defect (issue 35576), and upstream's fix (pull request 35577, not merged yet). Major: the error 500 for every running request.

When the cache is nearly full, the server decodes a batch in parts. The second answer got its copy of the prompt after the first part, when the prompt was not complete. Its next token was refused ("Invalid input batch"), and the server then ends every request. It gets the copy after the part with the end of the prompt now.

Found by many parallel requests on a small cache: 42 errors in 20 seconds on upstream's server. No test with one or two requests decodes a batch in parts, so `test_many_requests.py` (new) does that all the time, with 8 clients. It checks that no request fails, and that every answer is the one that the same text gets alone.

### Old Text in Waiting Slots Filled the Cache

**Commit:** `f9a7d8ce6` | Upstream's defect; the open pull request 34323 clears the same slots as a part of a larger change. Major: the error 500 "Context size has been exceeded" for every running request, although all of them fitted. Found by `test_many_requests.py`, in 2 of 24 runs.

A slot that gets a request keeps the text of the earlier one until the request starts. With a unified cache nothing could free these cells: the server cleared only slots without a request, and pauses only requests that run. If the request that needed a cell had several answers, which cannot be paused, the server gave up.

The slots of the second and later answers go on from the prompt of the first one, so their old text is of no use, and is cleared like that of a slot without a request. A request that waits for its turn, or for another one to compute the start that they share, can do without the text that it wanted to reuse. It is dropped if no request can be paused.

### Several Questions About an Image Stopped the Server

**Commit:** `0fe1d3827` | Upstream's defect (issue 35409), and upstream's fix (pull request 35597, not merged yet). Critical for decision models with non-causal attention (`/v1/systemone`): one valid request ended the process.

The questions of a request share the start of their prompt: the first one computes it, and the others wait for it. A non-causal model reads its prompt whole, so with an image the first question never stopped at the end of the shared start and finished while the others still waited (`GGML_ASSERT(slot.task->n_tokens_shared == 0)`). Without an image there was no crash, but the first question got another answer than with one slot. The questions of such a model do not share a prompt now. `test_systemone_noncausal_many_questions` covers both.

### `/compact` Answered 500 for a Model That Cannot Be Compacted

**Commit:** `9f7bd62b2` | Minor. For a model without attention (Mamba, RWKV) and for the sparse-attention caches (DeepSeek V3.2 and V4), `/compact` said "No KV cache available" with the error 500. The README promises 501 with the reason, and every other cache that the gate refuses got that. A client takes a 500 for a fault of the server and tries again. The reason is `no_kv_cache`, the name that `/metrics` already had. `test_compact_slots.py` checks it with a real request.

### Every Token After a Compaction Copied All Compacted Tokens

**Commit:** `b547f7b3c` | Major: speed. Since the first version. `test-kv-compact-longctx` has recorded it in every row of its results since 2026-03-12, with a limit of −60% that only prints a warning. One part of the cause was fixed then (BUG-I02), the front page of the site gave a loss of 31% for a few days, and the rest was left. In December the versions were compared with each other, where the work for a token was the same (the independent review of `996427333` had asked about 9% less speed after a compaction than in an older version), and not a token after a compaction with one before it.

The K and V of the compacted tokens were inputs of the graph. For every ubatch, so for every generated token, the tokens of all layers were copied in the memory of the host and then to the device, and no graph could be used again. The time per token before and after a compaction, on a random model with four layers whose attention has the size of that of Llama 3 8B (M2 Pro, Metal, F16 cache, a machine in normal use):

| Compaction | Tokens kept | Version before: ms per token, before → after | Now: ms per token, before → after |
|---|---|---|---|
| 2,048 tokens at ratio 2, context of 4,096 | 1,014 | 5.3 → 7.5 (+41%) | 5.2 → 5.6 (+7%) |
| 8,192 tokens at ratio 2, context of 16,384 | 4,086 | 6.0 → 12.2 (+104%) | 6.0 → 6.7 (+10%) |
| 8,192 tokens at ratio 8 | 1,022 | 6.0 → 7.6 (+26%) | 5.9 → 5.7 (−4%) |
| 8,192 tokens at ratio 2, no flash attention | 4,086 | 8.2 → 14.8 (+81%) | 8.1 → 8.9 (+10%) |
| 8,192 tokens at ratio 8, `solver` with weights | 1,022 | 5.9 → 8.2 (+40%) | 6.0 → 6.2 (+4%) |

Medians of seven runs of each version, taken in turns, 40 tokens each.

The compacted tokens in use are now tensors of the cache, in the memory where the cells are. They are uploaded once after a change, and a graph is used again as without a compaction (integration guide, The Compacted Tokens on the Device). A compaction takes longer than before, because it allocates and uploads them: 59 ms instead of 33 for 8,192 tokens at ratio 8, and 126 instead of 80 at ratio 2. They take memory twice, 128 KiB each on the host and on the device for a token of an 8B model.

`test-kv-compact-memory` checks that graphs are used again, that they give the logits of new ones, that a copy shares the tensors, and that they are freed with the last sequence. `test-kv-compacted-prefix` checks that every operation gives the data a new name.

### A Decode Could Run Out of Memory After a Compaction Had Freed the Cells

**Commits:** `6e307369e` (saved plans), `b4b7fb343` (an error instead of an exception), `b547f7b3c`, `02ba69050` (a single chat) | Major: the error "Compute error." for every running request, with the replaced cells gone. Critical for the exception (last point), which can end the program. Found by reading what the compute buffers are reserved for.

The context reserves its compute buffers for the largest graph. That one had no compacted tokens. With them every layer joins their K and V with those of the cells, so the first decode after a compaction needed larger buffers: 55 MiB instead of 20 on stories15M with 8,000 tokens. If the device could not give them, the decode failed, and the cells that the compaction had replaced were already freed. The weights of the methods with a solver were worse. They had a row for every token of the ubatch: 8.6 GB for 4,096 compacted tokens of an 8B model with 32 heads and 32 layers and a ubatch of 512, on the host and again on the device.

- A compaction allocates the tensors and the compute buffers of everything that can follow before it frees a cell. If that fails, it answers with an error, and the sequence is as it was. A load of a compacted state does the same.
- The weights are one row for each head and layer. They are added to the logits of the attention.
- Reserving the largest graph is not enough. The allocator makes a new plan when the nodes of a graph change, and in a plan of its own a graph for one token can need more memory than the one for a whole ubatch. The plan of the largest graph of each kind is saved and used again. With a part of the model on the CPU there are more kinds, because small ubatches run on other devices (integration guide, Compute Memory).
- A single chat can need more memory than all chats together. On Metal, flash attention copies the K and V of a chat if the ubatch has 20 or more tokens of it. With four chats and a ubatch of 32 the reserved graph had no copies, and the buffer grew in a decode of 12 generated models, most of them with a sliding window. Both graphs are reserved and have a plan. A sweep over all models on the GPU found this. The same sweep on the test device could not: that device made no copies, and now does.
- A random test found five more models whose graphs did not fit the saved plans: MiniMax-01 with some of the chats, Beam with a ubatch without outputs, the hybrid models Jamba and PLaMo 2 by the tokens of each chat, and Metis 16 with its four rows for each token. The first version of the test had a list of models that may make new plans, with the note that these need no more memory. That was wrong: in 200 random contexts the buffers of MiniMax-01 and Beam grew. Gemma 4 had the same defect in its last layers. The list is gone, all of these have plans now, and the choice is a function of its own (`src/llama-kv-compact-plans.h`). The last sweep before publishing found one more mistake there, in a value that this function gets: the context counted the rows of the last layers of Gemma 4 as if every chat had its own part of the mask, which it does not have on a shared cache without flash attention. The graph and the context use the same function for this now (`graph_prunes_layers()`).
- Then the test device got the rule of CUDA, SYCL and Vulkan, which take over every operation with many rows from the CPU, not only matrix multiplications as Metal does. The norms of Q and K have a row for each head and token, and the biases of experts one for each expert and token, so they change the device at other numbers of tokens. In 20 contexts for each model, the buffers of flint-moe, gpt-oss-moe and granite_swa-dense grew. There are plans for all these numbers now.
- A failed reservation is tried again before the next decode, and a decode without memory returns an error: only the ubatches that it had finished stay. A decode after a changed setting (embeddings, samplers) could throw a C++ exception through the C API instead, which ended a program that does not catch it. Upstream has this too.

`test-kv-compact-memory` (new, eight models and the MoE cache) runs on a test device whose allocations fail one after the other, and decodes random ubatches in random contexts, for six more models too. `test-kv-compact-plans` (new) tries 185 million ubatches, and found two gaps that random contexts had not: more than 31 chats in a ubatch without outputs, and one without outputs next to one with a single output in a model with more than 31 heads. On the version before, it reports 318 to 354 failures for each of the six models that can be compacted, and then the process stops: for Qwen3.5 with that exception, for the other five in the allocator (last point of the next entry). LLaDA, the encoder, stops with the exception too. The random test with 20 contexts for each generated model that can be compacted, and a sweep on the GPU until the cache was full, found no compute buffer that grew in a decode. The one exception is a limit on Metal (integration guide, Compute Memory).

### Tensors Could Be Placed Behind the End of a Compute Buffer

**Commits:** `6e307369e` (the size of the buffers), `49ba1bd56` (the inputs), `0b843421c` (empty tensors) | Three defects of upstream. The first and the last one are not reported yet. The second one is issue 35474, and the fork has the change of pull request 33921 (not merged yet). Critical where they happen: the process stops, or an input overwrites others. The first one was found in the fork's saved plans (above), by a review of that code before it was published, and then in upstream's shared buffers. The last one was found by running the new memory test on the published version.

- The allocator frees a compute buffer before it makes a larger one. If there is no memory for the larger one, the next graph gets a buffer of its own size. Another context that shares the buffers, like a draft, or a saved plan still had its places in the old buffer and used them (`GGML_ASSERT` in `ggml_backend_tensor_alloc()`). The allocator now compares the size of its buffers with what a plan needs.
- The allocator did not notice that an input had become larger if no operation reads it. The input kept its place, and writing it overwrote the ones after it. In a draft with Qwen4Exp these were the token ids.
- A graph can have only empty tensors on a device: a ubatch without outputs, if the device computes only the output layer. The buffer for them is empty, unless there is a larger one from before, and it has no address. The allocator took an empty tensor in it for one that had no place yet. It placed the tensor again for the next operation that reads it, and stopped (`GGML_ASSERT(tensor->buffer == NULL)`). A decode came to this point when memory had been missing after a compaction. That memory is allocated before now, so the memory test does not come there any more, but any growth that fails could. An empty tensor has its place now when it has a buffer.

`test-alloc` covers all three (`smaller_buffer_after_grow_fail`, `reallocation_orphan_leaf`, `empty_tensors_in_empty_buffer`), and stops without each of the changes. `test-kv-compact-memory` lets a compute buffer fail to grow while a sequence is compacted, and checks the decodes after it.

### A Shift That Failed Left Keys of the Old Positions in the Cache

**Commits:** `b4b7fb343` (the cells), `b547f7b3c` (the compacted tokens) | Major: wrong text without an error, when memory is short. For the cells it is upstream's defect.

A context shift or a cache reuse rotates the cached keys with a graph before the next decode. If that graph could not be allocated or computed, the error was logged, and the decode went on: new positions with keys of the old ones. The function has no result, so nothing could find out. The same was true for the shift of compacted tokens, which ran in a graph for all of them at once, with memory that nobody had reserved.

The update throws now. `llama_decode()` returns -2 and changes nothing, and the next decode tries the shift again. The compacted tokens are shifted in parts that fit into the reserved buffers. `test-kv-compact-memory` lets every allocation of a shift fail, for plain and compacted sequences, and compares the logits after the next decode with those of a shift that worked.

### A Merged Compacted Sequence Could Be Saved but Not Loaded

**Commit:** `4423afae8` | Major, only in the library: the server never copies a sequence onto a used one. Found by a random test of the store.

`llama_memory_seq_cp()` adds the compacted tokens of its source to those that the destination has. If the two have other positions, the result can have more tokens than either of them stood for. The number of tokens that a compacted prefix stands for was the larger one of the two, and a load refuses a state that has more tokens than it stands for. So the merged sequence worked and could be saved, and the file could not be loaded. The number is now never smaller than the number of tokens. `test-kv-compacted-prefix` runs 20,000 random operations on the store, saves and loads among them.

### A Save on Windows Failed While Another Program Had the Old File Open

**Commit:** `c5ace479b` | Major, only on Windows: the rest of the fix for the save that destroyed the last good file (above). The old file stayed good, but the save failed.

A save writes a new file and then puts it in the place of the old one. Windows refuses that while another program has the old file open without allowing its removal: a virus scanner, a backup, the search index, another server that loads it. Next to a program that read the file all the time, 115 of 120 saves failed on a hosted machine. No check could notice: the new code had never been compiled on Windows.

The file is now replaced with the semantics of POSIX if the file system can do that, which works next to a reader that allows removal, and all loads of the library open their file that way. For the others, a save tries again for up to two seconds. The new file also gets the access list of the old one. `test-state-file` checks both kinds of readers, and the access list, on a hosted Windows machine.

### The Answer to a Failed Save Came Before Its Temporary File Was Gone

**Commit:** `22da3f2db` | Minor. Found by the server tests on a hosted Linux machine.

The save of a slot sent its error while the unfinished new version of the file (`llama-state-*.tmp`) still existed, and removed it a moment later. A client that looked at the directory at once could find a file of a save that had ended. With a removal that takes 0.3 s, 5 of 5 answers came too early. The file is now removed before the answer is sent. `test_first_save_that_fails_leaves_no_file` looks after each of 20 failed saves.

### `/compact` Could Not Be Reached Through `llama serve`

**Commit:** `c13a852b5` | Minor. Found while the merge of `e87e6459b` was reviewed: upstream had just fixed the same gap for the directory of the downloaded models.

`llama serve -m <model>` loads the model in a service that runs in the background, a router. The router had the route only if it was started with `--endpoint-compact` itself, so a request for a model with the option ended in a 404. The variables of `/compact` (`LLAMA_COMPACT_ALLOWED_METHODS`, `LLAMA_COMPACT_TIMEOUT_MS`) that the command had did not reach the server of the model either. A router now always forwards the request, and the server of the model decides. The variables are passed on. `test_llama_serve_compaction` covers both.

### All Answers to One Request Began With the Same Token

**Commit:** `2d4c18172` | Upstream's defect, not reported yet. Major: only with `--backend-sampling`, which is off by default. Found by running the server tests with it, as upstream does.

With `n` or `n_cmpl` above 1, the answers share the evaluation of the prompt. Its last token was sampled once in the backend, with the sampler of the first answer, and every answer took this result as its first token. With 8 answers at a high temperature, all 8 began with the same token. A request with several answers now samples on the CPU, where each answer has its own sampler. `test_each_answer_samples_its_first_token` fails without the fix.

### A Chat Got No Probabilities While Another One Sampled in the Backend

**Commit:** `4b5896fbf` | Upstream's defect, not reported yet. Major: wrong values in the answer, only with `--backend-sampling`. Found on 2026-12-28 by a hosted run of the server tests with sampling in the backend.

A request with `n_probs` or `logprobs` samples on the CPU. The server asked the context how many logits there are for each token. While any other chat samples in the backend, the answer is 0 for a chat that does not. In a stream these tokens had no probabilities. In an answer in one piece they had the log probability 0, which means certainty, and no alternatives. The text was right. The server now takes the logits of the whole vocabulary if the backend has none for the token.

`test_n_probs_next_to_backend_sampling` fails without the fix. `test_shared_cells.py` had run next to the defect without seeing it: it compared two answers token by token up to the first difference, and a missing entry looked like one. It passed 8 times of 8. Now it also checks that every token has its probabilities.

### Kimi Linear Stopped at Startup With 3 Slots and a Cache for Each

**Commit:** `a92d9d45b` | Upstream's defect, not reported yet. Critical for this model with `--no-kv-unified` and 3, 5 or 6 slots: `GGML_ASSERT(ggml_can_repeat(b, a))` while the context is created. With 2, 4 or 8 slots it worked.

The compute buffers of Kimi Linear and MiniMax-01 are reserved with a single sequence, because that needs the most memory there. With one stream for each sequence, the reserved graph has all streams, and each of them has as many tokens. The 512 tokens of a ubatch cannot be shared by 3 streams. MiniMax-01 did not stop, but had no room for the last token in the plan, so the first long prompt needed a new one. The tokens of the reserved graph are now a multiple of the streams.

`test-seq-cp` creates both kinds of context for both models, and `test-kv-compact-memory` checks that one sequence of three fits into the plan, on every device.

### CogVLM Gave the Logits of Other Tokens

**Commit:** `c829f1063` | Upstream's defect, not reported yet. Major: wrong text. Found by the random test above, which compares the logits of a chat alone with those of the same chat next to others.

A graph computes logits only for the tokens that have an output. The one of CogVLM computed them for every token, and the context reads the first rows. A prompt has an output for its last token only, so the first token of an answer came from the logits of the first token of the last ubatch. The last layer leaves out the other tokens now, as in all other models.

`test-llama-context` has a new case (`multi_seq`) that decodes three chats in one ubatch with an output for the last token of each, and compares them with each chat alone with outputs for all tokens. Upstream's cases use one chat, or an output for every token. It runs with all 161 generated models.

### PLaMo 2 Mixed Up Several Chats

**Commit:** `6f608c415` | Upstream's defect, not reported yet. Critical: with two or more chats in a ubatch, each one read the input of the others, or the process stopped (`GGML_ASSERT` for a view behind the end of a tensor). Found by the same test.

The recurrent layers swapped the tokens and the chats of their input before they split it into heads. For one chat that changes nothing. They also wrote the new states at the place of the first state times the number of chats: right for one chat and for the first ones, and otherwise the state of another chat, or a place behind the end. Both are fixed, and `multi_seq` covers them.

### A Ubatch Could Get One Chat Too Many

**Commit:** `7ad3802ba` | Upstream's defect. The open pull request 35230 makes the same change. Major, only with fewer tokens in a ubatch than chats (`-ub` smaller than `-np`): the compute buffers are reserved for `n_ubatch` tokens.

`split_equal()` takes a token of each chat at least, and stopped only after it had one chat more than `n_ubatch`. So a ubatch had `n_ubatch + 1` tokens. `test-batch-alloc` covers it (`split_equal_more_seqs_than_tokens`).

### Intel Processors with AMX Gave Wrong Numbers

**Commits:** `b8de67cc7` (weights of a single block), `d533b1c24` (several matrices) | Two defects of upstream, only on processors with AMX (Intel Xeon since 2023). The first is in the code since its first version of October 2024 and is not reported. The second is issue 29670, closed without a fix; the fork has the change of pull request 29671 (not merged yet). Critical: it writes behind the end of a tensor. Found on 2026-12-28 by a hosted run of the server tests.

A decision model with non-causal attention gave another value with every evaluation, and no number at all after a few of them, on the hosted machines with AMX only. `--no-repack` avoids the kernels for AMX, and with it all values were right.

- **A single block.** The kernel for 32 tokens at once goes through a row of the weights block by block. The first block has to replace what the memory of the result had before, and the others add to it. If a row has one block only, this one was added too, so the result depended on the tensors that had used the memory earlier. A block of Q8_0, Q4_0 or Q4_1 has 32 values, so this takes weights with 32 inputs. The model of the test has an embedding length of 32. Larger models do not, but they can have a narrow projection.
- **Several matrices.** If the input has several matrices, the kernels took the distance between two results, which is in bytes, for a number of floats. The second result and all after it were written four times as far behind the first one: behind the end of the tensor, over whatever was there. Their own places kept old data. With quantized weights the kernels also moved on in the weights for each matrix, although all matrices share them, and read behind their end. Hybrid models such as Qwen3.5 have this kind of multiplication when a ubatch has several chats.

The second defect was found first, by reading the code, and fixed first. The new test passed with that fix, but the model still gave exactly the same wrong values: it does not have such a multiplication. The test had used weights with 512 inputs only.

`test-cpu-buffer-types` (new) multiplies one to five matrices by weights in each special buffer type that the processor has, from a single block for each row up to 512 inputs, over a result that is filled with NaN before, and compares the results with those of normal buffers. With both fixes all 864 checks pass on 11 hosted machines with AMX (three types of Intel Xeon). With the code of upstream 594 of them fail, or the test stops with a segmentation fault after the first 31, depending on the type. Without the first fix 54 fail, without the second one 576 (or the test stops). The decision model gives the right value there with both, with 1, 2 and 4 threads. The hosted Linux jobs print the type of the processor now: only some of the machines have AMX.

### Metal Stopped for Some Numbers of Experts

**Commit:** `0e706c59e` | Upstream's defect. The general case is not reported; upstream adds a kernel when a new model needs one (18667 for 5 experts, 20411 for 22, 30610 for 9). Critical for the models that it hits: a segmentation fault. Found on 2026-12-29, when the generated model of gpt-oss got another number of experts for a test of something else.

For a ubatch of 32 tokens or more, Metal sorts the tokens by their experts, with a kernel that is compiled for the number of experts that each token uses. There are kernels for 1, 2, 4, 5, 6, 8, 9, 10, 16 and 22. With any other number, for example with `--override-kv <arch>.expert_used_count=int:3`, there was no kernel, and the process stopped at the first long prompt.

Metal now takes the kernels for shorter ubatches in this case. They work for every number and are slower. `test-backend-ops` has a multiplication for each number from 1 to 24.

### A New Chat Missed a Part of Its Text After Another One Was Compacted

**Commit:** `84ef11b1d` | Major: the model did not read a part of the text that the client had sent, and nothing in the answer said so. BUG-I06, in the code since 2026-03-23 (`aaa3710a7`). Found on 2026-12-31, when the pages of the website were checked against the code.

The server keeps the text of an idle slot, and a request whose prompt starts with the same tokens goes on from there. It took all common tokens from a compacted slot too, also those that the compaction had dropped. An example with the default options: a chat is compacted (300 tokens to 75), and a new chat with the same first 200 tokens gets its slot. It computed the other 250 of its 450 tokens, and answered without its tokens 75 to 199 (`cache_n` was 200). The usual case were chats with the same long system prompt. A compacted state from the prompt cache, in the memory or on disk, went to another chat in the same way. And the slot still counted as compacted, so a `/compact` for the new chat answered `already_compacted` and freed nothing.

Only the conversation that was compacted goes on from the compacted tokens now ([the rule](kv-compaction-integration.md#compacted-slots-in-the-server)). Every other request gets the complete tokens before the range at most, and computes the others. If a compaction starts behind the system prompt (`p0`), all chats still share that.

The first version of the fix looked for the messages of the compacted chat in the text of the new prompt. With some of the 89 templates in `models/templates` it refused the next turn of the same chat, which then computed everything again: these templates write a message in another way when it gets older, or end a prompt with the start of the reasoning. So the server compares the messages that the client has sent. With all 89 templates every next turn goes on, and every chat with another message, system prompt or tool is another one, except where the text of the prompt is the same (one template leaves out the messages, one the older answers).

`test_compact_other_chat.py` has 69 cases, 62 of which fail without the fix. They bring another chat to the compacted state in every way that the server has: the slot itself, the prompt cache in the memory and on disk, a slot file, the start of a prompt copied from a busy slot, several prompts or answers in one request, a paused and a cancelled request. Each compares the answer with that of a server that has never seen the first chat. `test-server-component` has the rule alone. As a check of the tests, each part of the fix was taken out or changed (118 times), and every time a test failed.

There is no complete workaround for older versions. `"cache_prompt": false` protects the request that has it, for example the first one of a chat. A later request of this chat can get the compacted tokens of another one again, as soon as its own state is gone: with `--cache-ram 0`, or when the prompt cache is full. So a client should not compact on such a server. It can tell the versions apart by the flag `features.compaction_per_conversation` in `/props`. The flag `slot_revision` and the contract version are the same in both.

### Dropped Tokens Went Missing With the Last Kept One

**Commit:** `a64402ac1` | Major: error 500 for every request in the batch, or an answer to a text with a hole. Only with `--cache-reuse`, `--context-shift` (both off by default) or a compaction method other than `select` (the only one that the server allows by default). Found on 2026-12-31 by a random test, during the work on the entry above.

After a compaction the memory knows which tokens were dropped, as long as it has at least one of those that were kept. If the last kept one was removed and the text of the slot still had dropped ones, these were neither in the memory nor known as dropped. The next decode ended with "Invalid input batch.", or the request was answered without them. In that case `/slots` said that the slot was not compacted, and only the numbers did not fit: 386 positions in 346 cells in one of the tests, 412 in 233 in another. There were four ways into this state:

- Cache reuse moves a part of the old text to a new place and removes what is between. If the kept tokens were between, the part had only dropped ones. Some chat templates lead there often, because they move the system prompt to the newest message (Mistral Nemo, for example).
- A context shift removes the oldest tokens. The kept ones are the oldest of the range.
- `solver`, `omp`, `chunked` and other methods can drop the first tokens of the range. A prompt that parted from the old text before the first kept token went on from the dropped ones.
- With these methods, a hybrid model or one with a sliding window could go back to a context checkpoint before the first kept token.

The server now looks at the part of the text that stays before it removes the rest (`server_slot::has_gap()`). If it has dropped tokens and none of the kept ones, they are computed. A context shift discards all of them together with the last kept one, which can be more than `n_discard`.

`test_compact_slots.py` has 16 new cases, 13 of which fail without the fix. The others check that nothing changes while a kept token stays, and that cache reuse takes the second place of a text whose first one has lost its tokens. No fixed test had found this. `test_compact_random.py` holds random conversations with a server that compacts, saves, restarts and shares slots. It compares each answer with that of a server that keeps nothing, and the numbers of each idle slot with each other. The first version of it failed in 2 of 180 runs, with cache reuse and the template of Mistral Nemo. On the version before both fixes, 55 of 56 runs fail, most of them within 20 steps.

### Cache Reuse Brought Back the Text That Was There Before

**Commit:** `a85f9c731` | Upstream's defect, not reported yet. Major: the model reads other tokens than the ones that were sent. Only with `--cache-reuse` or `n_cache_reuse` (off by default), on a model with a sliding window whose context is not longer than the window and a ubatch together. Found on 2026-12-31, during the work on the entry above.

Cache reuse moves a part of the old text to its place in the new prompt. If the cache of the sliding window does not have the tokens before the end of that part, the server goes back to a context checkpoint. It also took one that was made behind the new place: this has the tokens that were there before the move. The layers with a sliding window then read these, and the other layers the right ones. Nothing in the answer said so. In a test with random prompts, 17 of 54 restored checkpoints were such ones.

The checkpoints behind the new place are now dropped when a part moves. Three cases in `test_prompt_reuse.py`, all of them fail without the fix and on unmodified upstream.

### A Refused Request With Another Adapter Left Its Slot Full

**Commit:** `119a1dc92` | Upstream's defect, not reported yet. Major: error 500 for the next chat, although there is room. Needs a unified cache (the default), LoRA adapters with another scale in each request, and a request that is refused after it got its slot (an invalid token, for example). Found on 2026-12-31, while the code around the entries above was read.

A request with another adapter config clears the text of its slot. The cells were freed only when the request started. If it was refused before that, the slot had cells for a text that it did not know anymore. The server frees the cells of idle slots when the cache is full, but it skips a slot without a text. So the cells were lost until the slot got its next request, and a chat that needed them ended with "Context size has been exceeded." The same for a request that waits for the prompt of another one: the cells were not freed while it waited.

The cells are freed together with the text now. `test_lora.py` (`failed_request_with_another_scale`) fails without the fix and on unmodified upstream.

### A Second Compaction Reported the Range That Was Asked For, and a Ratio Counted Next to target_tokens

**Commit:** `c2f9409b8` | Minor: two numbers in an answer, and options of the experimental methods. Found on 2026-12-31 with a test program that the second reviewer had written for the version before.

A slot that is compacted cannot be compacted again. `POST /compact` then answers `already_compacted` with the numbers of the range that the slot has. But `range` and `live_suffix_tokens` were those of the request: in the test program a range of 64 positions stood next to `original_tokens: 96`. Now they are those of the slot too.

`target_tokens` replaces `ratio`. But a `ratio` of 10 or more still made the methods with a solver use more queries and iterations, also if `target_tokens` kept half of the tokens. Now only the number of kept tokens counts, in the library too (`llama_kv_cache_compact()`).

`test_compact.py` (`again_reports_the_range_of_the_slot`, `target_tokens_replaces_the_ratio`) and `test-kv-compact-shared-cache` fail without the fixes.

### The Hosted Checks Did Not Run What They Promised

**Commit:** `e3eb5a7b4`, `8390d66d4` (the compaction with a real model) | Infra. Found on 2026-12-28, in the first hosted runs after a long break.

- The step for the server tests has never run a test since it was added on 2026-03-24. It used an option that the installed pytest does not know, and sent the output through `tail`, which hides the exit code. The check was green.
- The Windows check stopped at the first step: it asked for a version of Visual Studio that the image no longer has. It would have built the library without its tests.
- A second Mac job ran the operator tests, which the first one runs too, and waited for one of the few Mac machines.
- The step for `/compact` on the Mac did not compact anything. It accepted every answer below 500, and got 200 with `applied: false`: 3 of the 18 layers of its model (Gemma 3 270M) can be compacted, and there a ratio of 2 changes nothing. Found on 2026-12-31. Now it uses Qwen3-0.6B, and `tools/server/tests/smoke_compact.py` asks the model about its chat before and after a compaction.

Now the server tests run on Linux with the generated models, once more with sampling in the backend, and the library tests run on Linux, Windows and the Mac. The first complete runs found the failed saves on Windows (above), and a graph that had no saved plan (Qwen3.5 with several chats and a part of the model on the CPU).

### The Numbers of March 2026 Did Not Show What They Claimed

**Commit:** `f8a27df69` | Docs. Found on 2026-12-28, when the speed after a compaction was measured again. The benchmark page, the highlights and the changelog had these three claims:

- **Up to 63% more tokens per second after a compaction** (Qwen3-8B, 8K, ratio 8). The table compared 9.3 with 5.7 tokens per second. The 5.7 were measured wrongly: the clock for 16 tokens ran while the GPU was still reading the end of the prompt, 2.8 s instead of 0.83 s. All rows without a compaction of 2026-03-12 and 13 have this error. The rows of `select` in the same file (`bench-results/20260313-112421-aa968294/results.csv`) have the speed before the compaction too, after a save of the state, which waits for the GPU: 19.2 tokens per second. So the chat was 52% slower after the compaction. The full run two days later (`bench-results/full-20260315-215722/compaction-quality.csv`, 16 models, ratios from 2 to 50) has a slower decode after a compaction in all of its 96 rows: 14.5 instead of 24.5 tokens per second for the same model at ratio 8. The entry "Every Token After a Compaction Copied All Compacted Tokens" has the reason.
- **256K tokens of effective context from a cache of 64K, with all facts recalled.** `scripts/bench-256k-effective.py` starts a new conversation in each of its 49 to 57 cycles and adds up their lengths. None was longer than 7,055 tokens. The question for the ten facts has these facts in its own system prompt. So the test says nothing about a compaction or a long context. A slot ends at its context size, and a compacted sequence cannot be compacted again.
- **50x compression with 10 of 10 facts recalled.** In the only test at that ratio (`scripts/bench-1m-iterative.py`), the question has the facts in its system prompt, too. The cosine of 0.9967 is that of the next token after 3,276 tokens of text.

The claims are withdrawn. The benchmark page has a new measurement of the speed.

Found on 2026-12-31, when the public pages were brought up to date, and corrected there and in the documents:

- **A similarity of 0.946 to 0.999 over 15 models does not show the quality on real text.** `build_real_text_prompt()` of `test-kv-compact-workload` repeats one paragraph of six sentences until the context is full. The last fifth of the text stays, and it says the same as the part that is dropped. On real text (`bench-results/20260312-075412-5510b88c`, Qwen3-8B, the same method and lengths) the similarity is 0.973, 0.928 and 0.838 at 3,276 tokens and ratios of 2, 4 and 8. The paragraph gives 0.9995, 0.9986 and 0.9965. The claim is withdrawn, and the pages have the values on real text. They also hid that the similarity falls with the ratio: with the paragraph to 0.827 at 20 and to 0.782 at 50 for the worst of the 15 models. A sixteenth model, CodeGemma-7B, was left out without a word: it had exactly 1.0000 at every ratio, which is not plausible.
- **Whole answers had failed, and no page said it.** On 2026-03-23 and 24 seven models were asked for a summary of their conversation after a compaction. They gave empty answers, "@" signs, a summary of a conversation that never took place, or said that they had no record of any ([the list](benchmark-fork-vs-upstream.md#whole-answers-failed-in-march-2026)). Many bugs of that version are fixed since. The same test with Qwen3-8B and Qwen3-4B gives [fluent summaries](benchmark-fork-vs-upstream.md#the-summary-of-march-again-2026-12-31) now, without the topic that was dropped, and without a word about that.
- Two rows of that table were wrong as well: 0.973 for Qwen3-14B belongs to 16K, not to 8K, and the row of DeepSeek-R1-14B had values of 8K under 4K. The highlights had a list of validated models with six for which `bench-results` has no similarity.
- The page about the paper presented three mistakes of the fork's own first solver as mistakes of the paper: different shifts for the two sides of the fit, a lower bound of 1e-12 for the weights, and 64 iterations. The paper has a consistent shift, a bound of e^-3 and 2 iterations ("Solver Bugs Per arXiv:2602.16284 Review" above). The new bound was taken back on 2026-03-15 (`929fff06e`): the solver has 1e-12 again, like the reference code. The highlights named a lab at MIT that the paper does not name.
- Two of the eight test tiers were never finished: the comparison of the speed with a baseline, and the live dashboard (`docs/CHANGELOG.md`, Engine Test Tiers).
- The server still recommended a ratio of 50: the note of `tested_envelope` in `/props` said "50x supported at 8K-16K". Since `7eb3253d6` it says what was measured, which is the next token with one model at ratios of 2 to 8.
- "Compaction time 62-518 ms" was the range of March, before the kept tokens had memory on the device. [The page](benchmark-fork-vs-upstream.md#the-time-of-a-compaction) has the times of 2026-12-28, and those of a real model in March.
- `llama_kv_cache_set_auto_compact()` was documented as a function that compacts when the cache is full. It only stores the settings. The server reads them (it has no option that sets them), and `llama_decode()` does not.
- Five upstream issues were listed as open and fixed only in the fork. Upstream has fixed three of the five since, and the fork uses its code for them (`docs/UPSTREAM-SYNC.md`).

---

## Open Issues

### BUG-I04: Compaction Time Scales Super-Linearly

**Severity:** Minor | **Status:** Profiling in place, optimization deferred

Compaction time at 8K: 518ms, 16K: ~1.1s, 32K: ~3.7s. (Measured on Apple Silicon with shared buffers; the slow reads with private ones are fixed in `62f7369dc`.) The attention score computation is O(n_prefix × n_queries × n_heads × n_layers). Per-stage timing instrumentation is in place to guide future optimization.

### BUG-I05: Qwen3-14B Quality Dip at 16K/8x

**Severity:** Minor | **Status:** Investigation deferred

Cosine similarity of 0.973 at 16K/8x, where the same model has 0.995 at 8K/8x. The text of this test was a repeated paragraph, so the number says little ("The Numbers of March 2026 Did Not Show What They Claimed" above). Until 2026-12-31 this entry had 8K instead of 16K.

---

## Upstream Bugs (Found in ggml-org/llama.cpp)

These bugs exist in upstream llama.cpp and affect our fork. We track them, add mitigations where possible, and sync fixes when they land upstream.

### BUG-U01: Gemma3-12B SWA Decode 20x Slower Than Ollama

| Field | Value |
|-------|-------|
| **Severity** | Major |
| **Status** | Mitigated (upstream bug, not fork-specific) |

Gemma3-12B decode: 0.7 tok/s on llama.cpp vs 16.5 tok/s on Ollama. Confirmed NOT a fork regression — upstream shows the same performance. Added runtime warning when SWA sub-cache is detected. Gemma3-12B listed as unsupported for compaction.

### BUG-U03: Server Grammar Stack Crash on Apple Metal

| Field | Value |
|-------|-------|
| **Severity** | Critical |
| **Status** | Open upstream ([#19679](https://github.com/ggml-org/llama.cpp/issues/19679), [#19304](https://github.com/ggml-org/llama.cpp/issues/19304)) |

`llama_grammar_accept_token` crashes on empty grammar stack with flash attention + jinja, or at 86K context with 50+ tool calls. Affects all llama-server deployments on Apple Silicon.

### BUG-U04: KV Cache Truncation on Chat Completions

| Field | Value |
|-------|-------|
| **Severity** | Medium |
| **Status** | Open upstream ([#11970](https://github.com/ggml-org/llama.cpp/issues/11970)) |

KV cache sometimes truncated incorrectly during `/v1/chat/completions`. Could interact with compaction by compacting an already-truncated cache.

---

## Upstream Compatibility Verification

We verified compatibility with 6 upstream KV cache changes before shipping:

| Upstream Issue | Status | Verification |
|---------------|--------|-------------|
| [#10873](https://github.com/ggml-org/llama.cpp/issues/10873) KV cache defrag corruption | Safe | defrag removed upstream, no compaction code calls defrag |
| [#12695](https://github.com/ggml-org/llama.cpp/issues/12695) KV guard refactor | Compatible | fork uses current post-refactor API |
| [#13194](https://github.com/ggml-org/llama.cpp/issues/13194) SWA KV cache support | Compatible | SWA correctly rejected at runtime |
| [#17450](https://github.com/ggml-org/llama.cpp/issues/17450) Unified KV buffer | Compatible | all tests use `kv_unified=true` |
| [#12253](https://github.com/ggml-org/llama.cpp/issues/12253) Shift/defrag correctness | Safe | shift guard prevents interaction |
| [#11213](https://github.com/ggml-org/llama.cpp/issues/11213) KV cells unified | N/A | decomposed into #12695 and #13194 |

---

## Security Patches Synced

| Date | Upstream PR | Description |
|------|------------|-------------|
| 2026-03-23 | [#20908](https://github.com/ggml-org/llama.cpp/pull/20908) | RPC remote code execution patch — critical security fix synced same day |
