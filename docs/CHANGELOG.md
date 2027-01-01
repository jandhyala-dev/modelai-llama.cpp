# Changelog

Implementation history of KV cache compaction in modelai-llama.cpp, from the first commit on. Each milestone built on the previous, with adversarial review gating every merge.

---

## V0: Foundation (PR-0 through PR-6b)

### PR-0: Fork Setup
- Forked ggml-org/llama.cpp, established `modelai-main` branch
- Added CI workflows (`modelai-ci`, `modelai-server-smoke`, `modelai-perf-smoke`)
- Disabled 21 inherited upstream workflows to prevent CI billing drain

### PR-1: Server Contract and Observability
- `/compact` REST endpoint for triggering compaction
- `/props` response extended with `compacted_prefix` state
- Prometheus gauges: `llamacpp:modelai_active_n_kv_total`, `llamacpp:modelai_active_n_kv_max`, `llamacpp:modelai_sequence_state_bytes_total`

### PR-2: Compacted-Prefix Memory Architecture
- Per-sequence compacted-prefix store inside `llama_kv_cache`
- Per-layer compacted payloads (K, V, beta)
- State serialization (save/restore)
- Sequence lifecycle management (copy, clear, remove)

### PR-3: Non-Flash Compacted-Prefix Execution
- Graph construction: prepend compacted K/V/beta tensors to live KV
- Additive `kq_b` (beta) injection for attention bias
- Causal mask column generation for compacted positions
- Non-flash attention path (required for non-zero beta)

### PR-4: Session-State Integration
- Full state serialization (version 1) for compacted prefix
- Save/restore across server restart
- Restore rollback on partial failure

### PR-5a: Live-KV Reclaim
- After compaction, reclaim live KV positions consumed by the compacted prefix
- Position-based `seq_rm()` for safe removal
- Shift guard: reject reclaim when KV shift is pending

### PR-5b: Solver Pipeline
Pure C++ dense fp32 solver for Attention Matching (arXiv:2602.16284):
- **NNLS beta fitting** — Projected Gradient Descent with lstsq+clamp fallback
- **Least-squares V fitting** — 3-tier cascade: LAPACK `sgels`, Cholesky, aggressive Cholesky
- **Top-k selection** (`select`) — Attention-score-weighted position selection, zero beta, flash-compatible
- **OMP selection** — Orthogonal Matching Pursuit with progressive schedule and drop-key refinement
- **Score aggregation** — 4 modes (SUM, RMS, MAX, MEAN) + optional 1D avgpool smoothing
- **Spectral ridge scaling** — Power iteration for regularization parameter
- **NEON-optimized** dot product for Apple Silicon
- Zero external dependencies

### PR-6: Coverage Expansion
- **Flash attention with zero-beta** — Zero-beta layers use flash attention; non-zero use standard path
- **OMP key selection** — Greedy residual correlation with cached selection order
- **Quantized V extraction** — Non-transposed and transposed V with block-aligned offsets (Q8_0, Q4_K)
- **iSWA base-layer support** — Compaction applies to base (non-SWA) cache; SWA sub-cache correctly rejected

### PR-6b: Self-Study Query Generation (21 slices, adversarial-reviewed)
- **cb_eval Q-capture** — Intercept post-RoPE Q tensors during autoregressive generation
- **GQA regrouping** — Map Q heads to KV heads with correct stride
- **Q subsampling** — Configurable max queries per KV head
- **Autoregressive generation loop** — Multi-round with configurable temperatures
- **Self-study solver integration** — Full fit pipeline with captured Q
- **Q-capture memory guard** — `max_q_capture_mb` (default 1 GB) with auto-reduce
- **M-RoPE safety guard** — Block compaction on spatial RoPE models (Qwen2-VL, GLM4)
- **Quantized transposed V extraction** — Per-row dequantization with block-aligned kv_size
- **Production workload test** — stories15M quality gate + benchmark harness
- **Long-context benchmark** — 4K-32K, 6 models, CSV output

---

## V1: 15-Model Validation

### Implementation
- **Upstream bug audit** — Verified compatibility with 6 upstream KV cache changes (#10873, #12695, #13194, #17450, #12253, #11213)
- **Per-stage timing instrumentation** — k_extraction, attention_score, selection, v_extraction, kv_write breakdown
- **Server hardening** — Method allowlist, experimental method gating

### Bug Fixes (3 Critical/Major)
- **BUG-I01** (Critical): Nonuniform pipeline catastrophic quality loss at 8K — fallback to `select` when >50% heads masked
- **BUG-I02** (Major): GPU throughput regression at 32K — `ggml_backend_tensor_set()` for backend-agnostic upload
- **BUG-U01** (Major): Gemma3-12B SWA 20x slower than Ollama — runtime warning, model listed unsupported
- **BUG-R01** (Minor): Exception safety in tensor staging — try/catch guards
- **BUG-R02** (Minor): Thread safety of static warning flags — `std::atomic<bool>` with `exchange()`

### Benchmark Results
- **17 models tested** — 15 pass quality gate (cosine >= 0.950 at 2x). The text was one repeated paragraph, so this does not show the quality on real text ([benchmark](benchmark-fork-vs-upstream.md#the-next-token-march-2026))
- **Zero regression** — Average pp512 delta +0.1%, tg128 delta -1.0% (within noise)
- **Best quality:** Qwen3-30B-A3B = 0.999, stories15M = 1.000
- **Incompatible:** Gemma3-12B (SWA performance), GPT-OSS-20B (unknown arch), Phi4-14B (GGML hash set)

---

## V2: Solver Rewrite + MIT Gap Closure

### Gap Analysis
Audited fork against arXiv:2602.16284 reference implementation. Identified 16 gaps (GAP-01 through GAP-16):
- NNLS solver fundamentally different from paper
- Self-study generated 50x fewer queries
- No progressive OMP schedule
- Entropy proxy instead of influence curves

### Implementation (6 phases)
1. **Solver core rewrite** — LAPACK `sgels` QR-based least-squares, 3-tier cascade, MIT-aligned bounds
2. **Query diversity** — Progressive OMP schedule, per-head budget JSON import
3. **Metal GPU solver** — GPU attention scores + XtX assembly (`llama-kv-compact-solver-metal.mm`)
4. **Q-capture memory fix** — BUG-M01: `max_q_capture_mb` guard (4.9 GB → 1.0 GB for Qwen3-14B)
5. **Chunked self-study** — Non-overlapping chunk-and-merge for contexts >8K, zerobeta fallback
6. **Per-layer flash eligibility** — Zero-beta layers use flash; non-zero use standard attention

### Bug Fixes
- **Q/K norm mismatch** (Critical): Per-head Q normalization (cosine 0.710 → 0.988-0.995)
- **3 solver bugs per arXiv review** (Major): Max-shift consistency, beta lower bound, solver stabilization
- **Biased K norm sampling** (Major): Uniform strided sampling instead of first-N
- **F16 mask cast guard** (Major): Non-flash ALiBi models
- **Chunked budget overshoot** (Major): Excess distribution + n_selected cap

---

## V5: Safety, Public API, and Production Hardening

### Sprint 1: Safety + Measurement Foundation
- Crash protection: budget floor (2 tok/head), NaN guard, total budget floor
- PPL benchmark tool (`tools/kv-compact-bench/`, 593 lines)

### Sprint 2: Public C API + Auto-Compaction
- `llama_compact_params`, `llama_compact_default_params()`
- `llama_kv_cache_compact()`, `llama_kv_cache_set_auto_compact()`
- Threshold-triggered auto-compaction with one-shot guard

### Sprint 3: OMP Resilience
- Per-head 5-second timeout with top-k fallback
- OMP >600s on 30B models → graceful degradation

### V4 Features (influence curves + IMROPE)
- **Influence-based per-head budgets** — Entropy-based allocation with influence-curve swap solver
- **IMROPE text-only support** — Qwen3.5, Qwen3.5-MOE safe for compaction. M-RoPE (spatial) correctly blocked
- **is_imrope serialization** — State version 2, survives save/restore and seq_cp

### Bug Fixes
- **Ablation flags dead code** (Major): `--no-beta`/`--no-cv` now functional
- **is_imrope serialization** (Major): Bump to state version 2
- **seq_cp not copying is_imrope** (Major): Flag propagation in sequence copy

---

## Phase 8: Iterative On-Policy + High Compression

### Implementation
- **Iterative on-policy refinement** — Quality-gated convergence: K-as-Q baseline → generate continuation → re-solve with captured Q → repeat until residual plateaus
- **Per-layer sequential on-policy** — Compact layer 0 → generate on-policy Q → compact layer 1 → ... exploits sequential dependency
- **Single-layer refit** — Re-fit beta/V for one layer without re-selecting positions
- **High-compression auto-tuning** — When ratio >= 10x, auto-apply stronger solver parameters
- **Residual reporting** — Mean partition-sum relative error for quality gate decisions
- **Tensor cache invalidation** — `bump_version()` after single-layer refit (since 2026-12-28 `data_changed()`)

### Benchmark Results
- **50x compression** on Qwen3-30B-A3B: cosine 0.9967 for the next token
- Withdrawn on 2026-12-28: 10 of 10 facts recalled at 50x, and 256K of effective context from a cache of 64K. The tests did not show that (`docs/BUGS-AND-FIXES.md`, The Numbers of March 2026 Did Not Show What They Claimed)

---

## Phase D: End-to-End Test Harness

### Implementation
- **Phase D orchestrator** — Automated: start server → fill context → compact → verify → repeat
- **Model registry** — Per-model configs for benchmark automation
- **Aggregation** — Multi-run statistical analysis
- **E2E validation** — Qwen3-8B and Coder-30B verified through full compaction cycles

### Bug Fixes
- **Post-compaction amnesia** (Major): Server forgot conversation after compaction+reclaim
- **Post-compaction crash** (Critical): Stale prompt cache caused crash on next request

---

## OSS Launch Infrastructure

### Engine Test Tiers (8 tiers)
| Tier | Name | Implementation |
|------|------|---------------|
| 1 | Server pytests | `modelai-server-smoke.yml` — fast unit tests in CI |
| 2 | API contract snapshots | `test_api_contract.py` — schema validation against `snapshots/*.json` |
| 3 | Perf regression | `perf-regression-check.py` — speed/RSS/compact latency vs baseline |
| 4 | Quality gate | `test-kv-compact-quality-gate.cpp` — cosine floor, KV survival, state round-trip |
| 5 | Windows CI | `modelai-ci-windows.yml` — MSVC x64 CPU-only build + test |
| 6 | Stress tests | `test-kv-compact-exhaustion.cpp`, `test-kv-compact-parallel-slots.cpp` |
| 7 | ModelAI contract | `test_modelai_contract.py` — /props, /metrics, /compact contract validation |
| 8 | Live dashboard | `update-dashboard-data.py` + `modelai-dashboard.yml` → `history.jsonl` |

Checked on 2026-12-31: tiers 3 and 8 were never finished. The baseline of `perf-regression-check.py` is empty, and no workflow runs the script. The 17 lines of `history.jsonl` are of 2026-03-15 and have no measured value. `modelai-perf-smoke` shows that `llama-bench` and `llama-perplexity` run, it does not compare the speed with anything. So the speed of a new version is measured by hand (`docs/benchmark-fork-vs-upstream.md`).

### CI Workflows (7 active)
| Workflow | Trigger | Purpose |
|----------|---------|---------|
| `modelai-ci` | push, PR | Build + 49 main-label tests |
| `modelai-server-smoke` | push, PR | Server smoke + pytests |
| `modelai-perf-smoke` | push, PR | Performance regression detection |
| `modelai-ci-windows` | push, PR | Windows MSVC build + test |
| `modelai-upstream-sync` | Saturday 2PM PDT | Weekly upstream merge + build + test |
| `modelai-dashboard` | after CI/perf success | Aggregate bench data to history.jsonl |
| `modelai-auto-label` | issues, PRs | Auto-label by path/keyword |

---

## Upstream Sync

### Process
- Weekly CI sync of `ggml-org/llama.cpp:master` into `upstream-sync` branch (Saturday 2PM PDT). By hand since GitHub disabled the workflow for inactivity (`docs/UPSTREAM-SYNC.md`)
- 3 long-lived branches: `modelai-main`, `upstream-master`, `upstream-sync`
- Emergency same-day sync for security patches

### Sync Events
| Date | Commits | Notable |
|------|---------|---------|
| 2026-03-23 | 223 | Metal mul_mv_ext, CUDA bf16 flash attention |
| 2026-03-23 | 2 (emergency) | **RPC RCE security patch** (#20908) |

### Upstream Compatibility
6 upstream KV cache changes verified compatible before V1 ship:
- #10873 (defrag), #12695 (KV guard), #13194 (SWA), #17450 (unified buffer), #12253 (shift/defrag), #11213 (cells unified)

---

## OSS Hardening (Post-Review)

### Review Findings Fixed
- **F7.1-1** (Major): `upstream-sync.yml` now auto-updates `upstream-master` tracking branch
- **P3-F1** (Medium): perf-smoke concurrency group uses `head_ref || ref_name`
- **P3-F2** (Low): Added `permissions: contents: read` to CI and perf-smoke workflows

### Phase 1.b Completion (7 remaining items)
- **m-25**: Centralized `dynamic_cast` cascade into `llama-kv-compact-utils.h` — single point of truth for extracting `llama_kv_cache *` from any memory backend. Updated 13 callers (API, server, bench, 10 test files)
- **m-27**: Shared test helpers (`kv-compact-test-helpers.h`) — `fail()`, `check()`, `cosine_similarity()` extracted from 3 test files
- **m-34**: Unified cosine thresholds (`kv-compact-thresholds.h`) — named constants replace hardcoded magic numbers in 4 test files
- **F-C-13**: Multi-token quality test (`test-kv-compact-quality-multi.cpp`) — validates 8-token continuation after 4x compaction
- **F-C-22**: IMROPE regression test (`test-kv-compact-imrope.cpp`) — 5 sub-tests: flag storage, serialization roundtrip, seq_cp propagation, execution guards
- **F-M-35**: Compile-time guards (`LLAMA_KV_COMPACTION` CMake option) — conditional compilation of all compaction source files, stub API when disabled, internal header guards

---

## A Compaction Is for One Conversation (2026-12-31)

- A new chat no longer misses a part of its text if another one with the same start was compacted. The compacted tokens are a lossy copy of one conversation, and only this conversation goes on from them: a request with all of its messages, the same tools and the same documents, or with its whole text. Every other request computes its text, and can be compacted itself (BUG-I06 in `docs/BUGS-AND-FIXES.md`, the rule in `docs/kv-compaction-integration.md`)
- `/props` has the flag `modelai.capabilities.features.compaction_per_conversation`. A client that compacts has to check it, because older servers have the same contract version
- For clients: a chat loses its compaction if its tools, its documents or one of its messages change, up to the last message before the compaction. The next turn, and another answer to the last message, go on as before. For chats that share a long system prompt, a `p0` at its end keeps it for all of them
- With `--cache-reuse`, `--context-shift` or a compaction method other than `select`, dropped tokens could go missing together with the last kept one: a request ended with error 500, or was answered to a text with a hole. The server computes these tokens now, and a context shift discards them all ("Dropped Tokens Went Missing With the Last Kept One")
- Two defects of upstream in the same part of the server: with cache reuse, a model with a sliding window could read the text that was at a place before ("Cache Reuse Brought Back the Text That Was There Before"), and a refused request with another LoRA adapter left cells that no other chat could get ("A Refused Request With Another Adapter Left Its Slot Full")
- A slot file has a new last part, which names the conversation. Older servers ignore it, and files of older servers can still be loaded. A file of the disk cache with a compacted state has a version of its own, and an older server removes it
- `/compact` for a slot that is compacted already reports the range that the slot has, not the one that the request asks for. With `target_tokens`, `ratio` has no effect any more on the options of the solver methods
- The note of `tested_envelope` in `/props` recommended a ratio of 50, which no measurement supports. It says what was measured now. The other fields are the same
- New tests: `test_compact_other_chat.py`, 16 cases in `test_compact_slots.py`, and the rule in `test-server-component`. `test_compact_random.py` holds random conversations with a server that compacts, and compares the answers with those of a server that keeps nothing (more runs: `COMPACT_RANDOM_SEEDS=100-200`). The hosted check with a real model asks another chat with the same start for the fact that a compaction has dropped

## The Website, and the Quality Numbers of March (2026-12-31)

- [model-ai.org](https://model-ai.org) says what the fork does today. A compaction makes room for the other chats, it gives neither more speed nor a longer context. The site has the measurements of December, what a compaction costs, and what is not tested
- It also says that whole answers failed after a compaction in the tests of March ([the list](benchmark-fork-vs-upstream.md#whole-answers-failed-in-march-2026)), and why the claim of 63% more speed was wrong: the speed before the compaction had been measured while the GPU was still reading the prompt
- New comparison with unmodified upstream: 0.02 to 0.07 ms more for each token
- Withdrawn: a similarity of 0.946 to 0.999 over 15 models. The text of that test was one paragraph again and again. The documents and the site have the values on real text, 0.838 to 0.9996 at ratios of 2 to 8 with one model (`docs/BUGS-AND-FIXES.md`, The Numbers of March 2026 Did Not Show What They Claimed)
- The page about the paper presented three mistakes of the fork's first solver as mistakes of the paper. It says now whose they were
- Whole answers of real models, for the first time since March: [three questions about one chat](benchmark-fork-vs-upstream.md#three-questions-about-one-chat-2026-12-31) with five models, and [the summary that had failed](benchmark-fork-vs-upstream.md#the-summary-of-march-again-2026-12-31) with two. The models know what was kept and not what was dropped. The summaries are no longer empty, but they leave out what was dropped without saying so
- The site names the pull requests of others whose changes the fork uses
- New test: a chat gets its next answer while another one writes, because a compaction freed its cells (`test_compaction_makes_room_for_a_chat_that_runs_next_to_it`)
- The hosted check with a real model compacts now, and reads the answers (`tools/server/tests/smoke_compact.py`). Before, its compaction changed nothing
- Found while the pages were checked: a new chat could miss a part of its text if another one with the same start was compacted. Fixed, see above

## Compacted Tokens on the Device, and Checks That Run (2026-12-28)

Details and commits are in `docs/BUGS-AND-FIXES.md`.

- A token after a compaction takes about as long as before it. The compacted tokens were copied to the device again for every token, for every layer, and no graph was used twice: with 4,086 kept tokens a token took twice as long. They are tensors of the cache now, uploaded once. `docs/benchmark-fork-vs-upstream.md` has the numbers
- A compaction allocates all the memory that the kept tokens will need before it frees a cell, and fails without a change if there is none. Before, the next decode could fail, and with it every running request
- The weights of the solver methods are one row for each head and layer. They had one for each token of a ubatch: 8.6 GB for 4,096 kept tokens of an 8B model
- `llama_decode()` returns -2 when the memory for its graphs or for a pending K-shift is missing. It threw an exception, or went on with the keys of the old positions. Only ubatches that were finished before stay in the cache, and the next decode tries again
- A compute buffer that could not grow no longer stops the process, neither at the next graph of a draft context nor at a ubatch without outputs. An input that no operation reads no longer overwrites others when it becomes larger. All three are defects of upstream
- A compacted sequence that was merged from two can be saved and loaded (library only)
- Windows: a save works while another program reads the old file. The new file keeps the access list of the old one
- Defects of upstream, fixed by the fork: several answers to one request do not begin with the same token when the backend samples (`--backend-sampling`), a chat gets its probabilities while another one samples in the backend, Kimi Linear starts with `--no-kv-unified` and 3 slots, CogVLM begins its answer with the right token, PLaMo 2 keeps several chats apart, a ubatch has no token too many if there are more chats than tokens in it (upstream pull request 35230), Intel processors with AMX compute the right numbers for weights with 32 inputs and for several matrices in a tensor (the latter is upstream pull request 29671), and Metal no longer stops if a model uses 3, 7 or another number of experts that has no kernel
- The hosted checks run what they promise: the server tests on Linux, also with sampling in the backend, and the library tests on Linux, Windows and a Mac. The step for the server tests had never run one
- Three claims from March 2026 are withdrawn: +63% decode speed after a compaction, 256K of effective context from a cache of 64K, and 10 of 10 facts recalled at a compression of 50x
- New test: `test-kv-compact-memory` (eight models and the MoE cache) runs on a device whose allocations fail one after the other, checks that a decode needs no memory that was not reserved, also with random ubatches in random contexts, and compares the logits. `test-kv-compact-plans` tries every small ubatch against the plans that a context saves. `test-cpu-buffer-types` compares the special kernels of the processor (AMX, repacked weights) with the normal ones. Extended: `test-alloc` (saved plans, buffers that could not grow, inputs that nothing reads), `test-seq-cp` (16 models), `test-llama-context` (several chats in a ubatch), `test-batch-alloc`, `test-kv-compacted-prefix` (20,000 random operations), `test-state-file` (Windows), `test-backend-ops` (each number of experts from 1 to 24), `test_shared_cells.py`

## The Right Conversation, and Compaction Methods That Decode (2026-12-28)

Details and commits are in `docs/BUGS-AND-FIXES.md`.

- Every state of a slot has a name that is never used again (`slot_revision`). A completion returns it, and `/compact` and the slot actions act on exactly this state or answer 409 and change nothing. A client that does not send it gets the old behavior. `/props` has the flag `modelai.capabilities.features.slot_revision`; the contract version stays 0.2.0, because fields were only added
- `/compact` and the slot actions refuse a slot number that is not an integer. It named some slot: `"id_slot": "1"` was slot 0, `1.5` was slot 1
- A decision (`/v1/systemone`) evaluates its whole prompt when its slot is compacted
- `self_study`, `chunked_self_study`, `on_policy`, `sequential_on_policy` and `context_prefill` work on every slot, leave the recurrent state, the sliding window and the other slots as they were, and are 7 to 9 times faster on a small model. The server still allows only `select` by default
- `/compact` refuses parameters of a wrong type or out of range. `/compact` and `llama_kv_cache_compact()` return the number of tokens that are kept, not the target
- `LLAMA_COMPACT_CONTEXT_Q_CAPTURE` is removed, it had no effect on a compaction
- The server README documents `POST /compact` and `slot_revision`
- A chat that is shorter than the sliding window of its model (Gemma 3 and 4 and others) goes on from what its slot holds. Every turn computed the last reply again (upstream pull request 35292)
- A context checkpoint that fails to load leaves the rest of its sequence, so an older checkpoint still works. The fork removed the whole sequence since 2026-12-25; only programs that use the library could get there (upstream pull request 34974)
- `/compact` answers 501 with the reason `no_kv_cache` for a model without attention and for the sparse-attention caches. It was a 500
- Defects of upstream, fixed with the changes of open upstream pull requests: cache reuse is off for recurrent and hybrid models, where removed text came back in the answers (34757); a shift does not multiply the cached keys by the RoPE magnitude factor again (36012, which upstream has merged since); a request with several answers does not end all others when a batch is decoded in parts (35577); several questions about an image do not stop a server with a non-causal decision model (35597)
- Defects of upstream, fixed by the fork: a context shift or cache reuse does not move the text of another answer to the same request, and the old text in slots that wait gives its cells to a request that needs them, instead of an error for every running request
- New tests: `test_slot_revision.py`, `test_compact_decoding.py`, `test_prompt_reuse.py`, `test_shared_cells.py`, `test_many_requests.py` (8 clients on a cache that is too small for them), `test-kv-compact-archs --decoding`, `test-llama-archs --kv-shift` in the main gate, a server that is killed during a save, embeddings and decisions next to a compacted slot, checkpoints that are cut off on all ten kinds of memory. The harness of the server tests refuses a port that another server holds (`test_harness.py`)
- 32 upstream commits, among them BF16 activations (`--act-type`), top-k straight from the logits, and a prompt cache that saves a conversation before another one takes its slot. `llama_context_params` has a new field (`type_act`), so programs that link the library must be compiled again. Clients of the server are not affected

## Safe Saves and Copies on Hybrid Models (2026-12-26)

After the independent review of `996427333` (FAIL, findings R1 and R2). Details and commits are in `docs/BUGS-AND-FIXES.md`.

- A state file or a slot file is replaced only when its new version is complete and on the disk. A save that fails says so and leaves the last good file. The directory must be writable and have room for both versions
- `llama_memory_seq_cp()` with a range that has no token of the source changes nothing, on every memory. A recurrent state is copied only with the last token of its sequence. All parts of a hybrid memory take a copy or none does
- A copy of a sequence whose last tokens were taken back (speculative decoding on a recurrent state) goes on like its source, and can be saved
- New tests: `test-seq-cp`, `test-state-file`, `test_slot_save_failed.py`
- The contract version stays 0.2.0: no field changed. A failed save answers 500 where it could answer 200

## Sequence Operations, Server Contract 0.2.0 and Upstream Fixes (2026-12-25)

After the independent review of `660f7c105` (FAIL, findings F1 to F4 and C1 to C6). Details and commits are in `docs/BUGS-AND-FIXES.md`.

### Compacted Sequences
- The store keeps the replaced positions and the positions whose cells are still hidden as two sets (`llama_pos_set`). After `seq_rm`, `seq_cp`, `seq_keep`, `seq_add` and `seq_div` a compacted sequence attends to what an uncompacted cache would hold without the dropped tokens
- A copy adds to its destination, and a copy of nothing changes nothing
- Saved states are version 4. Versions 2 and 3 still load

### Server Contract 0.2.0
- `/slots`: `logical_tokens` (the positions in use, also under the older name `active_n_kv`), `cells`, `compacted_tokens`, `active_n_kv_compacted` (the replaced positions)
- `/props`: `endpoint_compact`, `compacted_prefix.endpoint_enabled`, `compacted_prefix.active`
- `/compact`: `applied`, `outcome`, `range`, and the numbers of the slot before and after
- `save_restore.validated_for_compacted_path` is true
- A compaction frees cells and compute, not positions: a slot still ends at its context size

### Tool Calls
- A streamed tool call whose argument the model wrote as stringified JSON no longer ends with `Invalid diff` (Gemma 4, Qwen2.5, Qwen3.5, Muse). The argument is coerced to the type of the schema in every parse of the message, so the stream and the complete answer carry the same bytes. While such an argument is generated the client receives nothing, then the value in one piece

### Upstream Defects Fixed in the Fork
- Sliding window with several ubatches in one decode call (Gemma 3 and 4, EXAONE 4)
- `pos_div()` sign, a state saved while a K-shift or a copy waits, a slot file that is cut off, a failed load of an iSWA or hybrid memory, `seq_keep` with one stream per sequence, a K-shift stopped by the abort callback, the idle timer of the server queue
- A copy of nothing (`llama_memory_seq_cp()` with an empty range, or of a part of a sequence that has no state) no longer empties its destination where a stream or a recurrent state is copied as a whole
- `ggml_set` and `ggml_acc` on Metal with rows of more than 1024 values, a failed buffer reservation that left a freed pointer (`ggml-alloc.c`), Chameleon on a prompt longer than one ubatch, PLM with flash attention

### Tests
- New: `test-kv-compact-seq-ops`, `test-kv-cache-ubatches`, `test-llama-archs-chameleon`, `test-llama-archs-plm`, `test_compact_props_tell_that_the_route_is_off`, `test_hybrid_slot_counts_positions`
- Extended: `test-kv-compact-shared-cache`, `test-kv-compact-state-load`, `test-kv-compacted-prefix`, `test-kv-compacted-prefix-exec`, `test-chat`, `test-backend-ops`, `test-alloc`, `test_compact.py`

---

## By the Numbers

| Metric | Value |
|--------|-------|
| Fork-specific commits | More than 370 without merges (2026-12-28), 114 of them with "fix" in the subject |
| Bugs | 124 entries in `docs/BUGS-AND-FIXES.md` |
| Real models that ran with a compaction | 15 (March 2026) |
| Architectures supported | 5 (standard, iSWA, hybrid, hybrid-iSWA, IMROPE) |
| Compaction methods | 10 (`docs/kv-compaction-algorithm.md`) |
| Similarity of the next token on real text (cosine) | 0.838 to 0.9996 (Qwen3-8B at ratios 2 to 8, March 2026) |
| Decode speed after a compaction | 91 to 104% of the speed before it (2026-12-28, `docs/benchmark-fork-vs-upstream.md`) |
| Tests (2026-12-31) | 126 in the main gate, 25 that download a model, 3 with Python, and 52 files of server tests |
| Engine test tiers | 6 of the 8 planned: no comparison of the speed, no dashboard |
| CI workflows | 9 in the tree, 6 active on GitHub (`docs/UPSTREAM-SYNC.md`) |
| Adversarial review rounds | Every merge gated |
