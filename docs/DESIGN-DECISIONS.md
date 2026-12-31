# Design Decisions

Key architecture and implementation decisions in modelai-llama.cpp, with rationale. Each decision was made deliberately and validated through adversarial review.

---

## 1. Compacted prefix lives inside `llama_kv_cache`, not as a separate system

**Decision:** All compaction state is a sidecar inside the KV cache abstraction, not a standalone module.

**Why:** The KV cache already owns sequence lifecycle (copy, clear, remove), position tracking, and memory allocation. A separate system would need to mirror all of this, creating synchronization bugs. By living inside `llama_kv_cache`, the compacted prefix inherits save/restore, sequence operations, and memory management automatically.

**Trade-off:** The KV cache struct is more complex. But the alternative — a parallel state manager — would be far more error-prone.

---

## 2. `select` pipeline is the production default, not `solver`

**Decision:** The solver pipeline (full beta + V fitting) is excluded from the production allowlist. `select` (the earliest positions of the range, zero beta) is the default.

**Why:** The solver produces cosine similarity of -0.174 to 0.906 on GQA models — below the 0.95 threshold and sometimes negative. `select` achieves 0.946-0.999 across 15 models. The solver is also 200-750x slower (39-48s vs 62-185ms). These cosines are from a repeated paragraph. On real text (Qwen3-8B, 3,276 tokens, 2026-03-12) `select` had 0.82 to 0.97 and the solver 0.34 to 0.81, before its fixes of the same day. Neither has been measured on real text since.

**When solver is used:** Self-study and on-policy pipelines use the solver for beta/V fitting, but only after position selection is locked in. The solver is never used for production position selection on GQA models.

---

## 3. All solver math in fp32

**Decision:** Query extraction, attention scoring, NNLS fitting, and V fitting all run in fp32. Results are cast to model/cache dtype only when written to the compacted prefix store.

**Why:** The matrix sizes are small (t ~32-256 selected positions per head). fp32 is fast enough at these sizes, and mixed-precision artifacts in the NNLS solver (which involves divisions, norms, and iterative updates) would be hard to debug. Beta especially must stay fp32 — it's an additive bias to log-space attention scores, so quantization noise would change which tokens get attended to.

---

## 4. No external dependencies for the solver

**Decision:** Pure C++ dense solver. No LAPACK requirement for V0. LAPACK `sgels` added as optional in V2 (via Accelerate framework on macOS).

**Why:** llama.cpp's build system is cmake-only with zero mandatory external dependencies. Adding a LAPACK requirement would break builds on Android, RISC-V, and embedded platforms. The matrix sizes (t × d_head, typically 32-256 × 128) are small enough that dense C++ solvers with Cholesky decomposition perform well.

**V2 addition:** LAPACK `sgels` added as the preferred path for QR-based least-squares (higher numerical stability at high compression), with Cholesky as fallback when LAPACK is unavailable.

---

## 5. Shared position schedule across heads

**Decision:** One logical-position array per sequence (not per-head). Per-layer and per-KV-head fitting uses this shared schedule.

**Why:** Simplifies the compacted prefix store — one position array instead of n_heads position arrays. The `select` pipeline keeps the same earliest positions for every head, so positions are shared by design. Per-head position selection (as in nonuniform) still uses the shared array after union truncation.

**Trade-off:** Nonuniform per-head budgets must union-truncate to a shared set, which can cause quality loss when head selections are highly disjoint (BUG-I01 fallback mitigates this).

---

## 6. A second copy of the compacted tokens on the device

**Decision (2026-12-28):** The K, V and weights of a compacted prefix that is in use are tensors of the cache, in the memory where the cells are. They are uploaded once after a change, and the graphs read them there. The store in the memory of the host stays the copy that all operations change.

**Why:** The first version let the graph read the memory of the host (`dst->data = staging_buffer`), which made decode 3.4x slower than baseline at 32K (BUG-I02). The second one made them inputs of the graph, uploaded with `ggml_backend_tensor_set()` for every ubatch, and no graph could be used again. That still doubled the time of a token at 4,086 compacted tokens and four layers of the size of an 8B model (+104%). With tensors that stay, the same token takes 10% longer than before the compaction.

**Trade-off:** The compacted tokens take memory twice, on the host and on the device: 128 KiB each per token for an 8B model in F16. Dropping the copy on the host would need every operation (copy, removal, state) to read the device. Putting the compacted tokens into the cells that a reclaim frees would need no second memory and no join in the graph, but a compacted token would then use a cell, which changes the numbers that the server reports.

---

## 7. All memory before the first freed cell, and one plan for each kind of graph

**Decision (2026-12-28):** A compaction allocates the tensors and the compute memory of everything that a later decode needs before a reclaim frees a cell, and fails if it cannot. The context saves the allocation plan of the largest graph of each kind (with and without compacted tokens, with weights, for all chats and for a single one) and uses it for the smaller ones.

**Why:** A decode that finds out that the memory is missing comes too late: the server ended all requests with "Compute error.", and the cells were gone. Reserving only the largest graph is not enough, because a small graph in a plan of its own can need more. Saved plans also mean that chats with and without compacted tokens can take turns without a new plan each time.

**Trade-off:** A change of the fork in `ggml-alloc.c` and `ggml-backend.cpp` (about 140 lines with comments), which every upstream sync has to keep. The alternative is a scheduler for each kind of graph, all in the same compute buffers (`ggml_backend_sched_new_child()`). It needs no change in ggml, but every scheduler has tables for the largest graph, and each place of the context that uses the scheduler has to know which one has the current graph. Upstream's open pull request [#31156](https://github.com/ggml-org/llama.cpp/pull/31156) goes this way. If it is merged, it can probably replace the saved plans.

---

## 8. Per-layer flash attention eligibility

**Decision:** Each layer independently decides flash vs standard attention based on whether its compacted prefix has zero beta.

**Why:** Flash attention cannot handle additive `kq_b` (beta) bias. Zero-beta layers (from `select` pipeline or solver layers with near-zero betas) can safely use flash. Non-zero-beta layers must use standard attention. Per-layer eligibility maximizes flash usage — in practice, most layers have zero beta with the `select` pipeline.

---

## 9. M-RoPE blocked, IMROPE text-only allowed

**Decision:** Compaction is blocked on M-RoPE models (Qwen2-VL, GLM4) but allowed on IMROPE text-only models (Qwen3.5, Qwen3.5-MOE).

**Why:** M-RoPE encodes spatial position (x, y, t) into the rotary embedding. Compaction assumes 1D position ordering — merging spatial positions would produce nonsensical attention. IMROPE is a text-only variant that uses standard 1D positions for text tokens; the `is_imrope` flag distinguishes safe text-only batches from spatial batches.

---

## 10. Quality gate for iterative on-policy

**Decision:** Iterative on-policy refinement stops when the solver residual doesn't improve by at least 0.5% between iterations.

**Why:** The solver residual (partition-sum relative error) is a cheap proxy for fit quality. If it doesn't decrease, further iterations are generating Q from a fixed point of the compacted representation — the Q distribution has converged and won't change. This prevents wasting compute on non-improving iterations.

---

## 11. State serialization with version bumps

**Decision:** Compacted prefix state has an explicit version number (currently version 2). New fields require a version bump.

**Why:** Save/restore must work across server restarts and potentially across binary versions. Version 1 stored positions, K, V, beta. Version 2 added `is_imrope` flag. The reader checks the version and knows exactly which fields to expect.

---

## 12. One-shot guard for auto-compaction

**Decision:** Auto-compaction fires once when the threshold is crossed, then disables itself until the next reclaim cycle.

**Why:** Without the guard, compaction could trigger a retry loop: compact → reclaim → fill → compact → reclaim → ... The one-shot guard ensures each fill cycle gets exactly one compaction attempt.

**Status (2026-12-31):** Only the server has this code, and it needs a program that calls `llama_kv_cache_set_auto_compact()` on its context. No option of the server does, and `llama_decode()` does not compact by itself.

---

## 13. Merge-based history for `modelai-main`

**Decision:** Upstream syncs use merge commits (not rebase) into `modelai-main`.

**Why:** Merge commits preserve the exact point where upstream entered the product branch. This makes `git log --first-parent` show a clean timeline of fork milestones with merge points clearly marked. Rebase would flatten the history, making it impossible to tell which commits came from upstream vs fork.

---

## 14. Adversarial review protocol for every merge

**Decision:** No code enters `modelai-main` without passing a 13-section adversarial review with concrete traces and a disprove-it pass.

**Why:** KV cache compaction touches attention computation — the core of transformer inference. A subtle bug (wrong index, truncated division, stale state) produces silently wrong output, not a crash. The review protocol requires walking real numbers through the code, testing boundaries, and actively trying to break it. This caught 18 Critical/Major bugs that would have shipped otherwise.

See `AGENTS.md` for the full protocol.
