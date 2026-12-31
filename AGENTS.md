# AGENTS.md — modelai-llama.cpp

This file provides context for AI agents (Claude Code, Codex, Gemini, etc.) working on this repository.

## Repository

Production fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) adding KV cache compaction via Attention Matching ([arXiv:2602.16284](https://arxiv.org/abs/2602.16284)).

**Stable branch:** `modelai-main`

## Build

```bash
cmake -B build -DGGML_METAL=ON
cmake --build build --config Release -j$(sysctl -n hw.ncpu)
ctest --test-dir build -L 'main|behavior' -LE 'model|python' --output-on-failure
```

## Code Conventions

- Follow llama.cpp style: C-style C++, minimal STL, GGML for tensor ops
- No external dependencies (cmake-only builds)
- Use `LLAMA_LOG_INFO/WARN/ERROR` for logging
- Prefix compaction functions with `llama_kv_compact_`
- All solver math in fp32; cast to model dtype for KV storage
- Commit style: short imperative messages, prefix `kv-compact:` for compaction work

## Review Protocol

The full protocol is [`docs/review-standards/hostile-review-protocol.md`](docs/review-standards/hostile-review-protocol.md). This section summarizes it; where they differ, the protocol wins. Upstream syncs also follow its Appendix B.

All code entering this repo is reviewed using an adversarial, failure-seeking review protocol. The reviewer's job is to try to break the code, not confirm it looks reasonable. If there is any plausible correctness bug, the review must FAIL.

### Review Discipline

- Review the full diff, not just the edited lines.
- Review surrounding code, direct callers/callees, persistence paths, logging paths, and the tests that claim to cover the slice.
- If something looks suspicious, inconsistent, or "probably conventional," treat it as a bug until disproven with a concrete trace.
- Do not treat "tests pass", "the parameter is wired through", or "the happy path works" as evidence of correctness.
- If you did not explicitly try to break the change, you did not finish the review.

### Mandatory Sections (all 13 required)

1. **Scope Gate** — What is in/out of scope. Flag scope leaks.
2. **Spec Match** — Implementation matches stated intent. Flag drift between comments, signatures, and behavior.
3. **Contract Boundary Check** — Caller/callee assumptions match. Preconditions enforced. Postconditions hold.
4. **Concrete Traces** — Walk real numbers through the code:
   - Production trace (dominant real-world case)
   - Boundary trace (smallest/threshold inputs)
   - Adversarial trace (hostile case designed to break the code)
   - Integer arithmetic trace (every division, modulo, stride)
   - Output payload trace (when returning/emitting/persisting values)
   - Cross-layer value trace (when values cross API/service/adapter/store boundaries)
   - Security trace (when applicable)
   - Concurrency trace (when applicable)
5. **Multi-Variant Model Trace** — Trace through different architectures (GQA, iSWA, hybrid).
6. **State-Machine Trace** — Before/after/failure/rollback states for persistent mutations, plus restart/resume trace for durable or sessioned behavior.
7. **Unsupported / Precondition Audit** — Every assumption listed: enforced, documented, or undocumented.
8. **Test Reality Check** — Tests cover production + boundary cases, would catch identified failures, and every Critical or Major finding gets a regression test.
9. **Disprove-It Pass** — Assume one bug exists. Systematically try to find it. Mandatory before PASS.
10. **Dependency Check** — License, CVEs, version pinning.
11. **Performance Regression Check** — Before/after for hot path changes.
12. **Cross-Repo Contract Check** — Producer/consumer match for shared interfaces.
13. **Pass Bar** — PASS only if no plausible production bug remains after all traces.

### Pre-Commit Requirement

Before any meaningful code or behavior change is committed:
1. the implementing session MUST complete a hostile self-review using this repo's adversarial review standard
2. all findings from that self-review MUST be fixed (Critical, Major, and in-scope Minor)
3. validation MUST be rerun after those fixes
4. for risky, stateful, async, protocol, persistence, cross-repo, or security-sensitive slices, external hostile review is required before the next slice proceeds

### Severities

| Severity | Meaning | Blocks PASS? |
|----------|---------|--------------|
| Critical | Data corruption, security, crash | Yes |
| Major | Correctness bug, wrong results | Yes |
| Minor | Suboptimal but correct | Yes: in-scope Minor findings are fixed in the same cycle |

## Key Documentation

- `docs/kv-compaction-algorithm.md` — Algorithm overview
- `docs/kv-compaction-integration.md` — File map and architecture support matrix
- `docs/BUGS-AND-FIXES.md` — All bugs found, fixed, and tracked
- `docs/UPSTREAM-SYNC.md` — Upstream sync process and verification
- `docs/benchmark-fork-vs-upstream.md` — Performance comparison

## Support Matrix

**Supported:** Standard causal models, ALiBi, iSWA (base layers), hybrid SSM+attention and hybrid iSWA (attention layers, standard RoPE), IMROPE text-only (Qwen3.5/3.6), quantized K (Q8_0, Q4_K), F32 KV cache, parallel slots on a shared (unified) cache, compaction from `p0 > 0`

**Unsupported:** Flash attention with non-zero beta, M-RoPE (Qwen2-VL, GLM4), pure recurrent (Mamba/RWKV), SWA sub-cache

**Refused by the gate** (`compaction_unsupported_reason()`): `swa_cache`, `mrope_positions`, `scaled_kv_type` (FP8 KV), `k_only_cache` (MLA: DeepSeek2/V3, Kimi-K3, Mistral4, GLM-5 Next), `relative_position_bias` (Inkling2, T5), `ngram_token_history` (PLE), `qsa_attention` (memory with an indexer cache: Qwen4Exp, Nemochonk), `tensor_split` (`-sm tensor` on several GPUs), `shared_cells` (a draft context on the cells of its target: `gemma4-assistant`), `no_attention_layers` (empty base cache). `test-kv-compact-archs` (main gate) checks the logits of every generated model that the gate accepts, and has the list of those that it refuses; `test-kv-compact-beta-units` checks that beta reaches attention.

**Semantics** (docs/kv-compaction-integration.md, Replaced Range, Masking and Reclaim): the compacted tokens stand for `[p0, live_suffix_pos0)`; the cells of that range are masked until a reclaim frees them (in place on a shared cache), one compacted sequence can share a ubatch on a unified cache, and `select` keeps the earliest positions of the range (recent context survives only in the live suffix). A state load replaces live cells and compacted tokens together, and a load that fails clears only what it was about to replace: a context checkpoint that fails leaves the rest of the sequence (`test-kv-compact-state-load`); a compaction waits for a draft context that reads the cells (`test-kv-compact-draft`). Sequence operations keep that meaning (`test-kv-compact-seq-ops`): a removal or a copy never brings back the dropped tokens, a copy adds to its destination, and the replaced positions and the cells that still hide behind them are two sets (`replaced`, `hidden`; state version 4). A copy of a range without a token of the source changes nothing on any memory, and all parts of a hybrid memory take a copy or none does (`test-seq-cp`). A saved state replaces its file only when it is complete, so a save that fails leaves the last good one (`test-state-file`, `test_slot_save_failed.py`). The server reports positions in use, occupied cells, stored compacted tokens and replaced positions as four numbers, and a compaction frees cells, not positions (contract 0.2.0, Compacted Slots in the Server). Every state of a slot has a name that is never used again (`slot_revision`): `/compact` and the slot actions act on the state that a request names or answer 409, and new code that changes the state of an idle slot must call `renew_revision()` (`test_slot_revision.py`). The compacted tokens of a slot are for the conversation that was compacted and for no other, so new code that gives the state of a slot to a request must ask `server_prompt::is_continued_by()` or `get_usable_prefix()` first (`test_compact_other_chat.py`). The memory forgets which tokens were dropped together with the last kept one, so new code that removes a part of the text of a slot must ask `server_slot::has_gap()` for the part that stays (`test_compact_slots.py`). The answers to one request (`n_cmpl`) share the cells of their prompt, so new code that shifts the cells of a slot must ask `shares_cells_with()` for every busy slot first (`test_shared_cells.py`), and a slot that only waits must be able to give up what it holds (`test_many_requests.py`). A compaction method that decodes puts back everything that its decode changes: recurrent state, sliding window, logits, adapters, output kind (`test-kv-compact-archs --decoding`, `test_compact_decoding.py`). The compacted tokens in use have a copy on the device that graphs read, so code that writes to the store directly must call `data_changed()` afterwards. Everything that a later decode needs is allocated before a reclaim frees a cell, so a graph of a new shape needs a saved plan (`src/llama-kv-compact-plans.h`, check with `test-kv-compact-plans`, and `test-kv-compact-memory --random` over all generated models), and `llama_decode()` returns -2 when memory is missing and keeps only the ubatches that were finished (`test-kv-compact-memory`).
