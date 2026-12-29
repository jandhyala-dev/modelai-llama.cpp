# modelai-llama.cpp — Highlights

One-page summary for the GitHub README.

---

## What It Is

Production fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) adding **KV cache compaction** via Attention Matching ([arXiv:2602.16284](https://arxiv.org/abs/2602.16284)).

Instead of truncating or evicting old context, compaction compresses the KV cache into a smaller learned representation that preserves attention behavior. The model produces near-identical outputs after compaction.

---

## Key Numbers

| Metric | Value |
|--------|-------|
| **Quality** | 0.946–0.999 logit cosine similarity of the next token across 15 models (`select`, March 2026) |
| **Decode speed after a compaction** | 91 to 104% of the speed before it (December 2026) |
| **Baseline overhead** | None — the fork matches upstream's decode speed within 2% (March 2026) |
| **Models validated** | 17 tested, 15 pass the quality gate (March 2026) |
| **Architectures supported** | Standard, iSWA, hybrid SSM+attention, hybrid-iSWA, IMROPE |

---

## How Compaction Works

```
A conversation of 32K tokens → compact the first 28K at 4x → 7K kept tokens + 4K live cells
The cells of the 28K are free for other conversations that share the cache
```

1. **Select** key positions: `select` keeps the earliest positions of the range, the solver pipelines score them
2. **Fit** optional additive bias (beta) and compressed values (V)
3. **Prepend** the kept tokens to the live cells during attention
4. **Reclaim** the cells that they replace

A compaction frees cells, not positions: the conversation still counts with its full length against the context size of its slot, and a compacted sequence cannot be compacted again.

The `select` pipeline (production default) uses no beta, so it works with flash attention. Quality: 0.997–0.999 for Qwen3-8B across all tested configurations.

---

## Benchmark Highlights

### Decode Speed After a Compaction (2026-12-28)

| Compaction | Tokens kept | ms per token, before → after |
|---|---|---|
| 2,048 tokens at ratio 2, context of 4,096 | 1,014 | 5.2 → 5.6 (+7%) |
| 8,192 tokens at ratio 2, context of 16,384 | 4,086 | 6.0 → 6.7 (+10%) |
| 8,192 tokens at ratio 8 | 1,022 | 5.9 → 5.7 (−4%) |
| 8,192 tokens at ratio 2, no flash attention | 4,086 | 8.1 → 8.9 (+10%) |
| 8,192 tokens at ratio 8, `solver` with weights | 1,022 | 6.0 → 6.2 (+4%) |

A random model with four layers whose attention has the size of that of Llama 3 8B, Apple M2 Pro. The version before took 26% to 104% longer.

Details: [benchmark-fork-vs-upstream](benchmark-fork-vs-upstream.md).

### Quality Heat Map (Select Pipeline, March 2026)

| Model | 4K/2x | 4K/4x | 4K/8x | 8K/2x | 8K/4x | 8K/8x |
|-------|-------|-------|-------|-------|-------|-------|
| Qwen3-8B | 0.999 | 0.999 | 0.997 | 0.999 | 0.998 | 0.997 |
| Qwen3-30B-A3B | 0.999 | 0.999 | 0.999 | — | — | — |
| Qwen3-14B | 0.995 | 0.996 | 0.992 | 0.999 | 0.997 | 0.973 |
| DeepSeek-R1-14B | 0.999 | 0.998 | 0.993 | — | — | — |

### Fork vs Upstream vs Ollama (Baseline, No Compaction, March 2026)

| Model | modelai (t/s) | upstream (t/s) | ollama (t/s) |
|-------|--------------|----------------|-------------|
| Qwen3-8B | 30.4 | 30.1 | 29.2 |
| Qwen3-14B | 17.1 | 17.4 | 16.7 |
| Qwen3-30B-A3B | 52.8 | 51.8 | 46.7 |

Two claims of earlier versions of this page are withdrawn: up to 63% more speed after a compaction, and 256K of effective context from a cache of 64K. The measurements did not show them, see "The Numbers of March 2026 Did Not Show What They Claimed" in [BUGS-AND-FIXES](BUGS-AND-FIXES.md).

---

## What We Built (Implementation Scale)

- **7 compaction pipelines:** select, solver, OMP, self-study, chunked, on-policy, sequential
- **Pure C++ solver:** NNLS beta fitting, least-squares V, Cholesky decomposition, NEON-optimized — zero external dependencies
- **Metal GPU acceleration:** Attention score + XtX assembly on Apple Silicon
- **Public C API:** `llama_kv_cache_compact()`, `llama_kv_cache_set_auto_compact()`
- **Full state persistence:** Compacted prefix survives save/restore (state version 4; versions 2 and 3 still load)
- **Auto-compaction:** Threshold-triggered with one-shot guard
- **Per-layer flash hybrid:** Zero-beta layers use flash attention, non-zero use standard
- **5 architecture support:** Standard, iSWA (base layers), hybrid SSM+attention, hybrid-iSWA, IMROPE text-only
- **Quantized K cache:** Q8_0, Q4_K extraction with block-aligned dequantization
- **Crash protection:** Budget floor, NaN guard, OMP timeout with fallback, memory budget guard

---

## Quality Assurance

- **119 documented bugs** with root cause, fix and test ([BUGS-AND-FIXES](BUGS-AND-FIXES.md))
- **17 models tested** — 15 pass the 0.95 cosine quality gate
- **126 tests in the main gate** and 50 files of server tests (2026-12-28)
- **8 engine test tiers** — pytests, API snapshots, perf regression, quality gate, Windows CI, stress tests, contract tests, live dashboard
- **6 upstream KV cache changes** verified compatible before shipping
- **5 current upstream/runtime issue clusters fixed locally in the fork** — `#20260`, `#21384`, `#21450`, `#21919`, `#21831/#21903`
- **RPC RCE security patch** synced same-day from upstream
- **Weekly upstream sync** — by hand, with a review of every merge ([UPSTREAM-SYNC](UPSTREAM-SYNC.md))
- **Every merge gated** by 13-section adversarial review with concrete traces

---

## Supported Models

**Validated (cosine >= 0.950):**
Qwen3-8B, Qwen3-14B, Qwen3-30B-A3B, Qwen3-Coder-30B-A3B-1M, Qwen2.5-7B, Qwen2.5-14B, DeepSeek-R1-14B, DeepSeek-R1-1.5B, Granite3.1-Dense-8B, Aya-Expanse-8B, Llama-3.2-3B, SmolLM2-1.7B, stories15M, Yi-1.5-6B, Phi-3-mini-4k

**Unsupported:**
Gemma3-12B (upstream SWA bug), Qwen2-VL (M-RoPE spatial), GLM4 (M-RoPE), Mamba/RWKV (pure recurrent, no KV cache)

---

## Documentation

| Document | Description |
|----------|-------------|
| [CHANGELOG](CHANGELOG.md) | Full implementation history: V0 → V1 → V2 → V5 → Phase 8 |
| [DESIGN-DECISIONS](DESIGN-DECISIONS.md) | 14 architecture decisions with rationale |
| [BUGS-AND-FIXES](BUGS-AND-FIXES.md) | All documented bugs: root cause, fix, commit SHA |
| [UPSTREAM-SYNC](UPSTREAM-SYNC.md) | Sync process, CI workflows, test tiers |
| [kv-compaction-algorithm](kv-compaction-algorithm.md) | Algorithm stages: selection, fitting, execution |
| [kv-compaction-integration](kv-compaction-integration.md) | File map and architecture support matrix |
| [benchmark-fork-vs-upstream](benchmark-fork-vs-upstream.md) | Speed against upstream and ollama, and after a compaction |
| [paper-comparison](paper-comparison-2602.16284.md) | Fork vs arXiv:2602.16284 reference |

---

## Links

- **Paper:** [arXiv:2602.16284](https://arxiv.org/abs/2602.16284) — Fast KV Compaction via Attention Matching (Zweiger et al., MIT Han Lab)
- **Upstream:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- **Upstream RFC:** [ggml-org/llama.cpp#20037](https://github.com/ggml-org/llama.cpp/issues/20037)
- **License:** MIT
