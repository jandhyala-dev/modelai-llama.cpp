# modelai-llama.cpp — Highlights

One-page summary for the GitHub README.

---

## What It Is

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) with **KV cache compaction**, which has the methods of Attention Matching ([arXiv:2602.16284](https://arxiv.org/abs/2602.16284)) and a simpler default.

A compaction replaces the older part of a conversation in the KV cache with fewer tokens, so that more conversations fit into the same cache. The default method (`select`) keeps the first tokens of that part and drops the others. The methods of the paper are experimental here: they give the kept tokens a weight and new values, so that the attention gets nearly the same output.

---

## Key Numbers

| Metric | Value |
|--------|-------|
| **Quality** | An open question. In a small check of December 2026, five models [answered from what was kept](benchmark-fork-vs-upstream.md#three-questions-about-one-chat-2026-12-31) and did not know what was dropped. Whole answers [failed in March](benchmark-fork-vs-upstream.md#whole-answers-failed-in-march-2026). The next token had a cosine similarity of 0.838 to 0.9996 on real text at ratios 2 to 8 (`select`, Qwen3-8B, March 2026) |
| **Decode speed after a compaction** | 91 to 104% of the speed before it (December 2026) |
| **Without a compaction** | 0.02 to 0.07 ms more for each token than upstream (December 2026) |
| **Models** | 126 small generated models have the right logits after a compaction (December 2026). 15 real models ran with one in March 2026 |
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

The `select` pipeline (the default) uses no beta, so it works with flash attention. What it drops is gone until the text is computed again.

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

### Quality of the Next Token (`select`, March 2026)

Cosine similarity of the logits with and without the compaction, on real text with Qwen3-8B. One text for each length, the last fifth of it stays as it is:

| Tokens of text | 2x | 4x | 8x |
|---|---|---|---|
| 3,276 | 0.973 | 0.928 | 0.838 |
| 6,553 | 0.997 | 0.991 | 0.985 |
| 13,107 | 0.9996 | 0.999 | 0.999 |
| 26,214 | 0.993 | 0.940 | 0.949 |

### Fork vs Upstream vs Ollama (Baseline, No Compaction, March 2026)

| Model | modelai (t/s) | upstream (t/s) | ollama (t/s) |
|-------|--------------|----------------|-------------|
| Qwen3-8B | 30.4 | 30.1 | 29.2 |
| Qwen3-14B | 17.1 | 17.4 | 16.7 |
| Qwen3-30B-A3B | 52.8 | 51.8 | 46.7 |

One run of each. Over 17 models, the fork was between 2% slower and 11% faster than upstream, with a median of −0.2%.

Four claims of earlier versions of this page are withdrawn: up to 63% more speed after a compaction, 256K of effective context from a cache of 64K, 50x compression with all facts recalled, and a similarity of 0.946 to 0.999 over 15 models. The measurements did not show them, see "The Numbers of March 2026 Did Not Show What They Claimed" in [BUGS-AND-FIXES](BUGS-AND-FIXES.md).

---

## What We Built (Implementation Scale)

- **10 compaction methods:** `select` (the default), `solver`, `omp`, `chunked`, `nonuniform`, `context_prefill`, `self_study`, `chunked_self_study`, `on_policy`, `sequential_on_policy`. The server allows the last nine only with `LLAMA_COMPACT_ALLOWED_METHODS`
- **Pure C++ solver:** NNLS beta fitting, least-squares V, Cholesky decomposition, NEON-optimized — zero external dependencies
- **Metal GPU acceleration:** Attention score + XtX assembly on Apple Silicon
- **Public C API:** `llama_kv_cache_compact()` for one sequence, with five of the methods
- **Full state persistence:** Compacted prefix survives save/restore (state version 4; versions 2 and 3 still load)
- **Per-layer flash hybrid:** Zero-beta layers use flash attention, non-zero use standard
- **5 architecture support:** Standard, iSWA (base layers), hybrid SSM+attention, hybrid-iSWA, IMROPE text-only
- **Quantized K cache:** Q8_0, Q4_K extraction with block-aligned dequantization
- **Crash protection:** Budget floor, NaN guard, OMP timeout with fallback, memory budget guard

---

## Quality Assurance

- **124 documented bugs** with their cause and fix, those since 2026-12-24 also with their test ([BUGS-AND-FIXES](BUGS-AND-FIXES.md))
- **161 small generated models** of 151 architectures: 126 can be compacted, and their logits agree with a reference that uses no compaction code
- **126 tests in the main gate** and 52 files of server tests (2026-12-31)
- **Hosted checks** on Linux, Windows and a Mac after every push that changes the code ([what they run](UPSTREAM-SYNC.md#what-the-hosted-checks-run)). Nothing compares the speed or the memory with an earlier version automatically
- **6 upstream KV cache changes** verified compatible before shipping
- **Fixes for llama.cpp itself:** the defects that [UPSTREAM-SYNC](UPSTREAM-SYNC.md#upstream-defects-fixed-locally) lists, some of them from open pull requests of other people
- **RPC RCE security patch** synced same-day from upstream
- **Weekly upstream sync** — by hand, with a review of every merge ([UPSTREAM-SYNC](UPSTREAM-SYNC.md))
- **Every merge gated** by 13-section adversarial review with concrete traces

---

## Supported Models

The [support matrix](kv-compaction-integration.md#architecture-support-matrix) has the supported caches and the reasons for which a model is refused. `GET /props` of the server says it for the loaded model.

**Real models that ran with a compaction in March 2026** (`bench-results/full-20260315-215722`):
TinyLlama-1.1B, Llama3.2-3B, Llama3.1-8B, Mistral-7B, Granite3.1-Dense-8B, Aya-8B, Gemma2-9B, Qwen2.5-7B, Qwen2.5-14B, Qwen2.5-Coder-14B, Qwen3-8B, Qwen3-14B, Qwen3-30B-A3B, DeepSeek-R1-8B, DeepSeek-R1-14B

**Not supported, for example:** Qwen2-VL and GLM4 (M-RoPE), Mamba and RWKV (no KV cache)

---

## Documentation

| Document | Description |
|----------|-------------|
| [CHANGELOG](CHANGELOG.md) | Full implementation history: V0 → V1 → V2 → V5 → Phase 8 |
| [DESIGN-DECISIONS](DESIGN-DECISIONS.md) | 14 architecture decisions with rationale |
| [BUGS-AND-FIXES](BUGS-AND-FIXES.md) | All documented bugs: root cause, fix, commit SHA |
| [UPSTREAM-SYNC](UPSTREAM-SYNC.md) | Sync process, CI workflows, local fixes for upstream |
| [kv-compaction-algorithm](kv-compaction-algorithm.md) | Algorithm stages: selection, fitting, execution |
| [kv-compaction-integration](kv-compaction-integration.md) | File map and architecture support matrix |
| [benchmark-fork-vs-upstream](benchmark-fork-vs-upstream.md) | Speed against upstream and ollama, and after a compaction |
| [paper-comparison](paper-comparison-2602.16284.md) | Fork vs arXiv:2602.16284 reference |

---

## Links

- **Paper:** [arXiv:2602.16284](https://arxiv.org/abs/2602.16284) — Fast KV Compaction via Attention Matching (Zweiger, Fu, Guo and Kim, MIT)
- **Upstream:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- **Upstream RFC:** [ggml-org/llama.cpp#20037](https://github.com/ggml-org/llama.cpp/issues/20037)
- **License:** MIT
