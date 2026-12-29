# Runtime Benchmark: modelai-llama.cpp vs upstream llama.cpp vs ollama

**Date:** 2026-03-13, except for the section on the decode speed after a compaction
**Hardware:** Apple M2 Pro, 32GB unified memory
**Platform:** macOS Darwin 25.3.0, Metal GPU (full offload, -ngl 99)
**Test:** 128-token generation, short prompt, single-turn mode

## Versions

| Runtime | Version | Source |
|---------|---------|--------|
| modelai-llama.cpp | c702f455 (b8392) | jandhyala-dev/modelai-llama.cpp, branch modelai-main |
| upstream llama.cpp | 983df142a | ggml-org/llama.cpp master |
| ollama | latest (homebrew) | ollama.ai (wraps llama.cpp) |

## Baseline Decode Speed (short context, no compaction)

| Model | Params | modelai Gen (t/s) | upstream Gen (t/s) | ollama Gen (t/s) | modelai vs upstream | modelai vs ollama |
|-------|--------|-------------------|-------------------|-----------------|--------------------|--------------------|
| Qwen3-8B | 8B | **30.4** | 30.1 | 29.2 | +1.0% | **+4.1%** |
| Qwen3-14B | 14B | **17.1** | 17.4 | 16.7 | -1.7% | **+2.4%** |
| Qwen3-30B-A3B | 30B (3B active) | **52.8** | 51.8 | 46.7 | +1.9% | **+13.1%** |

| Model | modelai Prompt (t/s) | upstream Prompt (t/s) | ollama Prompt (t/s) |
|-------|---------------------|----------------------|---------------------|
| Qwen3-8B | 93.6 | 92.4 | 131.0 |
| Qwen3-14B | 52.0 | 52.5 | 73.3 |
| Qwen3-30B-A3B | 85.8 | 97.4 | 112.5 |

## Decode Speed After a Compaction (2026-12-28)

The time per generated token before and after a compaction with `select`, and once with `solver`, with the version of 2026-12-28 and with the one before it. A random model with four layers whose attention has the size of that of Llama 3 8B, F16 cache, Apple M2 Pro, Metal, a machine in normal use:

| Compaction | Tokens kept | Version before: ms per token, before → after | Now: ms per token, before → after |
|---|---|---|---|
| 2,048 tokens at ratio 2, context of 4,096 | 1,014 | 5.3 → 7.5 (+41%) | 5.2 → 5.6 (+7%) |
| 8,192 tokens at ratio 2, context of 16,384 | 4,086 | 6.0 → 12.2 (+104%) | 6.0 → 6.7 (+10%) |
| 8,192 tokens at ratio 8 | 1,022 | 6.0 → 7.6 (+26%) | 5.9 → 5.7 (−4%) |
| 8,192 tokens at ratio 2, no flash attention | 4,086 | 8.2 → 14.8 (+81%) | 8.1 → 8.9 (+10%) |
| 8,192 tokens at ratio 8, `solver` with weights | 1,022 | 5.9 → 8.2 (+40%) | 6.0 → 6.2 (+4%) |

Medians of seven runs of each version, taken in turns, 40 tokens each.

- A compaction frees cells, so a shared cache has room for other conversations. It does not make the next tokens faster in a way that counts: the graph still goes over all cells up to the last one in use, the freed ones too, and over the kept tokens.
- The model has 4 layers instead of 32 and random weights: the relation of the times counts, not the milliseconds, and nothing here is about the quality of the answers. The next section is.

Two chats that generate at the same time, 1,024 tokens each, of which a compaction keeps 464. The time for one token of both:

| Cache | No compaction | One compacted: version before → now | Both compacted: version before → now |
|---|---|---|---|
| One for all chats (`--kv-unified`) | 5.7 ms | 8.1 → 6.2 ms | 16.7 → 12.1 ms |
| One for each chat | 5.5 ms | 12.0 → 11.3 ms | 13.9 → 11.4 ms |

A ubatch can hold the compacted tokens of one chat only, and with a cache for each chat it cannot hold another chat next to them. So compacted chats take turns: two of them generate half as fast as before when both are busy, and more of them slower still. This is a limit of the design, not a defect that is left.

An earlier version of this page had a table from March 2026 with up to 63% more tokens per second after a compaction. It did not show that, see "The Numbers of March 2026 Did Not Show What They Claimed" in [BUGS-AND-FIXES](BUGS-AND-FIXES.md).

## Quality After a Compaction (March 2026)

The cosine similarity of the logits of the next token with and without the compaction (`select`). Not measured again since.

| Model | 4K/2x | 4K/4x | 4K/8x | 8K/2x | 8K/4x | 8K/8x | 16K/2x | 16K/4x | 16K/8x |
|-------|-------|-------|-------|-------|-------|-------|--------|--------|--------|
| Qwen3-8B | 0.999 | 0.999 | 0.997 | 0.999 | 0.998 | 0.997 | 0.999 | 0.999 | 0.999 |
| Qwen3-30B-A3B | 0.999 | 0.999 | 0.999 | | | | | | |

`select` keeps the earliest tokens of the range. What was said later in it is gone, whatever the cosine of the next token is.

## Key Findings

1. **Baseline parity:** without a compaction the fork decoded as fast as upstream, within 2% (March 2026).
2. **A compaction is about room, not about speed:** see above.
3. **Cross-model validation (March 2026):** all Qwen and DeepSeek-R1 models passed the quality gate at 4K to 16K. The Gemma 3 file could not be loaded.

## What the Fork Adds

| Capability | modelai-llama.cpp | upstream llama.cpp | ollama |
|-----------|-------------------|-------------------|--------|
| KV cache compaction | yes (`select`; solver, OMP and self-study are experimental) | no | no |
| Decode speed without a compaction | same | same | about 5% slower (March 2026) |
