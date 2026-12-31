# Runtime Benchmark: modelai-llama.cpp vs upstream llama.cpp vs ollama

**Date:** 2026-03-13, except for the sections with a date of their own
**Hardware:** Apple M2 Pro, 32GB unified memory
**Platform:** macOS Darwin 25.3.0, Metal GPU (full offload, -ngl 99)
**Test:** 128-token generation, short prompt, single-turn mode

## Versions

| Runtime | Version | Source |
|---------|---------|--------|
| modelai-llama.cpp | c702f455 (b8392) | jandhyala-dev/modelai-llama.cpp, branch modelai-main |
| upstream llama.cpp | 983df142a | ggml-org/llama.cpp master |
| ollama | latest (homebrew) | ollama.ai (wraps llama.cpp) |

## Without a Compaction: Fork Against Upstream (2026-12-31)

`b8d87a22c` next to unmodified upstream at the commit that it contains (`b66ba0933`), both built the same way. `llama-bench`, one process for each run, taken in turns, Apple M2 Pro, Metal. Tokens per second, medians of 15 runs (7 behind 8,192 tokens):

| Model | Generating | Generating behind 8,192 tokens | Reading 512 tokens | Reading 8,192 tokens |
|---|---|---|---|---|
| Four layers with the attention of Llama 3 8B, F16 | 183.0 against 184.8 (−1.0%) | 154.1 against 155.9 (−1.1%) | −0.7% | +0.4% |
| 36 small layers, 44 MB | 433.9 against 444.8 (−2.4%) | 299.4 against 304.1 (−1.6%) | −5.8% | −0.3% |
| stories15M, Q4_0 | 1,078 against 1,107 (−2.6%) | | +2.5% | |

The fork needs 0.02 to 0.07 ms more for each token on all three models. For a model that generates 30 tokens per second that is 0.2%. The −5.8% are 0.9 ms for a prompt of 512 tokens, and they do not grow with the prompt.

## Without a Compaction: Fork, Upstream and Ollama (March 2026)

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

This is one run of each, and `bench-results` does not have its raw data. Two larger runs of the same week with `llama-bench` (a prompt of 512 tokens, 128 generated) show how far single numbers are apart. The fork against upstream, the lowest, the median and the highest difference of all models:

| Run | Models | Generating | Reading the prompt |
|---|---|---|---|
| 2026-03-14, `bench-results/full-comparison-20260314-222816` | 13 | −8.8%, **−0.4%**, +2.7% | −4.9%, +0.4%, +5.3% |
| 2026-03-15, `bench-results/full-20260315-215722/speed-comparison.csv` | 17 | −2.3%, **−0.2%**, +11.0% | −2.8%, 0.0%, +17.7% |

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

Two chats that generate at the same time. Each has 1,128 tokens. A compaction at ratio 2 replaces the first 928 of them with 464, and the last 200 stay as they are. The time for one token of both, medians of three runs:

| Cache | No compaction | One compacted: version before → now | Both compacted: version before → now |
|---|---|---|---|
| One for all chats (`--kv-unified`) | 5.7 ms | 8.1 → 6.2 ms | 16.7 → 12.1 ms |
| One for each chat | 5.5 ms | 12.0 → 11.3 ms | 13.9 → 11.4 ms |

A ubatch can hold the compacted tokens of one chat only, and with a cache for each chat it cannot hold another chat next to them. So compacted chats take turns: two of them generate half as fast as before when both are busy, and more of them slower still. This is a limit of the design, not a defect that is left.

### The Time of a Compaction

The same model with four layers and the same runs, medians. The server does not work on other requests during that time.

| Compaction | Version before | Now |
|---|---|---|
| 8,192 tokens at ratio 8 | 33 ms | 59 ms |
| 8,192 tokens at ratio 2 | 80 ms | 126 ms |
| 8,192 tokens at ratio 2, no flash attention | 109 ms | 335 ms |
| 8,192 tokens at ratio 8, `solver` with weights | 13.5 s | 13.7 s |

A real model has more layers. With Qwen3-8B (36 layers), `select` took 0.3 s for 3,276 tokens and 3.9 s for 26,214 (medians of 19 and 22 runs of 2026-03-12 and 13, `bench-results`; the slowest of the 22 took 9.7 s). It has not been measured with a real model since the kept tokens go to the device.

## Two Chats on One Small Cache (2026-12-31)

What a compaction is for. `llama-server` with its default options and `--endpoint-compact`, a cache of 1,024 cells for all chats, and stories15M (Q4_0). The first chat has 609 tokens. The second one has 646 tokens and writes 160 more. While it writes, the first one gets its next turn:

| | No compaction | First chat compacted (ratio 4, its last 100 tokens stay) |
|---|---|---|
| Cells of the first chat | 609 | 100, and 128 kept tokens next to the cache |
| Its next turn | waits until the second chat is done, then computes all 611 tokens of its prompt | runs next to the second chat and computes 2 tokens |
| Its saved state | 4.2 MB | 1.6 MB |

The same in eight runs of each. `test_compaction_makes_room_for_a_chat_that_runs_next_to_it` checks it.

- The cells count for the chats that run at the same time. An idle chat gives its cells up: when another request starts, the server moves it to the memory of the host, and loads it again for its next turn (`--cache-idle-slots`, on by default).
- This is about room, not about the answers: `select` drops 381 of the 609 tokens here.

An earlier version of this page had a table from March 2026 with up to 63% more tokens per second after a compaction. It did not show that, see "The Numbers of March 2026 Did Not Show What They Claimed" in [BUGS-AND-FIXES](BUGS-AND-FIXES.md).

## Quality After a Compaction

How good the answers are is an open question. There are four tests, and none of them is large enough to answer it: the prediction of the next token and whole answers in March 2026, and in December a small check of whole answers and a repeat of the test that had failed in March.

### The Next Token (March 2026)

The cosine similarity of its logits with and without the compaction, 1 is the same. Method `select`, no flash attention, the last fifth of the text stays as it is.

On real text, the beginning of a filing to the SEC, with Qwen3-8B (Q4_K_M):

| Tokens of text | 2x | 4x | 8x | 16x | 32x | 50x |
|---|---|---|---|---|---|---|
| 3,276 | 0.973 | 0.928 | 0.838 | 0.903 | 0.871 | 0.825 |
| 6,553 | 0.997 | 0.991 | 0.985 | 0.943 | 0.962 | 0.965 |
| 13,107 | 0.9996 | 0.999 | 0.999 | 0.998 | 0.998 | 0.998 |
| 26,214 | 0.993 | 0.940 | 0.949 | 0.951 | 0.956 | 0.962 |
| 52,428 | | 0.998 | 0.996 | 0.996 | | |

- There is one text for each length, so a single number says little. A higher ratio is better in some rows, which is chance.
- `select` keeps the earliest tokens of the range. What was said later in it is gone, whatever the cosine of the next token is.
- `solver` had 0.34 to 0.81 and `self_study` 0.11 to 0.71 on the text of 3,276 tokens, and they took 36 to 508 seconds instead of 0.3 to 0.4. That was before the fixes of 2026-03-12 and later. They have not been measured on real text with a real model since. In a small check on 2026-12-31 (stories15M on a Mac, 400 tokens of a story, ratios 2 and 4), the next token after `solver`, `omp`, `chunked` and `nonuniform` was another one than with the whole text, and after `select` it was the same. With an F16 cache, `solver` kept the original values in 35 of 36 heads or more, because the fitted ones did not fit into the cache.
- Source: `bench-results/20260312-*/results.csv`, the rows with the data set `sec-10k-filings`. The runs that were repeated have the same values. One repetition of 26,214 tokens at 4x has none, because the GPU had no memory left.

Earlier versions of this page had 0.997 to 0.999 for Qwen3-8B, and the highlights 0.946 to 0.999 for 15 models. These numbers do not show the quality on real text. Their text was one paragraph of six sentences, repeated until the context was full, so the part that stays says the same as the part that is dropped. See "The Numbers of March 2026 Did Not Show What They Claimed" in [BUGS-AND-FIXES](BUGS-AND-FIXES.md).

### Three Questions About One Chat (2026-12-31)

`tools/server/tests/smoke_compact.py` has a chat of ten turns about a tour by bike, about 700 tokens. The default method at ratio 2 keeps the first 270 or so of its first 550 tokens and drops the others. The last 160 stay as they are. Three facts are in the chat once each. These are the right answers of five models, without a compaction and after one:

| Question | Where its fact is | Without | After |
|---|---|---|---|
| "What am I allergic to?" | At the start, kept | 5 of 5 | 5 of 5 |
| "What is the code of the lock of my bike?" | In the middle, dropped | 5 of 5 | 0 of 5 |
| "At what time does my train leave?" | At the end, stays | 5 of 5 | 5 of 5 |

- The models are Qwen3 with 0.6B, 1.7B and 4B, Qwen2.5-1.5B and Llama-3.2-3B, each once on a hosted Linux machine.
- Asked for the fact that was dropped, Qwen3-4B says "I don’t know the code of your bike lock", and Llama-3.2-3B "I didn't know that." Qwen3-1.7B invents one: "The code is 123."
- The check runs with Qwen3-0.6B on a hosted Mac after every change of the server. It shows that the right part of the text is kept. It does not measure how good answers are.

### The Summary of March Again (2026-12-31)

The test that had failed in March (the next section), done in the same way with two models: four questions about four topics with long answers, a summary of all of it, a compaction at ratio 2 without a live suffix, and then the request for the summary again. The first half of the tokens is kept. It has the first two topics and the beginning of the third.

| Model | Tokens → kept | The summary after the compaction | Topics that the model names |
|---|---|---|---|
| Qwen3-8B | 5,298 → 2,649 | Fluent, 608 words | The first, the second and the third |
| Qwen3-8B, second run | 5,657 → 2,829 | Fluent, 576 words | The first, the second and the third |
| Qwen3-4B | 5,652 → 2,826 | Fluent, 546 words | The second and the third |

- No answer is empty, and none has "@" signs. Qwen3-8B had an empty one in March, with a conversation as long as that of the second run.
- The text about the fourth topic was dropped. No summary mentions the topic, and none says that something is missing.
- Qwen3-4B leaves out the first topic too, although its text was kept.
- All summaries end at the limit of 1,024 tokens, also those without a compaction. So the table counts the topics that a model names while it thinks about the summary, too. Without a compaction, the second run of Qwen3-8B names all four there. The other two runs had come to the third topic.
- With a live suffix of 700 tokens, Qwen3-4B and the second run of Qwen3-8B speak of two topics, the first and the second. The first run of Qwen3-8B was in the second one at the limit, and had not listed them before. Asked for the first question of the conversation, all are right.
- Two runs of Qwen3-8B and one of Qwen3-4B on hosted Linux machines. Nobody has checked if the figures in the summaries are those of the conversation.

### Whole Answers Failed in March 2026

A model was asked for a summary of its conversation (`scripts/run-phase-d-test.py`, method `select`, no live suffix). Without a compaction, each of these models summarized its conversation. After one:

| Date | Model | Tokens and ratio | Answer |
|---|---|---|---|
| 2026-03-23 | Qwen3-8B | about 1,200 at 2x | A summary of a conversation about renewable energy. The real one was about company takeovers |
| 2026-03-23 | Qwen3-Coder-30B-A3B | about 33,000 at 2x and 10x | "I don't have any record of our previous conversation" |
| 2026-03-23 | Qwen3-Coder-30B-A3B | 61,817 at 4x, four times | Empty |
| 2026-03-24 | Qwen3-Coder-30B-A3B, Qwen3-30B-A3B Instruct and Thinking | about 22,000 at 4x | Empty |
| 2026-03-24 | Qwen3-14B, Qwen3-8B | 10,319 and 5,657 at 2x | Empty |
| 2026-03-24 | Qwen3.5-35B-A3B | about 8,800 at 4x | Only "@" signs |

- Sources: `bench-results/phase-d-full-20260324-030805`, `phase-d-coder30b-20260323-030708`, `sanity-check-20260323` and `e2e-coder30b-20260323-085901`. The harness gave the invented summary 5 of 5 points and the right one 2, so its scores are worth nothing.
- Two more runs of 2026-03-23 with Qwen3-8B have good answers, but the server had computed the whole prompt again before them: the first token took 16 s.
- Tests of 2026-03-16 found all of ten facts after compactions up to 50x (`compaction-all-methods-benchmark.json`). At 50x, 84 tokens were kept, and the list of the facts alone has 187. So these answers did not come from the kept tokens.
- QuALITY, a test with questions about long texts, only ran without a compaction (71 of 100 right with Qwen3-8B).
- Many bugs of that version are fixed since, and the repeat above does not fail in this way. It has two models and short conversations. The larger models and the conversations of 10,000 tokens and more have not been repeated.

## Key Findings

1. **Without a compaction** the fork generates as fast as upstream, except for 0.02 to 0.07 ms for each token (December 2026).
2. **A compaction is about room, not about speed:** see above.
3. **The quality of the answers is an open question.** Whole answers failed in March 2026. In December, the models answered from what was kept, did not know what was dropped, and did not say so in a summary.

## What the Fork Adds

| Capability | modelai-llama.cpp | upstream llama.cpp | ollama |
|-----------|-------------------|-------------------|--------|
| KV cache compaction | yes (`select`; solver, OMP and self-study are experimental) | no | no |
| Decode speed without a compaction | same | same | about 5% slower (March 2026) |
