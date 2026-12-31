# KV Compaction Algorithm

## Overview

KV compaction reduces the active prefix length of an attention cache by replacing a long prefix with a smaller learned representation that approximately preserves attention behavior for future queries. This implementation follows the Attention Matching formulation from arXiv:2602.16284 and supports multiple query-generation and selection modes.

The runtime keeps three logical regions:

1. An uncompacted prefix that must remain verbatim, such as BOS or chat-template tokens.
2. A compacted prefix represented by per-layer compacted K, V, and beta payloads.
3. A live suffix that remains in the ordinary KV cache.

The compacted prefix is executed as an additional attention source. It is never exposed as a public API contract; all interfaces remain internal to the runtime.

## Algorithm Stages

### 1. Query Extraction

The solver needs a matrix of reference queries for each layer and KV head.

Supported query sources:

- Cache-key surrogates: reuse live K vectors as approximate Q vectors.
- Self-study queries: autoregressively generate continuation tokens, capture post-RoPE Q tensors through `cb_eval`, regroup Q heads into KV-head matrices, then subsample.
- Prefill queries: evaluate the text of the conversation again and capture its queries in the same way.

The self-study path is higher quality because Q and K are both represented in the same RoPE-baked space used by the real attention computation. Cache-key surrogates remain useful as a cheaper fallback.

### 2. Key Selection

For each layer and KV head, the runtime scores compactable tokens and selects a smaller set of positions.

Implemented modes:

- Position selection (`select`): keeps the earliest positions of the range without scoring them, assigns zero beta, compatible with flash attention. It replaced score-based selection in `6f33d3c5c` because cache-key surrogate queries lowered quality on GQA models.
- OMP (`omp`): iterative orthogonal matching pursuit with periodic NNLS refits.
- Full solver (`fit`, `self-study`): uses the selected positions for beta and V fitting.

Selection is performed per KV head. For grouped-query attention, Q heads are regrouped into the corresponding KV head before scoring or fitting.

### 3. Beta Fitting

The beta term preserves the additive attention correction introduced by Attention Matching. The runtime fits beta in fp32 using NNLS with a regularized Cholesky solve.

Key properties:

- All solver math is fp32.
- Beta is stored in compacted-prefix payloads after fitting.
- The `select` pipeline uses zero beta by design.
- Beta is a logit added after the softmax scale: `kq_scale * (q . k) + beta`. At runtime it enters through the attention bias, which `build_attn_mha` adds to the KQ mask (after the scale); with ALiBi the mask is multiplied by each head's slope, so beta is divided by that slope when it is materialized. `test-kv-compact-beta-units` checks these units with weight-independent identities.

### 4. Value Fitting

After beta is fixed, the runtime fits compacted V with a least-squares solve using the selected keys and reference queries. The solve is regularized with `lambda`: `1e-6`, or `1e-5` from a ratio of 10. On macOS a QR solver without regularization comes first, and `lambda` is only used if its result is not finite. The fitted values are stored per layer and KV head in the compacted-prefix store. A head whose values do not fit into the type of the cache keeps the original ones.

### 5. Compacted Prefix Execution

Execution materializes four inputs for attention:

- `K_compact`
- `V_compact`
- `beta_compact`
- compacted causal mask columns

These tensors are prepended to the live KV path in `build_attn()`. The graph uses the same per-layer compacted payloads that were produced by the fitting pipeline.

## GQA Handling

Captured Q tensors are token-major during collection for efficient appends. Before fitting:

1. Q heads are regrouped into KV-head matrices.
2. Each KV head receives a matrix with shape `[n_queries, n_embd_head]`.
3. Query counts are optionally capped by uniform subsampling.

For non-GQA models, regrouping becomes a pass-through with one Q head per KV head.

## Pipeline Modes

The names in parentheses are the methods of `POST /compact`; the [server README](../tools/server/README.md#post-compact-compact-the-kv-cache-of-a-slot) has the request and its parameters. `llama_kv_cache_compact()` offers the five methods that do not decode. The server allows only `select` by default (`LLAMA_COMPACT_ALLOWED_METHODS`).

### Select (`select`)

- Query source: none
- Selection: the earliest positions of the range
- Beta: zero
- V: copied from selected live rows
- Flash attention: compatible

### Fit (`solver`)

- Query source: cache-key surrogates
- Selection: top-k scores followed by solver fitting
- Beta: NNLS
- V: least-squares fit
- Flash attention: requires non-flash path because non-zero beta uses additive `kq_b`

### OMP (`omp`)

- Query source: cache-key surrogates
- Selection: OMP with periodic NNLS refits
- Beta: NNLS
- V: least-squares fit
- Flash attention: requires non-flash path

### Chunked (`chunked`)

- Like fit, but the tokens are selected in chunks of 8192, each with its share of the target. For ranges that are too long for one solve

### Nonuniform (`nonuniform`)

- Like fit, but every head selects its own number of tokens: more if its attention is concentrated on a few. The union of all selections is kept, so it can be smaller than the target. A head gets beta = -inf for the tokens that only other heads selected
- The target has to allow 2 tokens for each head

### Self-study (`self_study`, `chunked_self_study`)

- Query source: autoregressive continuation with Q capture
- Selection / fitting: same solver stages as full fit mode; the chunked variant scores the range in chunks of 8192 tokens
- Flash attention: zero-beta mode remains compatible; non-zero beta requires non-flash path

### On-policy (`on_policy`, `sequential_on_policy`)

- `on_policy`: a fit, then up to `n_on_policy_passes` times a continuation that is generated with the compacted tokens in use, and a new fit of beta and V to its queries. It stops early if the residual improves by less than 0.5%, and fails if one of the fits fails
- `sequential_on_policy`: a fit, then for every layer in turn a short continuation and a new fit of this layer, so that a layer sees what the fits before it have changed. A layer whose new fit fails keeps the first one

### Context prefill (`context_prefill`)

- Query source: the text of the conversation, evaluated again from position 0
- Selection / fitting: same solver stages as full fit mode

### Methods that decode

The last three groups run the model in the memory of the sequence that they compact. When they are done, the sequence is as it was: the generated tokens are gone, and the recurrent state of a hybrid model and the sliding window have their old content. If that fails, the sequence is removed from the memory, and the caller has to evaluate its text again. Other sequences are not touched. The caller sets the adapters of the sequence and turns off `llama_set_embeddings()`. The text starts with the token that the caller gives, because the logits of the last decode can belong to another sequence.

## Quality Metrics

The runtime uses two primary quality signals:

- Attention-output or continuation-logit cosine similarity for low-noise regression checks.
- Task metrics such as multiple-choice accuracy or downstream answer quality on workload benchmarks.

Benchmark plans define threshold tables per workload and compression ratio. Small-model smoke results are not treated as proof of production long-context quality.

## Flash Attention Tradeoff

The current execution paths support two regimes:

- Zero beta (`select` pipeline): flash attention compatible and fastest.
- Non-zero beta (`fit`, `omp`, `self-study`): requires additive `kq_b`, so the runtime must use the non-flash attention path.

When flash attention is requested but non-zero beta is active, the graph construction automatically falls back to the non-flash path for affected layers. This override is logged at INFO level and surfaced in the `/props` runtime summary as `compaction.flash_attn_overridden`.

A future FlashBias-style kernel, or equivalent upstream graph change, would remove this restriction and allow flash attention with non-zero beta.

## Type Precision

Compacted-prefix payloads inherit the KV cache type from the model configuration. Supported types:

- **F16** (default for most models): 16-bit IEEE half precision, range up to 65504.
- **BF16**: 16-bit brain floating point, same exponent range as F32 (~3.4e38) but only 7 mantissa bits. Used by some models (e.g., Falcon-H1) and preserved end-to-end through compaction.
- **F32**: full precision, used internally by the solver but not typically stored.
- **Quantized types** (Q8_0, Q4_K, etc.): supported when head dimensions are multiples of the quantization block size.

The solver performs all fitting in F32. Results are converted to the configured cache type when writing K/V payloads to the compacted-prefix store. Beta values are always stored in F32.

Layout types default to `GGML_TYPE_COUNT` (sentinel) and must be explicitly initialized before use. Attempting to configure a sequence with uninitialized types raises a runtime error.

## Current Limits

The implementation does not currently provide:

- M-RoPE execution support
- SWA-layer compaction
- compaction of recurrent layers: on a hybrid model, only the attention layers are compacted
- public API guarantees for compacted-prefix internals

Those remain explicitly gated or deferred. The [support matrix](kv-compaction-integration.md#architecture-support-matrix) has the details.
