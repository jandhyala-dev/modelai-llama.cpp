# KV Compaction Integration

## File Map

### Solver and query pipeline

- `src/llama-kv-compact-math.h`: small matrix utilities used by the compaction solver.
- `src/llama-kv-compact-query.h/.cpp`: cache-key surrogate query extraction and live K access helpers.
- `src/llama-kv-compact-select.h/.cpp`: top-k and OMP token selection.
- `src/llama-kv-compact-solver.h/.cpp`: beta NNLS and V least-squares fitting.
- `src/llama-kv-compact-pipeline.h/.cpp`: orchestration for `fit`, `select`, and `omp` pipelines.
- `src/llama-kv-compact-self-study.h/.cpp`: self-study query capture, autoregressive continuation, regrouping, and solver entry.

### Persistent compacted-prefix state

- `src/llama-kv-compacted-prefix.h/.cpp`: per-sequence compacted-prefix store, layer layouts, serialization, sequence lifecycle.
- `src/llama-kv-compacted-prefix-exec.h/.cpp`: execution gating and host-side materialization helpers.

### Runtime integration

- `src/llama-kv-cache.h/.cpp`: cache-level orchestration, live K/V accessors, execution enablement, reclaim, pipeline wrappers.
- `src/llama-kv-cache-iswa.h/.cpp`: iSWA delegation. Base-cache compaction is supported; SWA-layer compaction is not.
- `src/llama-graph.h/.cpp`: graph construction, compacted K/V/mask/beta injection, flash/non-flash selection.
- `src/llama-context.h/.cpp`: context-level eval callback support used by self-study Q capture.
- `include/llama.h`: public callbacks and memory interfaces used by the internal pipeline.

## Architecture Support Matrix

| Memory Layout | KV Cache Extraction | Compaction Status |
|---------------|-------------------|-------------------|
| `llama_kv_cache` (standard) | Direct | Supported |
| `llama_kv_cache_iswa` (iSWA) | `get_base()` non-SWA cache | Supported (base layers only) |
| `llama_memory_hybrid` (SSM+attention) | `get_mem_attn()` | Supported if standard RoPE (compacted inputs uploaded by the hybrid input since `c11cfd786`) |
| `llama_memory_hybrid_iswa` (SSM+iSWA) | `get_mem_attn()->get_base()` | Supported if standard RoPE (since `c11cfd786`) |
| `llama_memory_recurrent` (pure SSM) | No KV cache | N/A |
| K-only caches (MLA: no V tensors) | Direct | Refused: `k_only_cache` (the K-only attention path has no compacted-prefix input) |
| Relative-position attention bias (Inkling2, T5) | Direct | Refused: `relative_position_bias` (a compacted key has no distance to the query) |
| Hybrid with every attention layer in the sliding window (LFM2) | Empty base KV cache | Refused: `no_attention_layers` |
| Sparse attention with an indexer (Qwen4Exp without PLE, Nemochonk) | Hybrid / direct | Refused: `qsa_attention` (the indexer selects live KV rows) |

Every generated test model is run through `test-kv-compact-beta-units` when the compaction graph changes: an architecture the gate accepts must show beta reaching its logits (or, for models whose logits barely depend on attention, its attention output). Generate the models with a fixed seed (`test-llama-archs -s 1 -o <dir>`). The build's own test models get random weights, and with some of them the logits of Gemma 4 and Metis barely depend on attention, so the test fails by chance.

## Store to KV Cache Integration

The compacted-prefix store is owned by `llama_kv_cache`. Each sequence may have:

- compacted logical positions
- per-layer compacted payloads
- execution enablement state
- serialized state for save/restore

`llama_kv_cache` provides the orchestration layer for:

- building compacted prefixes from live KV
- enabling or disabling compacted execution
- reclaiming live prefix KV after compaction
- exposing read-only K/V accessors used by the solver

On iSWA layouts, only the base cache participates in compaction.

### Replaced Range, Masking and Reclaim

A compaction of `[p0, live_suffix_pos0)` stores `range_pos0 = p0` and `live_suffix_pos0` with the sequence. Its compacted tokens stand for that whole range:

- **Attention:** while the compacted prefix runs, the sequence's own cells in `[range_pos0, live_suffix_pos0)` are masked (`compacted_prefix_hide_replaced_cells()`), so a prefix whose cells were not reclaimed is not attended twice. Cells below `range_pos0` (for example a system prompt kept by `p0 > 0`) stay attended.
- **Reclaim:** `compacted_prefix_reclaim_live_kv()` removes the sequence from the cells of that range. In a stream that other sequences share (the server's `-np auto`, a unified cache) it frees them in place; moving other sequences' cells would race with their decodes and copy the whole cache. A stream the sequence owns is packed to its front, which shrinks the active window. After a successful compaction it refuses only while a K-shift or a copy between streams is pending (it also refuses a sequence without an enabled compacted prefix or without a boundary); refused, the cells stay masked. The caller first runs the pending updates of the memory, which would wait for the next decode, and synchronizes the context (`llama_kv_cache_compact()` and the server's `/compact` do).
- **Positions:** the sequence's position range includes the compacted range: `seq_pos_min` is at most `range_pos0` and `seq_pos_max` at least `live_suffix_pos0 - 1`, so a decode continues at `live_suffix_pos0` even when the last token was not kept. Removing a tail that holds `live_suffix_pos0` (a prompt that diverges inside the compacted range) moves it to the start of the removed range; removing a range that holds `range_pos0` moves it past that range, so a context shift moves both bounds together. A shift that takes `range_pos0` below 0 moves it to 0, or to the end of the shifted range when every shifted replaced cell is dropped.
- **K-shift:** the K of a compacted token carries the rotation of its position (RoPE), like the K of a cell. The store records how far each token has moved (`k_shift`), and the next memory update rotates its K with the same graph as the live cells (`compacted_prefix_apply_k_shift()`). The rotation goes through F32, also for a quantized cache.
- **Batching:** on a unified cache (one attention stream) the compacted prefix of one sequence runs in a ubatch shared with other sequences, whose rows get -inf on its columns (a token that belongs to the compacted sequence and another one stops the prefix from running in that ubatch, as before). `init_batch` of every memory type splits a batch by sequence (`split_seq`) only when it holds two sequences that run a compacted prefix, or on a multi-stream cache, where the compacted path needs a ubatch of one sequence. While a compacted prefix runs, graph reuse is off, so a step costs a graph rebuild.
- **State:** saved states are version 3 (`range_pos0` after `live_suffix_pos0`). A version 2 state loads only if its first kept position is 0 (`range_pos0 = 0`); a later one fits both a later range start and a scoring method that skipped the first tokens, so it is rejected. A compacted prefix runs only if its K and V are finite and every beta is -inf or within +/-1e4, checked when execution is enabled (after a compaction or a restore): in a ubatch shared with other sequences its K, V and beta reach their attention. Older binaries reject version 3 states.
- **Copies:** `llama_memory_seq_cp()` copies the compacted tokens whose positions are in the copied range, and the copy runs them if the source does. A copy that ends inside the replaced range ends its own replaced range there; if no kept token is in the copied part, the copy has no compacted prefix.
- **Known limit:** a sequence whose live K or V cells are already non-finite affects the other sequences of a shared ubatch, as upstream's dense attention does; with flash attention upstream isolates them through kv_rows, which is off while a compacted prefix runs.

### Compacted Slots in the Server

- **Shared prompts:** a busy slot shares its prompt prefix with a new request, but not when it is compacted: the new request did not ask for a lossy context. A request that lands on the idle compacted slot, or that restores its state from the prompt cache, does continue from the compacted prefix. The children of an `n > 1` request copy it.
- **Full cache:** a compacted slot that is paused to free cells (`--kv-unified-preempt`) computes its full prompt again when it resumes, without the compacted prefix.
- **Disk prompt cache (`--cache-disk`):** entries are keyed by the prompt tokens and keep the state that was saved first, so a compacted and a full state of the same prompt do not replace each other. The key includes the version of the compacted state.
- **Stats during a decode:** `/slots`, `/metrics` and `/props` are answered while a decode runs. Their KV numbers are then a copy from before the decode (`update_modelai_stats_on_yield()`); the byte sizes can be up to 10 s old, because reading them walks all cells. Code that answers these requests must not read the context.

## Graph Construction

`build_attn()` injects compacted-prefix tensors alongside the live KV path.

The flow is:

1. resolve whether compacted execution is enabled for the ubatch
2. materialize compacted `K`, `V`, `beta`, and causal mask columns
3. prepend those tensors to the live KV tensors
4. execute attention with the combined sources

The compacted `V` path is stored canonically and permuted when the live cache uses a transposed V layout.

A layer whose beta is zero for every token (`select`) runs without beta, with flash attention if that is on. A non-zero beta needs the path without flash attention for that layer. This path transposes V, so the V of a quantized cache is converted to F32 first. The store keeps "all beta zero" per layer (`zero_beta_cached`); every operation that rebuilds the layers (`seq_rm`, `seq_cp`, a state restore) has to update it.

## `set_input_*()` Data Flow

Materialization helpers fill graph input tensors from store-backed payloads:

- compacted `K`
- compacted `V`
- expanded `beta`
- compacted causal mask columns

The helpers are shape-aware and operate on the graph tensors created for the current ubatch. Quantized transposed V extraction uses `ggml_row_size()` offsets so quantized rows are addressed correctly.

## Execution Gating

Compacted-prefix execution requires all of the following:

- supported model architecture
- supported memory layout
- at most one sequence with a compacted prefix in the ubatch (unified cache), or a ubatch of one sequence (multi-stream cache)
- 1D positional semantics
- compacted prefix configured and enabled for the sequence

Compacted execution is explicitly blocked for:

- M-RoPE models
- SWA-layer compaction
- the other cases that the support matrix lists as refused
- unsupported graph/memory layouts

## Pipeline Modes

### `select`

- keeps the earliest `target` positions of the compacted range, in position order; it does not score tokens (since `6f33d3c5c`, because cache-key surrogate queries lowered quality on GQA models)
- zero beta
- compacted V copied from selected live rows
- flash attention compatible
- recent context survives only in the live suffix: a request with `live_suffix_tokens = 0` (the server default) keeps the beginning of the conversation

### `fit`

- cache-key surrogate queries
- top-k selection + beta/V fitting
- non-zero beta
- requires non-flash execution path

### `omp`

- OMP selection + NNLS refits
- non-zero beta
- requires non-flash execution path

### `self-study`

- autoregressive continuation with Q capture via `cb_eval`
- regrouping from Q heads to KV heads
- optional subsampling
- same solver stages as full fit mode

## Internal API Surface

The compaction interfaces remain internal to `src/`. Important entry points include:

- pipeline wrappers on `llama_kv_cache`
- compacted-prefix store configuration and clear methods
- execution enablement and reclaim helpers
- self-study generation and capture helpers

None of these are presented as stable public APIs.

## Configuration

The runtime uses internal config structures for:

- solver regularization and iteration settings
- selection mode
- self-study generation/capture settings
- pipeline stats collection

All solver math is fp32. Fitted results are cast to the model/cache dtype for storage.

## Build Option

`LLAMA_KV_COMPACTION` is always `ON`. Configuring with `-DLLAMA_KV_COMPACTION=OFF` stops with an error: the compacted prefix runs through the KV cache, graph, context and server (about 400 references in upstream files), and the guards that once allowed an `OFF` build (F-M-35) no longer cover them. For llama.cpp without compaction, build ggml-org/llama.cpp.

The `LLAMA_KV_COMPACTION` define is still propagated as a PUBLIC compile definition to all targets linking against llama, and the remaining `#ifdef LLAMA_KV_COMPACTION` blocks in `src/llama-kv-cache.h` are always compiled.

## Shared Utilities

- `src/llama-kv-compact-utils.h` — Centralized `llama_kv_compact_get_cache()` for extracting `llama_kv_cache *` from any memory backend (plain, iSWA, hybrid, hybrid-iSWA). Single point of truth for the type-dispatch logic.
- `src/llama-kv-compact-shared.h` — Shared `static inline` math helpers (`gather_matrix_rows`, `write_compacted_payload`, env var skip helpers) used across pipeline, self-study, and prefill-q modules.
