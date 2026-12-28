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
| `llama_kv_cache_iswa` (iSWA) | `get_base()` non-SWA cache | Supported (base layers only), also with layers that reuse the KV of earlier ones (Gemma 4 E2B and E4B) |
| `llama_memory_hybrid` (SSM+attention) | `get_mem_attn()` | Supported if standard RoPE (compacted inputs uploaded by the hybrid input since `c11cfd786`) |
| `llama_memory_hybrid_iswa` (SSM+iSWA) | `get_mem_attn()->get_base()` | Supported if standard RoPE (since `c11cfd786`) |
| `llama_memory_recurrent` (pure SSM) | None | `no_kv_cache` |
| K-only caches (MLA: no V tensors) | Direct | Refused: `k_only_cache` (the K-only attention path has no compacted-prefix input) |
| Relative-position attention bias (Inkling2, T5) | Direct | Refused: `relative_position_bias` (a compacted key has no distance to the query) |
| Hybrid with every attention layer in the sliding window (LFM2) | Empty base KV cache | Refused: `no_attention_layers` |
| `llama_memory_hybrid_idx` (every Qwen4Exp, Nemochonk) | `get_mem_attn()` | Refused: `qsa_attention`, or `ngram_token_history` with PLE. The indexer keeps a second cache with a row for each KV cell; a compacted token has no such row, and a reclaim would free the KV cells only |
| Any cache with split mode tensor on several GPUs (`-sm tensor`) | As above | Refused: `tensor_split` (each GPU holds the K and V of some heads, but gets the compacted tokens of all heads). Supported on one GPU |
| Draft context that uses the KV cells of its target (`gemma4-assistant`) | `get_base()` | Refused: `shared_cells` (a reclaim would free the cells of the target). Compact the target: the draft then sees the cells that are left |
| Other sparse-attention caches (`llama_kv_cache_dsa`, `_dsa_iswa`, `_dsv4`, `_msa`) | None | `no_kv_cache` |

On a hybrid memory only the attention layers can be compacted. `llama_kv_cache_compact()` and `/compact` therefore divide a ratio by all layers / compactable layers, at most by 4; a target in tokens stays as it is. If nothing is left of the ratio, nothing is compacted: a hybrid model that can compact half of its layers needs a ratio above 2, which is the default, and one that can compact a quarter of them or fewer (Qwen3.5 and Qwen3.6) a ratio above 4. Otherwise the function returns the number of tokens in the range, and the server's answer has `hybrid.skipped_noop`.

Two tests check that an architecture which the gate accepts really works:

- `test-kv-compact-archs` runs in the main gate. It compacts every generated model with `select` and compares the logits with those of the same tokens after `llama_memory_seq_rm()` removed the others, a reference that needs no compaction code and holds for any weights. No logit may be off by more than 3% of what one missing token changes, or by more than 5e-5 of the largest logit if that is more. A step that is beyond this is repeated with up to three other prompts. It fails if none of them passes, or if one is beyond 20 times the tolerance. The repeats are for rounding, which can move the logits by about 5e-4 of the largest one, with or without a compaction: Metal multiplies matrices in half precision, and the CPU looks up GELU in a table of half-precision values. The test also has a list of the models that the gate refuses, and fails if the gate refuses another one or accepts one of these. If the test fails, support the architecture, or refuse it in `compaction_unsupported_reason()` and add it to the list.
- `test-kv-compact-beta-units` covers a non-zero beta, which `select` does not have. Run it on every generated model when the compaction graph changes (`test-llama-archs -s 1 -o <dir>` generates them with a fixed seed): beta must reach the logits or, for models whose logits hardly depend on attention, the attention output. Before you blame the weights or the rounding for a failure, show the same failure without a compaction.

`test-llama-archs` generates no model for 43 of the 193 architectures. Checked on 2026-12-24:

| Architectures without a generated model | Compaction |
|-----------------------------------------|------------|
| BitNet, Chameleon, DeepSeek-OCR, Gemma 3n, Granite Switch, Step 3.5 | Accepted, right logits: a test program built small models and ran the comparison of `test-kv-compact-archs`. Chameleon ran on the CPU only: on Metal its logits are wrong without a compaction too, because upstream's `ggml_set` copies only the first 1024 values of a row there |
| Cohere ASR (decoder), DFlash, EAGLE3, PLM, vLLM Decision 2 | Accepted, not run, only read: they use the standard attention input, and drop the tokens without output only after the last attention layer |
| Llama Embed | Accepted, but its graph does not read the KV cache, so a compaction changes nothing |
| Gemma 4 draft (`gemma4-assistant`) | Refused: `shared_cells`. `test-kv-compact-draft` compacts the target while such a draft computes |
| Inkling2 Loop, T5 and its encoder | Refused: `relative_position_bias` |
| Nemochonk | Refused: `qsa_attention` |
| SenseNova U1 | Refused: `mrope_positions` |
| GLM Loop, 4 RWKV models, 16 encoder, embedding and audio models | No KV cache that can be compacted |
| `kolibri1`, `clip`, `gptj`, `(unknown)` | Nothing to check: the first is the old name of Bienenelfe 1, which has a generated model, the others have no graph |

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

A compaction of `[p0, live_suffix_pos0)` gives the sequence two sets of positions (`llama_pos_set`, sorted ranges). `replaced` holds the positions that the compacted tokens stand for, at first the whole range. `hidden` is the part of `replaced` whose original cells are still in the cache. `range_pos0` and `live_suffix_pos0` are the first replaced position and the one after the last (`update_range()`). The rule for every sequence operation: afterwards a compacted sequence attends to exactly the tokens that an uncompacted cache would hold if the dropped tokens had been removed from it, whether or not its hidden cells were freed. `test-kv-compact-seq-ops` runs the same histories of operations on a context that only masks, on one that reclaims and on one without a compaction, and compares the three.

- **Attention:** while the compacted prefix runs, the sequence's own cells at `hidden` positions are masked (`compacted_prefix_hide_replaced_cells()`), so a prefix whose cells were not reclaimed is not attended twice. Cells below the range (for example a system prompt kept by `p0 > 0`) stay attended. A token that is in several sequences attends to what the first of them attends to, as in the mask of the live cells.
- **Reclaim:** `compacted_prefix_reclaim_live_kv()` removes the sequence from its hidden cells and empties `hidden`. In a stream that other sequences share (the server's `-np auto`, a unified cache) it frees them in place; moving other sequences' cells would race with their decodes and copy the whole cache. A stream the sequence owns is packed to its front, which shrinks the active window. After a successful compaction it refuses only while a K-shift or a copy between streams is pending (it also refuses a sequence whose compacted prefix is not in use, or stands for no positions); refused, the cells stay masked. Before a compaction the caller has to settle the cache with `llama_kv_compact_settle_cache()`. It waits for the contexts that read the cells (the draft of a Gemma 4 target), because a reclaim can move them. Then it does what a decode does first: `sched_reserve()`, because a setting that changed since the last decode can need larger graphs and a draft context can still compute in the shared compute buffers, and the pending updates, which would wait for the next decode. At the end it synchronizes the context. If there is no memory for the graphs or an update fails, `llama_kv_cache_compact()` and the server's `/compact` return an error and leave the cache as it is.
- **Positions:** the sequence's position range includes the replaced positions: `seq_pos_min` is at most `range_pos0` and `seq_pos_max` at least `live_suffix_pos0 - 1`, so a decode continues at `live_suffix_pos0` even when the last token was not kept.
- **Removal:** `seq_rm` takes the positions out of `replaced` and `hidden` and removes the compacted tokens at them. A prompt that leaves the old one inside the range therefore ends the range there, and the server's count of replaced positions follows. If a prefix in use loses its last compacted token, its hidden cells are freed first: they are the dropped tokens, and without the prefix nothing would mask them.
- **Shift and division:** `seq_add` and `seq_div` free the hidden cells of the stream first, then move `replaced` and the compacted tokens together. A token that moves below position 0 is dropped, as a cell is, and a division can give two tokens the same position, as it can for cells. A cell that such a move puts on a replaced position stands for itself there, as a copied cell does: the position is no longer replaced, and a compacted token at it goes, so a replaced position never has a cell that is attended (`test-kv-compact-seq-ops` checks that after every step). `seq_keep` clears the other sequences in every stream.
- **K-shift:** the K of a compacted token carries the rotation of its position (RoPE), like the K of a cell. The store records how far each token has moved (`k_shift`), and the next memory update rotates its K with the same graph as the live cells (`compacted_prefix_apply_k_shift()`). The rotation goes through F32, also for a quantized cache.
- **Batching:** on a unified cache (one attention stream) the compacted prefix of one sequence runs in a ubatch shared with other sequences, whose rows get -inf on its columns (a token of several sequences counts for its first one). `init_batch` of every memory type that can be compacted splits a batch by sequence (`split_seq`) only when it holds two sequences that run a compacted prefix, or on a multi-stream cache, where the compacted path needs a ubatch of one sequence. While a compacted prefix runs, graph reuse is off, so a step costs a graph rebuild.
- **State:** saved states are version 4: `replaced` and `hidden` as lists of ranges. Versions 2 and 3 had the bounds of one range, all of it hidden, and still load; a version 2 state loads only if its first kept position is 0, because a later one fits both a later range start and a scoring method that skipped the first tokens. Ranges that are empty, below 0, out of order or touching are rejected, and so are hidden positions that are not replaced. Older binaries reject version 4 states. A cache that refuses compaction also rejects a state with a compacted prefix that runs: the reclaim has freed the cells that it replaces, so without it the sequence would lose that context. A compacted prefix runs only if its K and V are finite and every beta is -inf or within +/-1e4, checked when execution is enabled (after a compaction or a restore): in a ubatch shared with other sequences its K, V and beta reach their attention. A state is written and read after the updates that wait for the next decode have run (a K-shift, a copy between streams, `llama_context::state_settle()`): they change what a state holds, and a copy would overwrite what a load brings. A load replaces the live cells and the compacted tokens of a sequence together, also if the state has no live cells (after a compaction without a live suffix) or is that of an empty sequence. A state from a cache with another number of streams changes nothing in a plain KV cache. Any other load of a whole state that fails leaves the sequence as it was or empty, in every part of a memory with several parts (iSWA, hybrid). A context checkpoint (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`) has only the sliding window or the recurrent state: one that fails to load clears those parts, and leaves the other cells and the compacted tokens of the sequence, so that an older checkpoint can still be loaded (`state_clear()` of each memory). A slot file that is cut off fails to load; it used to abort the process.
- **Copies:** `llama_memory_seq_cp()` adds to its destination, as it does for cells. A copied compacted token replaces the destination's token and its cell at that position, and a copied cell replaces a compacted token at its position; the other tokens of the destination stay. The destination's hidden cells are freed first. A copy of nothing (an empty source, a range without tokens) changes nothing; it used to erase the destination's prefix. The copy runs the compacted tokens if the source does, and a prefix that is not in use is not copied over one that is. A copy that ends inside the replaced range ends its own replaced range there.
- **Copies of a whole:** two kinds of memory cannot copy a part of a sequence. A cache with one stream per sequence copies the stream, which replaces the destination (`seq_assign`), so the range must have all tokens of the source; a part of them stops the process, as upstream does. A recurrent state (also next to the attention cells of a hybrid model, and the compressed states of DeepSeek V4) is the one after the last token of its sequence. It is copied if the range has that token. A range that ends before it cannot be copied: an error is logged and nothing changes, in no part of the memory (`llama_memory_recurrent::seq_cp_takes()` is asked before any part is copied). On every memory a range without a token of the source changes nothing: an empty range, one that begins behind the last token, or a part of an empty source. How a range is written does not matter, only which tokens are in it: `[0, n)` with all `n` tokens is a whole copy. A copy of everything from an empty source empties a destination that a copy replaces, and leaves one that it is added to as it is. `test-seq-cp` checks all of this on every memory class, on the bytes of the whole context, a saved and loaded state, and the next token.
- **Rollbacks:** speculative decoding takes back the last tokens of a recurrent state with a snapshot, which the next decode reads (`rs_idx`). Until then the rollback is a part of the state: a copy takes it along, and a sequence that loses its state loses it too.
- **Known limit:** a sequence whose live K or V cells are already non-finite affects the other sequences of a shared ubatch, as upstream's dense attention does; with flash attention upstream isolates them through kv_rows, which is off while a compacted prefix runs.

### Compacted Slots in the Server

- **Shared prompts:** a busy slot shares its prompt prefix with a new request, but not when it is compacted: the new request did not ask for a lossy context. A request that lands on the idle compacted slot, or that restores its state from the prompt cache, does continue from the compacted prefix. The children of an `n > 1` request copy it. Embedding and rerank requests never reuse a state, so they never read a compacted prefix. Neither does a decision (`/v1/systemone`): it is an answer about its whole prompt, and only the positions of its outputs would be evaluated for certain, so on a compacted slot it computes the whole prompt and the slot is no longer compacted.
- **The right conversation (`slot_revision`):** the number of a slot does not tell whose conversation it holds. Between the end of a turn and a `/compact` or a save, a request of another client can take the slot, and the compaction then drops tokens of that conversation, or the save writes it into the file of the first one. So the final result of a completion names the state that it leaves in its slot (`modelai.slot_revision`), and `/compact` and the slot actions take this name. They act on exactly this state, or answer 409 (`slot_revision_mismatch_error`) and change nothing. The check runs when the request arrives, because a running task has a name of its own already, and again when a request that had to wait gets its turn: a completion that waits for the same slot can overtake it. `tools/server/README.md` has the fields and the rules for clients.
  - The name is `server_slot::revision`: a random part for each server process and a number that counts through all slots. It covers the identity of the conversation as well as its revision. The server cannot tell whether two prompts belong to one conversation, so a client only trusts a name from the result of its own request.
  - Every change of an idle slot renews it: a request that starts there (also one that fails at its start), a state that moves to the prompt cache or comes back from it, a restore, an erase, and a compaction from the moment where it can change the slot, also if it fails after that. A save and a compaction with `applied: false` keep it. New code that changes the state of an idle slot has to call `renew_revision()`.
  - Without a name the requests act on whatever the slot holds, as before, and as in upstream. An `id_slot` for `/compact` that is not an integer, and a slot in the URL that is not a number, are errors: they used to name some slot, `"1"` slot 0 and `1.5` slot 1.
- **Full cache:** a compacted slot that is paused to free cells (`--kv-unified-preempt`) computes its full prompt again when it resumes, without the compacted prefix.
- **Disk prompt cache (`--cache-disk`):** entries are keyed by the prompt tokens and keep the state that was saved first, so a compacted and a full state of the same prompt do not replace each other. The key includes the version of the compacted state.
- **Slot files:** `POST /slots/<id>?action=save` writes the state, the context checkpoints and the draft state to a new file next to the old one (`llama-state-<16 hex digits>.tmp`). The new file replaces the old one in one step when it is complete, has the size that the answer reports, and is on the disk (`src/llama-file-replace.h`; `llama_state_save_file()` and `llama_state_seq_save_file()` do the same). A save that fails at any point answers 500 and leaves the last good file, to the byte. So the directory needs room for both versions and must be writable, and one file that is mounted into a container by itself cannot be replaced: mount its directory. The permissions, the group and a symbolic link stay; an access control list and extended attributes of the old file are not copied. A server that is killed during a save leaves the last good file too, and one or two `.tmp` files, which can be deleted. A restore reads the parts one after the other; if another process replaces the file in between, it answers 500 and the slot is empty, instead of the checkpoints of one conversation next to the state of another.
- **Numbers of a slot:** `/slots` reports four different things in `kv`. `logical_tokens` (and `active_n_kv`, its older name) are the positions in use, `seq_pos_max + 1`: they count against the context size of the slot, a compaction does not change them, and a model that keeps only a window (SWA) or only the last position (the recurrent part of a hybrid) still has all of them in use. `cells` are the rows that the slot occupies in the attention cache, also those that its compacted prefix hides until a reclaim. `compacted_tokens` are the stored compacted tokens, which use no cells. `active_n_kv_compacted` are the positions that they stand for (it was the position where they end, which is larger if the compaction started at `p0 > 0`). A compaction therefore frees cells and compute, not positions: a slot of 128 positions still ends at 128 after a reclaim.
- **The `/compact` route:** `/props` answers three questions apart. `modelai.capabilities.compacted_prefix.available`: can this model be compacted. `endpoint_enabled` there and `endpoint_compact` at the top level: was the server started with `--endpoint-compact`, so that the route exists. `active` (older name `enabled`): does a sequence run a compacted prefix right now.
- **Result of `/compact`:** a request that changes nothing is a success too, with `applied: false` and the reason in `outcome`: `already_compacted` (the slot has a compacted prefix; the counts are those of that prefix), `hybrid_noop` (the ratio, divided by the share of the attention layers, asks for all tokens), `target_not_smaller` or `empty_range`. `applied: true` comes with `outcome: applied`. `range` holds the positions `[p0, p1)` that the request addressed, and `logical_tokens_*`, `cells_*` and `replaced_tokens_*` the numbers of the slot before and after. The contract version is 0.2.0 with these fields.
- **Stats during a decode:** `/slots`, `/metrics` and `/props` are answered while a decode runs. Their KV numbers are then a copy from before the decode (`update_modelai_stats_on_yield()`); the byte sizes can be up to 10 s old, because reading them walks all cells. Code that answers these requests must not read the context.

## Graph Construction

`build_attn()` injects compacted-prefix tensors alongside the live KV path.

The flow is:

1. resolve whether compacted execution is enabled for the ubatch
2. materialize compacted `K`, `V`, `beta`, and causal mask columns
3. prepend those tensors to the live KV tensors
4. execute attention with the combined sources

The compacted `V` path is stored canonically and permuted when the live cache uses a transposed V layout.

The mask, K, V and beta of a compacted prefix have a row for every token of the ubatch. A graph that drops the tokens without output before its last attention layer (Gemma 4 before the layers that reuse KV) has to keep them while a compacted prefix runs (`has_compacted_prefix()`).

A layer whose beta is zero for every token (`select`) runs without beta, with flash attention if that is on. A non-zero beta needs the path without flash attention for that layer. This path transposes V, so the V of a quantized cache is converted to F32 first. The store keeps "all beta zero" per layer (`zero_beta_cached`); every operation that rebuilds the layers (`seq_rm`, `seq_cp`, a state restore) has to update it.

## `set_input_*()` Data Flow

Materialization helpers fill graph input tensors from store-backed payloads:

- compacted `K`
- compacted `V`
- expanded `beta`
- compacted causal mask columns

The uploaded bytes are kept per sequence until `compacted_prefix_version_counter` moves, so every operation that changes the stored K, V or beta has to move it: configure, clear, `seq_cp`, a `seq_rm` that removes compacted tokens, a state restore, a K-shift. The size of the bytes is no replacement: beta for 32 tokens and a ubatch of 1 is as large as beta for 16 tokens and a ubatch of 2.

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

[kv-compaction-algorithm.md](kv-compaction-algorithm.md#pipeline-modes) has all methods.

### Methods that decode

`self_study`, `chunked_self_study`, `on_policy`, `sequential_on_policy` and `context_prefill` call `llama_decode()` in the context that they compact. What that needs:

- **Decode with `llama_kv_compact_decode()`.** `llama_batch_get_one()` always means sequence 0.
- **Undo the text with `seq_undo`** (`src/llama-kv-compact-self-study.cpp`). Removing the generated cells is not enough: a recurrent state has moved on with every token, and a sliding-window cache has given the cells that left the window to the new tokens. `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` saves these two parts before the text, and nothing for a plain cache.
- **Do not read what the last decode left in the context.** Logits, adapters and the output kind (`llama_set_embeddings()`) belong to the sequence that was decoded last. The caller gives the first token and sets the other two.
- **The text has to fit** into the context of the sequence (`llama_n_ctx_seq()`) and into the table of a model with learned positions. The server refuses a text that does not fit into the slot.
- **The eval callback returns true for `ask` only for the nodes that it reads.** The scheduler gives every such node a graph of its own and synchronizes the backend after it. A callback that asks for all nodes made these methods 7 to 9 times slower on a small model.
- **Fit a layer again only as a whole** (`llama_kv_compact_refit_single_layer()`): it is written when all of its heads are fitted, so a fit that fails on the way leaves the layer as it was.
- **The server checks the position of the slot afterwards** and clears the slot if the sequence is gone.

Tests: `test-kv-compact-archs --decoding` writes such a text into each of two sequences of every generated model that the gate accepts, longer than its sliding window, and then evaluates the prompt again. Both sequences have to give the logits that they give without it. `test_compact_decoding.py` runs the five methods through the server: on every slot, with small batches, adapters, a hybrid model, a sliding window and a full cache. It compares the saved state of the other slot byte by byte.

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
