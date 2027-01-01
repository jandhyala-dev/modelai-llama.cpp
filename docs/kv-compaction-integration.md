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
- `src/llama-kv-compacted-prefix-exec.h/.cpp`: execution gating, and the conversion between the store and the tensors that the graphs read.

### Runtime integration

- `src/llama-kv-cache.h/.cpp`: cache-level orchestration, live K/V accessors, execution enablement, the tensors of the compacted tokens on the device, reclaim, pipeline wrappers.
- `src/llama-kv-cache-iswa.h/.cpp`: iSWA delegation. Base-cache compaction is supported; SWA-layer compaction is not.
- `src/llama-graph.h/.cpp`: graph construction, compacted K/V/mask/beta injection, flash/non-flash selection.
- `src/llama-context.h/.cpp`: context-level eval callback support used by self-study Q capture, and the compute memory of the graphs with compacted tokens.
- `src/llama-kv-compact-plans.h`: the ubatches that the context saves an allocation plan for (see Compute Memory).
- `ggml/src/ggml-alloc.c`, `ggml/src/ggml-backend.cpp`: compute buffers that do not shrink, and saved allocation plans (see Compute Memory).
- `include/llama.h`: public callbacks and memory interfaces used by the internal pipeline.

## Architecture Support Matrix

| Memory Layout | KV Cache Extraction | Compaction Status |
|---------------|-------------------|-------------------|
| `llama_kv_cache` (standard) | Direct | Supported |
| `llama_kv_cache_iswa` (iSWA) | `get_base()` non-SWA cache | Supported (base layers only), also with layers that reuse the KV of earlier ones (Gemma 4 E2B and E4B) |
| `llama_memory_hybrid` (SSM+attention) | `get_mem_attn()` | Supported if standard RoPE (since `c11cfd786`) |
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

`test-llama-archs` generates no model for 42 of the 193 architectures. Checked on 2026-12-31:

| Architectures without a generated model | Compaction |
|-----------------------------------------|------------|
| BitNet, Chameleon, DeepSeek-OCR, Gemma 3n, Granite Switch, Step 3.5 | Accepted, right logits: a test program built small models and ran the comparison of `test-kv-compact-archs`. Chameleon ran on the CPU only: on Metal its logits are wrong without a compaction too, because upstream's `ggml_set` copies only the first 1024 values of a row there |
| Cohere ASR (decoder), DFlash, EAGLE3, vLLM Decision 2 | Accepted, not run, only read: they use the standard attention input, and drop the tokens without output only after the last attention layer |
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
- **Removal:** `seq_rm` takes the positions out of `replaced` and `hidden` and removes the compacted tokens at them. A prompt that leaves the old one inside the range therefore ends the range there, and the server's count of replaced positions follows. If a prefix in use loses its last compacted token, its hidden cells are freed first: they are the dropped tokens, and without the prefix nothing would mask them. The sequence is not compacted any more then, and `replaced` is empty. So if a removal takes the last compacted token but not the whole range, the positions of the other dropped tokens are a hole in the sequence that nothing reports. A caller that goes on with them has to decode them again, or remove them too.
- **Shift and division:** `seq_add` and `seq_div` free the hidden cells of the stream first, then move `replaced` and the compacted tokens together. A token that moves below position 0 is dropped, as a cell is, and a division can give two tokens the same position, as it can for cells. A cell that such a move puts on a replaced position stands for itself there, as a copied cell does: the position is no longer replaced, and a compacted token at it goes, so a replaced position never has a cell that is attended (`test-kv-compact-seq-ops` checks that after every step). `seq_keep` clears the other sequences in every stream.
- **K-shift:** the K of a compacted token carries the rotation of its position (RoPE), like the K of a cell. The store records how far each token has moved (`k_shift`), and the next memory update rotates its K with the same graph as the live cells (`compacted_prefix_apply_k_shift()`), at most `n_ubatch` tokens at a time, so that it fits into the reserved compute buffers. The rotation goes through F32, also for a quantized cache. A shift that fails (no memory, or the backend reports an error) makes `llama_decode()` return -2, for the cells as well as for the compacted tokens, and the next decode tries it again. It used to be logged only, and the decode went on with K of the old positions.
- **Batching:** on a unified cache (one attention stream) the compacted prefix of one sequence runs in a ubatch shared with other sequences, whose rows get -inf on its columns (a token of several sequences counts for its first one). `init_batch` of every memory type that can be compacted splits a batch by sequence (`split_seq`) only when it holds two sequences that run a compacted prefix, or on a multi-stream cache, where the compacted path needs a ubatch of one sequence. A step uses the graph of the previous one again, as it does without a compaction, if that ran the same compacted tokens. Chats that take turns with different graphs (two compacted ones, or on a multi-stream cache a compacted one and others) build a graph for every ubatch.
- **State:** saved states are version 4: `replaced` and `hidden` as lists of ranges. Versions 2 and 3 had the bounds of one range, all of it hidden, and still load; a version 2 state loads only if its first kept position is 0, because a later one fits both a later range start and a scoring method that skipped the first tokens. Ranges that are empty, below 0, out of order or touching are rejected, and so are hidden positions that are not replaced. Older binaries reject version 4 states. A cache that refuses compaction also rejects a state with a compacted prefix that runs: the reclaim has freed the cells that it replaces, so without it the sequence would lose that context. A compacted prefix runs only if its K and V are finite and every beta is -inf or within +/-1e4, checked when execution is enabled (after a compaction or a restore): in a ubatch shared with other sequences its K, V and beta reach their attention. A state is written and read after the updates that wait for the next decode have run (a K-shift, a copy between streams, `llama_context::state_settle()`): they change what a state holds, and a copy would overwrite what a load brings. A load replaces the live cells and the compacted tokens of a sequence together, also if the state has no live cells (after a compaction without a live suffix) or is that of an empty sequence. A state from a cache with another number of streams changes nothing in a plain KV cache. Any other load of a whole state that fails leaves the sequence as it was or empty, in every part of a memory with several parts (iSWA, hybrid). A context checkpoint (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`) has only the sliding window or the recurrent state: one that fails to load clears those parts, and leaves the other cells and the compacted tokens of the sequence, so that an older checkpoint can still be loaded (`state_clear()` of each memory). A slot file that is cut off fails to load; it used to abort the process.
- **Copies:** `llama_memory_seq_cp()` adds to its destination, as it does for cells. A copied compacted token replaces the destination's token and its cell at that position, and a copied cell replaces a compacted token at its position; the other tokens of the destination stay. The destination's hidden cells are freed first. A copy of nothing (an empty source, a range without tokens) changes nothing; it used to erase the destination's prefix. The copy runs the compacted tokens if the source does, and a prefix that is not in use is not copied over one that is. A copy that ends inside the replaced range ends its own replaced range there.
- **Copies of a whole:** two kinds of memory cannot copy a part of a sequence. A cache with one stream per sequence copies the stream, which replaces the destination (`seq_assign`), so the range must have all tokens of the source; a part of them stops the process, as upstream does. A recurrent state (also next to the attention cells of a hybrid model, and the compressed states of DeepSeek V4) is the one after the last token of its sequence. It is copied if the range has that token. A range that ends before it cannot be copied: an error is logged and nothing changes, in no part of the memory (`llama_memory_recurrent::seq_cp_takes()` is asked before any part is copied). On every memory a range without a token of the source changes nothing: an empty range, one that begins behind the last token, or a part of an empty source. How a range is written does not matter, only which tokens are in it: `[0, n)` with all `n` tokens is a whole copy. A copy of everything from an empty source empties a destination that a copy replaces, and leaves one that it is added to as it is. `test-seq-cp` checks all of this on every memory class, on the bytes of the whole context, a saved and loaded state, and the next token.
- **Rollbacks:** speculative decoding takes back the last tokens of a recurrent state with a snapshot, which the next decode reads (`rs_idx`). Until then the rollback is a part of the state: a copy takes it along, and a sequence that loses its state loses it too.
- **Known limit:** a sequence whose live K or V cells are already non-finite affects the other sequences of a shared ubatch, as upstream's dense attention does; with flash attention upstream isolates them through kv_rows, which is off while a compacted prefix runs.

### Compacted Slots in the Server

- **Whose compacted tokens they are:** the compacted tokens are a lossy copy of one conversation, and only this conversation goes on from them. Another prompt with the same start, for example that of a chat with the same system prompt, did not ask to drop a part of its text. It gets the complete tokens before the range at most, and computes the others. The conversation is what was sent with the last request before the compaction (`server_prompt_chat`). A request goes on with it in two cases:
  - Its messages begin with all messages of that request, in the same order, with the same tools and the same documents (`hash_chat_messages()`). The answers at the end of a request are left out, so the next turn, another answer to the last message and an answer that the client has begun go on. The reasoning, the ids of the tool calls and unknown fields do not count: clients drop or change them in later requests. Documents are the lists and objects in `chat_template_kwargs`; its other values are switches, for example `enable_thinking`, and do not count. The text of the prompt is not compared, because many chat templates write a message in another way when it gets older.
  - Its prompt begins with the whole text of that request. This is the rule for `/completion`, and for slot files of older versions. The last 8 tokens are compared by their characters, because they can be other tokens when the text goes on ("in the tre" and "in the trees").
  - Every other request belongs to another conversation: with a changed, an additional or a missing message, another system prompt, other tools or other documents. The server cannot tell two chats with the same messages apart. A conversation that is only a system prompt goes on with every chat that begins with it.
  - The rule is applied where a request starts on its slot (`SLOT_STATE_STARTED`), after every way that can bring a state there. A request that ends with an error before that leaves the slot as it is. The choice of the slot, the copy from a busy slot and both prompt caches ask the same rule, so that they do not offer a state that the request cannot use. New code that gives the state of a slot to a request has to ask `server_prompt::is_continued_by()` or `get_usable_prefix()`. `test_compact_other_chat.py` has a test for each way.
  - `/props` has the flag `modelai.capabilities.features.compaction_per_conversation`. A client that compacts has to check it: servers before 2026-12-31 have the same contract version and the flag `slot_revision`, and not this rule.
  - The memory changes the range of the compacted tokens in many places (a removal, a shift, a copy). So the server reads it there each time before it uses it (`server_slot::update_compaction()`).
- **No holes in a text:** the server lists all tokens of a slot, also the dropped ones, and the next request keeps a part of this text. The memory knows the dropped tokens only as long as it has one of the kept ones (Removal, above). So before the server removes the rest, it looks at the part that stays (`server_slot::has_gap()`). If this has dropped tokens and none of the kept ones, they are computed. That can be the case for a common prefix or a context checkpoint that ends before the first kept token (not with `select`, which keeps the first tokens of the range), and for a part that `--cache-reuse` moves. A context shift (`--context-shift`) discards all dropped tokens together with the last kept one, also if that is more than `n_discard`. New code that removes a part of the text of a slot has to ask `has_gap()` for the part that stays. On a model without a sliding window or recurrent layers, `cells + active_n_kv_compacted` is `logical_tokens` for every idle slot after a reclaim (`test_compact_slots.py`).
- **Shared prompts:** a busy slot shares its prompt prefix with a new request, but not when it is compacted: the new request did not ask for a lossy context. The children of an `n > 1` request copy the state of their parent, compacted or not. Embedding and rerank requests never reuse a state, so they never read a compacted prefix. Neither does a decision (`/v1/systemone`): it is an answer about its whole prompt, and only the positions of its outputs would be evaluated for certain, so on a compacted slot it computes the whole prompt and the slot is no longer compacted.
- **The right conversation (`slot_revision`):** the number of a slot does not tell whose conversation it holds. Between the end of a turn and a `/compact` or a save, a request of another client can take the slot, and the compaction then drops tokens of that conversation, or the save writes it into the file of the first one. So the final result of a completion names the state that it leaves in its slot (`modelai.slot_revision`), and `/compact` and the slot actions take this name. They act on exactly this state, or answer 409 (`slot_revision_mismatch_error`) and change nothing. The check runs when the request arrives, because a running task has a name of its own already, and again when a request that had to wait gets its turn: a completion that waits for the same slot can overtake it. `tools/server/README.md` has the fields and the rules for clients.
  - The name is `server_slot::revision`: a random part for each server process and a number that counts through all slots. It covers the identity of the conversation as well as its revision. The server cannot tell whether two prompts belong to one conversation, so a client only trusts a name from the result of its own request.
  - Every change of an idle slot renews it: a request that starts there (also one that fails at its start), a state that moves to the prompt cache or comes back from it, a restore, an erase, and a compaction from the moment where it can change the slot, also if it fails after that. A save and a compaction with `applied: false` keep it. New code that changes the state of an idle slot has to call `renew_revision()`.
  - Without a name the requests act on whatever the slot holds, as before, and as in upstream. An `id_slot` for `/compact` that is not an integer, and a slot in the URL that is not a number, are errors: they used to name some slot, `"1"` slot 0 and `1.5` slot 1.
- **Full cache:** a compacted slot that is paused to free cells (`--kv-unified-preempt`) computes its full prompt again when it resumes, without the compacted prefix.
- **Disk prompt cache (`--cache-disk`):** a file is named by its prompt tokens. A complete state is written once. If the new state or the one on disk is compacted, the new one replaces the file. The file of a compacted state has its range and its conversation (112 bytes after the tokens) and a flag in its version, so an older server removes it as an unknown file instead of giving the state to another conversation. The name includes the version of the compacted state.
- **Slot files:** `POST /slots/<id>?action=save` writes the state, the context checkpoints and the draft state to a new file next to the old one (`llama-state-<16 hex digits>.tmp`). The new file replaces the old one in one step when it is complete, has the size that the answer reports, and is on the disk (`src/llama-file-replace.h`; `llama_state_save_file()` and `llama_state_seq_save_file()` do the same). A save that fails at any point answers 500 and leaves the last good file, to the byte. So the directory needs room for both versions and must be writable, and one file that is mounted into a container by itself cannot be replaced: mount its directory. The permissions, the group and a symbolic link stay; an access control list and extended attributes of the old file are not copied, except for the access list on Windows. On Windows another program can open a file so that nobody can replace it: a save waits up to two seconds for it and then fails. A program that reads a slot file there should allow its removal (`FILE_SHARE_DELETE`, `llama_file_open_shared()`). A server that is killed during a save leaves the last good file too, and one or two `.tmp` files, which can be deleted. A restore reads the parts one after the other; if another process replaces the file in between, it answers 500 and the slot is empty, instead of the checkpoints of one conversation next to the state of another. The last part of the file names the conversation (`SCHT`, 128 bytes: the range of the compacted tokens, or -1 twice, and the conversation that was compacted, or that of the last request). Older versions ignore it. If it is missing, or not valid (a warning is logged), the whole text of the slot names the conversation.
- **Numbers of a slot:** `/slots` reports four different things in `kv`. `logical_tokens` (and `active_n_kv`, its older name) are the positions in use, `seq_pos_max + 1`: they count against the context size of the slot, a compaction does not change them, and a model that keeps only a window (SWA) or only the last position (the recurrent part of a hybrid) still has all of them in use. `cells` are the rows that the slot occupies in the attention cache, also those that its compacted prefix hides until a reclaim. `compacted_tokens` are the stored compacted tokens, which use no cells. `active_n_kv_compacted` are the positions that they stand for (it was the position where they end, which is larger if the compaction started at `p0 > 0`). A compaction therefore frees cells and compute, not positions: a slot of 128 positions still ends at 128 after a reclaim.
- **The `/compact` route:** `/props` answers three questions apart. `modelai.capabilities.compacted_prefix.available`: can this model be compacted. `endpoint_enabled` there and `endpoint_compact` at the top level: was the server started with `--endpoint-compact`, so that the route exists. `active` (older name `enabled`): does a sequence run a compacted prefix right now.
- **Result of `/compact`:** a request that changes nothing is a success too, with `applied: false` and the reason in `outcome`: `already_compacted` (the slot has a compacted prefix; the counts, `range` and `live_suffix_tokens` are those of that prefix), `hybrid_noop` (the ratio, divided by the share of the attention layers, asks for all tokens), `target_not_smaller` or `empty_range`. `applied: true` comes with `outcome: applied`. `range` holds the positions `[p0, p1)` that the request addressed, and `logical_tokens_*`, `cells_*` and `replaced_tokens_*` the numbers of the slot before and after. The contract version is 0.2.0 with these fields.
- **Stats during a decode:** `/slots`, `/metrics` and `/props` are answered while a decode runs. Their KV numbers are then a copy from before the decode (`update_modelai_stats_on_yield()`); the byte sizes can be up to 10 s old, because reading them walks all cells. Code that answers these requests must not read the context.

## Graph Construction

`build_attn()` injects compacted-prefix tensors alongside the live KV path.

The flow is:

1. resolve whether compacted execution is enabled for the ubatch (`resolve_compacted_prefix_exec()`)
2. take the K and V of the compacted tokens, and their weights if the layer has any, from the tensors of the cache (`get_compacted_prefix_layer()`)
3. put them in front of the live K and V, and the mask columns of the compacted tokens in front of the live mask
4. execute attention with the combined sources

The mask columns are the only input that is filled for every ubatch (`llm_compacted_prefix_input`).

The compacted `V` path is stored canonically and permuted when the live cache uses a transposed V layout.

The mask has a row for every token of the ubatch. A graph that drops the tokens without output before its last attention layer (Gemma 4 before the layers that reuse KV) has to keep them while a compacted prefix runs (`compacted.kq_mask`).

A layer whose beta is zero for every token (`select`) runs without beta, with flash attention if that is on. A non-zero beta needs the path without flash attention for that layer. There it is one row for each head, the same for every token of the ubatch, and is added to the logits before the softmax. This path transposes V, so the V of a quantized cache is converted to F32 first. The store keeps "all beta zero" per layer (`zero_beta_cached`); every operation that rebuilds the layers (`seq_rm`, `seq_cp`, a state restore) has to update it.

## The Compacted Tokens on the Device

The store (`llama_compacted_prefix_store`, in the memory of the host) is what every operation changes. While a compacted prefix is in use, the graphs read a second copy of its K, V and weights in the memory where the cells of the layer are (`llama_kv_cache::compacted_prefix_layer`), in the types of the cells. It is uploaded once after a change. Until 2026-12-28 it was uploaded for every ubatch, and no graph was used twice: with 4,086 compacted tokens and four layers of the size of an 8B model, a token took twice as long as before the compaction (docs/BUGS-AND-FIXES.md, "Every Token After a Compaction Copied All Compacted Tokens").

- **Names (`data_id`):** after every change of its K, V or weights a sequence gets a new name for them, which is never used twice: a compaction, a removal, a copy, a K-shift, a state load. The cache knows by the name whether its tensors are current, and a graph is used again only for the same name. A copy of all tokens has the name of its source and shares the tensors. Code that writes to the store directly has to call `data_changed()` afterwards, as `llama_kv_compact_refit_single_layer()` does.
- **When:** `sched_reserve()`, which every decode and every compaction calls first, brings the tensors up to date (`compacted_prefix_update_tensors()`). Tokens that a K-shift has moved go into the tensors that they had. The memory of tokens that are gone is therefore free at the next decode, not at once.
- **Size:** a compacted token takes as much as a cell, once in the memory of the host for each sequence, and once in the memory of the device for each name. With 32 layers and 1,024 values each of K and V per layer in F16 (Llama 3 8B) that is 128 KiB, or 512 MiB for 4,096 tokens. The cells that a reclaim frees stay a part of the cache, so a compaction makes room for other tokens, but the process needs more memory after it, not less.

## Compute Memory

The graphs with compacted tokens need more memory than the largest graph without them: every layer joins their K and V with those of the cells, and a layer with weights runs without flash attention. A decode that has to allocate this can fail, and by then the cells are gone. So a compaction allocates all of it before it frees a cell (`llama_kv_compact_put_into_use()`, `llama_context::sched_reserve_compacted()`). If the memory is missing, `llama_kv_cache_compact()` and `/compact` return an error, and the sequence is as it was. A state load does the same: without the memory it fails, and removes what it brought. The log has the new size (`compute buffer size = ... MiB with compacted tokens, ... MiB before`).

The scheduler has the plan of one graph (where each tensor is in the compute buffers), and a graph with the same nodes and smaller tensors fits into it. Upstream reserves the largest graph for that. Compacted tokens add nodes, so every change between ubatches with and without them would make a new plan. And in a plan of its own, a small graph can need more memory than the largest one: the joined K and V are as large for one token as for 512, and fit into other gaps. So the context saves the plan of the largest graph of each kind and takes the one that fits before it allocates a graph (`sched_plan_add()`, `sched_plan_use()`, `ggml_backend_sched_plan_save()`):

- without compacted tokens, with them, and with weights for each set of layers that has them;
- for all chats together and, in a shared cache, for a single one. All chats together need the most memory in most graphs, but not in all. On Metal, flash attention copies the K and V of a chat if the ubatch has 20 or more tokens of it. The graph of all chats has these copies only if there are 20 tokens for each of them (`n_ubatch / n_seq_max`);
- if a part of the model is on the CPU, several of each of these. The devices take over the operations with many rows only (`GGML_OP_OFFLOAD_MIN_BATCH`, 32 by default), so a ubatch with fewer tokens runs on other devices, and one with many tokens and few outputs is a mix, because the last layer computes the outputs only. The largest small ubatch depends on the number of chats in it, which all have as many tokens: 31 tokens of one chat, 30 of two or three, 28 of four. Metal takes over matrix multiplications only, with a row for each token. CUDA, SYCL and Vulkan take over every operation whose weights are on the CPU, and some of these have more rows: the norms of Q and K one for each head and token, the biases of experts one for each expert and token. With 32 heads, a single token is enough for them. There are plans for each of these numbers (`llama_context::graph_rows_per_token()`);
- some models need more. The recurrent layers of a hybrid model have a row for each token of a chat, so it matters whether each chat has 32 tokens, not only whether the ubatch has them. The last layers of Gemma 4 compute the outputs only. Where every chat has its own part of the mask (a cache stream for each, or flash attention), they compute as many rows of each as the one with the most outputs has, else only as many rows as there are outputs (`llama_context::graph_pads_outputs()`). Metis 16 has several rows for each token. A model with expert groups (Beam) leaves out operations in a ubatch without outputs. MiniMax-01 can need more memory for fewer chats with more tokens each, so it has a plan for every number of chats.

`llama_kv_compact_plan_shapes()` lists these ubatches. The first plan with room for the tokens, the tokens of each chat, the chats, the rows of the last layers and the outputs of a ubatch is the one for it. With four chats in a shared cache, most models have two plans for each set of compacted tokens if they are on the device completely. If a part is on the CPU, there are 7 or 9 on Metal (Beam 12, MiniMax-01 14, Metis 16 15) and 21 to 35 on a device that takes over every operation. `test-kv-compact-plans` tries every ubatch of up to 100 tokens and 40 chats, with every combination of the properties above (185 million in about four seconds): each has a plan of its kind with room for it, and no plan is without a use.

The buffers do not shrink while there are plans (`ggml_backend_sched_set_keep_sizes()`), except after a failure. The allocator frees a buffer before it makes a larger one, so without memory for the larger one there is none, and the next graph gets one of its own size. A saved plan can need more than that. So the allocator compares its buffers with what a plan needs (`ggml_gallocr_needs_realloc()`), and the context drops its plans when an allocation has failed and reserves them again before the next decode.

Changing to another plan waits for the previous graph, because both use the same memory. It costs about 0.13 ms on an M2 Pro.

`test-kv-compact-memory` runs all of this for a KV cache, iSWA, hybrid, hybrid iSWA and ALiBi model, for one with linear attention, for one that cannot be compacted (Kimi Linear) and for an encoder, on the default device and on a test device. The allocations of the test device can fail one by one, and it copies K and V for flash attention as Metal does. After a compaction no decode may allocate anything or need a new plan, until the cache is full, also with a part of the model on the CPU. Every allocation that fails before that has to leave the sequence as it was. After a graph, or a reservation after a K-shift, for which a buffer could not grow, the next decodes have to give the same logits as without the failure. One of its models, MiniMax-01, needs the most memory for a single chat on every device. Without a model it checks the MoE cache, which keeps experts in the part of the compute buffer that the small ubatches do not use. At the end it decodes random ubatches in random contexts (2 to 40 chats, ubatches of 8 to 512 tokens, all, two, one or none of the layers on the device, a device that takes over matrix multiplications only or every operation, all, few or no outputs, with and without samplers in the backend) and compares the logits with those of a context that never uses a saved plan: the same tokens were removed from its cells instead of compacted. `test-kv-compact-memory --random <contexts> <first seed> <model>...` does only that, for any model. Run it over all generated models when a graph gets a new shape.

Known limits:

- Nothing has run on a real CUDA, SYCL or Vulkan device. The random test has a device with their rule for the operations that they take over from the CPU. With it, no buffer grew in 20 contexts for each of 123 generated models, with a part or all of the model on the CPU. Three of the models still need a new plan now and then, which costs time but no memory: ZAYA1 has a convolution with one more row for each chat, Zonos 3 an operation with a row for each layer before it, and PLaMo 2 copies the recurrent states of the chats that are not in the ubatch back to the CPU.
- On Metal, a ubatch that has 20 or more tokens of each of several chats, but fewer than 20 for each of all chats, is not reserved. An example is a ubatch of 512 with 16 tokens for each of 32 chats: if it has 256 tokens of two chats, flash attention copies the K and V of both. For 25 chats at once these copies can be 25 times as large as the K and V of all cells of a layer, which would be too much to reserve. This affects the graphs without compacted tokens and the layers with a sliding window. If there is no memory for the copies, `llama_decode()` returns -2. A context without compacted tokens has this limit on upstream too, and there also for a single chat.
- The rest was measured with the 126 generated models that can be compacted (of the other 35 the gate refuses 31, and 4 are no decoders) on 2026-12-28. The random test ran with 20 contexts for each of 123 of them (the other three have positions for 256 tokens only), on the GPU of an M2 Pro, on the test device and with a part of the model or all of it on the CPU. A sweep on the GPU filled the cache in ubatches of 32, 64 and 256: one chat, four chats in one cache and four with a cache for each. No compute buffer grew in a decode, except at the limit for Metal above.
- Graphs without compacted tokens keep the behaviour of upstream as long as the context has not seen a compaction: with a part of the model on the CPU, the compute buffers of the host still grow in a decode.

## Execution Gating

Compacted-prefix execution requires all of the following:

- supported model architecture
- supported memory layout
- at most one sequence with a compacted prefix in the ubatch (unified cache), or a ubatch of one sequence (multi-stream cache). So compacted chats that generate at the same time take turns (docs/benchmark-fork-vs-upstream.md has the times)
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
