#pragma once

#include "llama-kv-compact-solver.h"
#include "llama.h"

#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

// Maximum number of generation rounds for diversity.
#define LLAMA_KV_COMPACT_MAX_ROUNDS 8

// Configuration for self-study Q-capture generation
struct llama_kv_compact_self_study_config {
    uint32_t n_generate              = 2000;   // continuation tokens per round (V2: was 256)
    uint32_t max_queries_per_kv_head = 10000;  // subsample limit after GQA regrouping (V2: was 1024)
    int      nnls_iters              = 0;      // solver iterations (V2: 0 = lstsq+clamp)
    float    lambda                  = 1e-6f;  // solver regularization

    // Multi-round diversity (V2 — GAP-03)
    uint32_t n_rounds                = 3;      // generation rounds with different temperatures
    // Per-round sampling temperatures. Only the first n_rounds entries are used.
    // Rounds beyond the initializer list (i.e. rounds 4-8) default to 0.0f (greedy/argmax).
    float    temperatures[LLAMA_KV_COMPACT_MAX_ROUNDS] = {0.6f, 0.8f, 1.0f};  // per-round sampling temperature

    // Memory budget for Q-capture (V2 — M-01 fix).
    // Auto-reduces n_generate/n_rounds at runtime if the projected Q-capture
    // allocation would exceed this limit.  Prevents OOM on ≤16 GB machines.
    // Set to 0 to disable the guard (not recommended).
    uint32_t max_q_capture_mb = 1024;  // 1 GB default

    // First token of the generated text, see llama_kv_compact_first_token()
    llama_token first_token = LLAMA_TOKEN_NULL;
};

// Statistics output
struct llama_kv_compact_self_study_stats {
    double   generation_time_ms   = 0.0;
    double   q_capture_time_ms    = 0.0;
    double   solver_time_ms       = 0.0;
    uint32_t n_tokens_generated   = 0;
    uint32_t n_queries_per_head   = 0;
    uint32_t n_prefix_tokens      = 0;
    uint32_t n_selected_tokens    = 0;

    // diagnostics (Sprint 2)
    uint32_t n_layers_with_q      = 0;  // layers where Q was captured
    uint32_t n_dim_mismatches     = 0;  // tensors skipped due to dim mismatch
    float    q_norm_mean          = 0.0f;  // mean L2 norm of captured Q rows
    float    k_norm_mean          = 0.0f;  // mean L2 norm of extracted K rows
    float    beta_norm_mean       = 0.0f;  // mean L2 norm of fitted beta vectors
    float    beta_sparsity        = 0.0f;  // fraction of log-beta values near zero (weight ~ 1.0)
    float    fit_residual_mean    = 0.0f;  // mean relative error from fit_beta
};

// Q-capture state (user_data for cb_eval callback)
//
// During autoregressive generation, the cb_eval callback writes post-RoPE Q
// tensor data into this structure.  Data is laid out token-major per layer:
//   layers[il].data = [tok0_head0..headN, tok1_head0..headN, ...]
// where each element is n_embd_head floats.  The regroup functions convert
// this to per-KV-head matrices for the solver.
struct llama_q_capture_state {
    bool    active   = false;
    int32_t n_layers = 0;

    struct layer_q {
        uint32_t n_embd_head  = 0;
        uint32_t n_head_q     = 0;
        uint32_t n_tokens     = 0;   // committed tokens
        bool     has_pending  = false;  // true if current step wrote data
        size_t   pending_off  = 0;      // offset of pending data in data[]
        std::vector<float> data;    // token-major: [tok0_head0..headN, tok1_head0..headN, ...]
        uint32_t    n_dim_mismatches = 0;             // tensors skipped due to dim mismatch
        std::string last_accepted_tensor_name;        // name of last tensor that passed all checks
    };
    std::vector<layer_q> layers;    // indexed by il

    // An exception in the callback, most likely because there is no memory for the queries. It must not pass through the decode, so
    // finalize_step() throws it.
    std::exception_ptr error;

    // Initialize per-layer storage for n_layers layers.
    // n_reserve: expected number of tokens (pre-allocates to avoid hot-path realloc).
    // Must be called before activating the callback.
    void reset(int32_t n_layers, uint32_t n_embd_head, uint32_t n_head_q,
               uint32_t n_reserve = 0);

    // Write tensor data for layer il.  Called from the cb_eval receive phase.
    //
    // Overwrite strategy: multiple 3D Qcur-prefixed tensors may fire per layer
    // per decode step (e.g. Qcur after RoPE, Qcur_normed after norm).  Only
    // the last one per step is kept.  First call for a layer in a step appends;
    // subsequent calls overwrite at the same offset.
    void append_from_tensor(int32_t il, const struct ggml_tensor * t);

    // Finalize the current decode step: commit pending data across all layers.
    // Must be called by the generation loop after each llama_decode(). Throws if the callback could not store the queries.
    void finalize_step();
};

// cb_eval callback function for Q-capture.
//
// Ask phase (ask=true):  returns true for the self-attention queries, which the scheduler then passes to the receive phase
//   (dimension filtering deferred to append_from_tensor in the receive phase), and false for all other nodes
// Receive phase (ask=false): copies GPU-synced tensor data into the capture state. Returns true, false would cancel the graph
bool llama_q_capture_eval_callback(struct ggml_tensor * t, bool ask, void * user_data);

// ---------------------------------------------------------------------------
// Autoregressive generation loop (slice 6b-4)
// ---------------------------------------------------------------------------

struct llama_context;
struct llama_hparams;

// llama_decode() of tokens that follow each other in any sequence (llama_batch_get_one() only knows sequence 0).
// The last token has an output. An exception out of the decode ends the process, as in the decodes of the requests: it can have
// interrupted a change of the cells, and a compaction that fails must not go on with them.
int32_t llama_kv_compact_decode(
        struct llama_context * ctx,
        llama_seq_id seq_id,
        llama_pos pos0,
        const llama_token * tokens,
        uint32_t n_tokens);

// The first token of a text that continues a sequence: first_token, or if it is LLAMA_TOKEN_NULL the most likely one after
// the last decode. The context does not know which sequence that was, so a caller with more than one gives the token.
// Returns LLAMA_TOKEN_NULL if there are no logits.
llama_token llama_kv_compact_first_token(struct llama_context * ctx, llama_token first_token);

// The number of tokens whose queries of all layers fit into max_mb, at least 1. No limit if max_mb is 0.
uint32_t llama_kv_compact_q_capture_max_tokens(const struct llama_hparams & hparams, uint32_t max_mb);

// Generate n_generate continuation tokens from the current state of the sequence,
// capturing post-RoPE Q tensors into q_state via cb_eval.
//
// The text is written into the memory of the sequence and removed again: the sequence is as it was before, also its
// recurrent state and its sliding window. If that fails, the sequence is removed from the memory and the result is false.
//
// temperature controls sampling diversity:
//   - 0.0 = greedy (argmax)
//   - > 0.0 = softmax(logits / temp) with random sampling
//
// Caller contract:
//   - first_token is the first token of the text. LLAMA_TOKEN_NULL: it is sampled from the logits of
//     the last decode, which has to be the one of this sequence
//   - the adapters of the context are the ones of the sequence, and llama_set_embeddings() is off
//   - q_state must be initialized via reset() before this call
//   - KV cache must have room for n_generate additional tokens
//
// Returns true if at least one token was generated.
bool llama_kv_compact_self_study_generate(
        struct llama_context * ctx,
        llama_q_capture_state & q_state,
        uint32_t n_generate,
        llama_seq_id seq_id,
        float temperature = 0.0f,
        uint32_t seed = 42,
        llama_token first_token = LLAMA_TOKEN_NULL);

// ---------------------------------------------------------------------------
// GQA regrouping + subsampling (slice 6b-3)
// ---------------------------------------------------------------------------

// Regroup captured Q vectors for a single KV head.
//
// From token-major capture data, extracts Q vectors for the n_rep Q heads
// that map to KV head h_kv, producing a matrix of [n_rep * n_tokens, n_embd_head].
//
// For Qwen3-14B (n_head_q=40, n_head_kv=8, n_rep=5):
//   256 tokens * 5 Q heads = 1280 rows of 128 floats.
//
// Returns false if layer has no captured data.
bool llama_q_capture_regroup_for_kv_head(
        const llama_q_capture_state & q_state,
        int32_t   il,
        uint32_t  h_kv,
        uint32_t  n_head_kv,
        llama_kv_compact_matrix & out);

// Subsample a Q matrix to at most max_queries rows via uniform stride.
// Operates in-place on the input matrix.
// No-op if rows <= max_queries.
void llama_q_capture_subsample(
        llama_kv_compact_matrix & mat,
        uint32_t max_queries);

// ---------------------------------------------------------------------------
// Self-study pipeline entry point (slice 6b-5)
// ---------------------------------------------------------------------------

class llama_kv_cache;

// Full self-study compaction pipeline: Q-capture generation → selection → solver.
//
// Replaces cache-key surrogates with real post-RoPE Q vectors captured from
// autoregressive continuation of the prefix.
//
// Pipeline:
//   1. Initialize Q-capture state from model hparams
//   2. Generate n_generate continuation tokens, capturing Q via cb_eval (6b-4)
//   3. For each layer, for each KV head:
//      a. Regroup captured Q for this KV head (GQA mapping) (6b-3)
//      b. Subsample to max_queries_per_kv_head
//      c. Extract full K/V from live cache
//      d. Accumulate attention scores, select top-k positions
//   4. Aggregate selection across all heads → global top-k
//   5. Configure compacted prefix store with selected positions
//   6. For each layer, for each KV head:
//      a. Gather selected K, fit beta via NNLS, fit V via least-squares
//      b. Write compacted K/V/beta payloads
//
// Caller contract:
//   - The one of llama_kv_compact_self_study_generate() for the context, config.first_token is the first token of the text
//   - KV cache must have room for config.n_generate additional tokens
//   - live_suffix_pos0 must be > p0
//   - target_tokens must be > 0
//
// Returns true on success.  Populates stats if non-null.
bool llama_kv_compact_self_study_from_live_kv(
        struct llama_context * ctx,
        llama_kv_cache       & kv,
        llama_seq_id           seq_id,
        uint32_t               target_tokens,
        llama_pos              live_suffix_pos0,
        const llama_kv_compact_self_study_config & config,
        llama_kv_compact_self_study_stats * stats = nullptr,
        llama_pos p0 = 0);

// ---------------------------------------------------------------------------
// Chunked self-study pipeline (Phase 6)
// ---------------------------------------------------------------------------

// Chunked self-study: combines chunked selection with real Q-capture.
//
// For long-context prefixes (>chunk_size tokens), splits the prefix into
// fixed-size chunks, scores real Q against per-chunk K using Metal GPU,
// selects top-k per chunk with proportional budgets, then runs full-prefix
// solver with the globally merged selection set.
//
// Pipeline:
//   1. Multi-round Q-capture generation (same as self-study)
//   2. GQA regroup + subsample + Q/K norm matching per head
//   3. Per-chunk scoring with proportional budget allocation:
//      - Extract chunk K, score normalized Q against it (Metal GPU)
//      - Top-k per chunk, merge globally
//   4. Full-prefix solver: extract full K/V, fit beta + V, write payloads
//
// Delegates to non-chunked self-study if prefix <= chunk_size.
//
// Caller contract: same as llama_kv_compact_self_study_from_live_kv.
bool llama_kv_compact_chunked_self_study_from_live_kv(
        struct llama_context * ctx,
        llama_kv_cache       & kv,
        llama_seq_id           seq_id,
        uint32_t               target_tokens,
        llama_pos              live_suffix_pos0,
        const llama_kv_compact_self_study_config & config,
        llama_kv_compact_self_study_stats * stats = nullptr,
        llama_pos p0 = 0,
        uint32_t chunk_size = 8192);
