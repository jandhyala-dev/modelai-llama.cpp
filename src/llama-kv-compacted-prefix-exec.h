#pragma once

#include "llama-batch.h"
#include "llama-hparams.h"
#include "llama-kv-compacted-prefix.h"

#include "ggml.h"

struct llama_compacted_prefix_exec_candidate {
    llama_seq_id seq_id = -1;
    uint32_t n_tokens = 0;
    bool zero_beta = false; // true when all beta values are zero (selection-only pipeline)
};

// relative-position attention bias (T5 buckets, inkling2): the bias depends on the query-key distance,
// which a compacted key does not have, so the compaction gate refuses these models
// ("relative_position_bias"). T5 requires n_rel_attn_bkts in its GGUF (src/models/t5.cpp).
inline bool llama_compacted_prefix_has_relative_position_bias(const llama_hparams & hparams) {
    return hparams.n_rel_attn_bkts > 0 || hparams.n_relative > 0;
}

// a ubatch runs the compacted prefix of seq_id when all its tokens of seq_id lie at or after the live
// suffix. With allow_other_seqs (a unified cache: one attention stream) the ubatch may also hold tokens
// of other sequences, which get -inf on the compacted columns (llama_compacted_prefix_set_input_mask).
// A token of several sequences belongs to its first one, as in the mask of the live cells
bool llama_compacted_prefix_can_execute(
        llama_seq_id seq_id,
        const llama_compacted_prefix_store::sequence_state * state,
        const llama_ubatch & ubatch,
        llama_compacted_prefix_exec_candidate * out = nullptr,
        bool allow_other_seqs = false);

// seq_id: the sequence the compacted prefix belongs to; rows of other sequences get -inf
// (-1: every row belongs to it)
void llama_compacted_prefix_set_input_mask(
        ggml_tensor * dst,
        const llama_compacted_prefix_store::sequence_state & state,
        const llama_ubatch & ubatch,
        const llama_hparams & hparams,
        bool causal_attn,
        llama_seq_id seq_id = -1);

void llama_compacted_prefix_set_input_k(
        ggml_tensor * dst,
        const llama_compacted_prefix_store::layer_storage & layer);

// the inverse: takes the K of the compacted tokens back from a tensor of that shape (src->data: host memory)
void llama_compacted_prefix_read_k(
        const ggml_tensor * src,
        llama_compacted_prefix_store::layer_storage & layer);

void llama_compacted_prefix_set_input_v(
        ggml_tensor * dst,
        const llama_compacted_prefix_store::layer_storage & layer);

// max_alibi_bias: the value passed to ggml_soft_max_ext; with ALiBi it multiplies the KQ mask, and
// so this bias, by the head's slope, which is divided out here (beta enters the logits unscaled)
void llama_compacted_prefix_set_input_beta(
        ggml_tensor * dst,
        const llama_compacted_prefix_store::layer_storage & layer,
        uint32_t n_head,
        float max_alibi_bias = 0.0f);
