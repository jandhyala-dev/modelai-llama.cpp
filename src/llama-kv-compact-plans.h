#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

// fork (modelai): the ubatches that the context saves a plan of the scheduler for, while compacted tokens are in use. A plan is good for
// a graph with the same operations on the same devices, if no tensor is larger. See llama_context::sched_plan_add()

// what the graphs of a context depend on
struct llama_kv_compact_plan_params {
    uint32_t n_seqs;       // the most sequences in a ubatch
    uint32_t n_tokens;     // the most tokens in a ubatch
    uint32_t n_host;       // an operation with more rows runs on another device than one with fewer, 0: there is no such difference
    bool     seq_rows;     // there are operations with a row for each token of a sequence
    bool     pads_outputs; // see llama_context::graph_pads_outputs()
    bool     no_outputs;   // the graph of a ubatch without outputs has other operations
    bool     all_outputs;  // every token is an output, as it is with embeddings
    bool     one_seq;      // the graph of a single sequence can need more memory than the one of all
    bool     any_seqs;     // so can the graph of any fewer sequences, for as many tokens of each as they have

    std::vector<uint32_t> rows_per_token; // how many rows the operations have for each token: 1, and others like the number of heads
};

// the largest ubatch that a plan has room for
struct llama_kv_compact_plan_shape {
    uint32_t n_ubatch     = 0; // tokens
    uint32_t n_seq_tokens = 0; // tokens of each sequence
    uint32_t n_slices     = 0; // sequences, see llama_kv_cache::get_n_kv_slices()
    uint32_t n_rows       = 0; // rows of the layers that compute the outputs only
    uint32_t n_outputs    = 0;

    bool has_room(const llama_kv_compact_plan_shape & ubatch) const {
        return ubatch.n_ubatch <= n_ubatch && ubatch.n_seq_tokens <= n_seq_tokens && ubatch.n_slices <= n_slices && ubatch.n_rows <= n_rows &&
               ubatch.n_outputs <= n_outputs;
    }
};

// The plans for all ubatches. The first one with room for a ubatch is the one for it
inline std::vector<llama_kv_compact_plan_shape> llama_kv_compact_plan_shapes(const llama_kv_compact_plan_params & params) {
    std::vector<llama_kv_compact_plan_shape> res;

    const uint32_t n_host = params.n_host;

    // the most tokens for which the operations with so many rows for each of them do not run on the other device
    std::vector<uint32_t> n_tokens_host;
    for (const uint32_t n_rows : params.rows_per_token) {
        n_tokens_host.push_back(n_host/n_rows);
    }
    std::sort(n_tokens_host.begin(), n_tokens_host.end());

    // Adds the plans for up to n_max tokens, n_seq_max of each sequence, and so many rows in the last layers and outputs. The number of
    // sequences shapes a graph too: recurrent layers have a state for each of them, and attention can have a stream or a list of cells for
    // each. All of them have as many tokens, so fewer sequences can have more tokens in all, or more rows, and then they need a plan of
    // their own
    const auto add = [&](uint32_t n_max, uint32_t n_seq_max, uint32_t n_rows_max, uint32_t n_outputs_max) {
        const size_t n_before = res.size();
        for (uint32_t n = params.n_seqs; n >= 1; --n) {
            const auto largest = [&](uint32_t n_seq_tokens) {
                llama_kv_compact_plan_shape ubatch;
                ubatch.n_ubatch     = n_seq_tokens*n;
                ubatch.n_seq_tokens = n_seq_tokens;
                ubatch.n_slices     = n;
                ubatch.n_rows       = params.pads_outputs ? std::min({ n_seq_tokens, n_rows_max/n, n_outputs_max })*n : std::min(n_seq_tokens*n, n_outputs_max);
                ubatch.n_outputs    = std::min(ubatch.n_rows, n_outputs_max); // 0 with more sequences than rows
                return ubatch;
            };
            const uint32_t n_seq_tokens = std::min(n_max/n, n_seq_max);
            if (n_seq_tokens == 0) {
                continue; // no ubatch has so many sequences
            }
            const bool has_plan = std::any_of(res.begin(), res.end(), [&](const auto & plan) {
                return plan.has_room(largest(n_seq_tokens)) && (plan.n_slices == 1 || n > 1 || !params.one_seq);
            });
            if (has_plan) {
                continue;
            }
            // a larger number of tokens is rounded up, as in llama_context::sched_reserve()
            llama_kv_compact_plan_shape plan = largest(n_max > n_host ? std::min((n_max + n - 1)/n, n_seq_max) : n_seq_tokens);
            if (!params.any_seqs) {
                plan.n_seq_tokens = n_seq_max;
            }
            res.push_back(plan);
        }
        std::reverse(res.begin() + n_before, res.end()); // fewer sequences first
    };

    // Operations with more than n_host rows run on another device, so ubatches of different sizes need different plans. The small ones
    // come first
    const auto add_outputs = [&](uint32_t n_max, uint32_t n_seq_max) {
        const uint32_t n_any = UINT32_MAX;
        if (params.all_outputs) {
            add(n_max, n_seq_max, n_any, n_any);
            return;
        }
        if (params.no_outputs) {
            add(n_max, n_seq_max, 0, 0);
        }
        for (const uint32_t n : n_tokens_host) {
            if (n < n_max && n_host > 0) {
                add(n_max, n_seq_max, n, n); // the last layer computes the outputs only
            }
        }
        if (n_max > n_host && n_host > 0 && params.pads_outputs) {
            add(n_max, n_seq_max, n_any, n_host); // one sequence has most of the outputs
        }
        add(n_max, n_seq_max, n_any, n_any);
    };
    std::vector<uint32_t> n_tokens_max = n_tokens_host;
    n_tokens_max.push_back(params.n_tokens);
    for (const uint32_t n : n_tokens_max) {
        const uint32_t n_max = std::min(n, params.n_tokens);
        if (n_max > n_host && n_host > 0 && params.seq_rows) {
            add_outputs(n_max, n_host);
        }
        add_outputs(n_max, n_max);
    }
    return res;
}
