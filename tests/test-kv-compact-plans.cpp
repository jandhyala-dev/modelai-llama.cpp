// The plans that a context saves while compacted tokens are in use (src/llama-kv-compact-plans.h). Goes through all ubatches of many
// contexts: there has to be a plan with room for each of them, and every operation has to run on the same device as in the plan.
// test-kv-compact-memory checks with real graphs that this is all a graph depends on

#include "src/llama-kv-compact-plans.h"

#include <cstdio>
#include <string>

namespace {

// why the plan is not good for the ubatch, or nullptr
const char * why_not(const llama_kv_compact_plan_params & params, const llama_kv_compact_plan_shape * plan, const llama_kv_compact_plan_shape & ubatch) {
    if (plan == nullptr) {
        return "there is no plan";
    }
    const uint32_t n_seq_tokens_plan = plan->n_ubatch/plan->n_slices;
    // whether both operations run on the device or both on the CPU
    const auto same = [&](uint32_t n_rows, uint32_t n_rows_plan) {
        return params.n_host == 0 || (n_rows > params.n_host) == (n_rows_plan > params.n_host);
    };
    // the same for the operations with several rows for each token
    const auto same_all = [&](uint32_t n_tokens, uint32_t n_tokens_plan) {
        return std::all_of(params.rows_per_token.begin(), params.rows_per_token.end(), [&](uint32_t n) { return same(n_tokens*n, n_tokens_plan*n); });
    };
    return
        plan->n_ubatch < ubatch.n_ubatch || plan->n_slices  < ubatch.n_slices ||
        plan->n_rows   < ubatch.n_rows   || plan->n_outputs < ubatch.n_outputs   ? "no room" :
        params.any_seqs && n_seq_tokens_plan < ubatch.n_seq_tokens               ? "no room for the tokens of a sequence" :
        params.one_seq && ubatch.n_slices == 1 && plan->n_slices != 1            ? "a single sequence can need more memory" :
        params.no_outputs && (ubatch.n_outputs == 0) != (plan->n_outputs == 0)   ? "other operations without outputs" :
        !same_all(ubatch.n_ubatch, plan->n_ubatch)                               ? "other devices: rows for each token" :
        params.seq_rows && !same(ubatch.n_seq_tokens, n_seq_tokens_plan)         ? "other devices: a row for each token of a sequence" :
        !same(ubatch.n_outputs, plan->n_outputs)                                 ? "other devices: a row for each output" :
        !same_all(ubatch.n_rows, plan->n_rows)                                   ? "other devices: rows of the last layers" :
        nullptr;
}

} // namespace

int main() {
    long   n_ubatches = 0;
    long   n_failed   = 0;
    size_t n_most     = 0;
    for (const uint32_t n_tokens_max : { 8, 20, 31, 32, 33, 64, 100 })
    for (const uint32_t n_seqs_max : { 1, 2, 3, 4, 5, 8, 31, 32, 40 })
    for (const uint32_t n_host : { 0, 15, 31 })
    for (const std::vector<uint32_t> & rows_per_token : { std::vector<uint32_t> { 1 }, { 1, 4 }, { 1, 2, 8 }, { 1, 3, 40 } })
    for (uint32_t kind = 0; kind < 64; ++kind) {
        llama_kv_compact_plan_params params;
        params.n_seqs         = n_seqs_max;
        params.n_tokens       = n_tokens_max;
        params.n_host         = std::min(n_host, n_tokens_max*rows_per_token.back()); // as in llama_context::sched_plan_add()
        params.seq_rows       = kind & 1;
        params.pads_outputs   = kind & 2;
        params.no_outputs     = kind & 4;
        params.one_seq        = kind & 8;
        params.any_seqs       = kind & 16;
        params.all_outputs    = kind & 32;
        params.rows_per_token = rows_per_token;

        const auto plans = llama_kv_compact_plan_shapes(params);
        n_most = std::max(n_most, plans.size());
        if (kind % 8 == 0 && n_host == 0 && !params.any_seqs && plans.size() > (params.one_seq && n_seqs_max > 1 ? 2 : 1)) {
            n_failed++;
            std::printf("FAIL: %zu plans for ubatches of %u tokens of up to %u sequences, with all layers on the device\n", plans.size(), n_tokens_max, n_seqs_max);
        }

        std::vector<bool> is_used(plans.size());
        for (const auto & plan : plans) {
            if (plan.n_slices == 0 || plan.n_slices > n_seqs_max || plan.n_ubatch < plan.n_slices || plan.n_rows > plan.n_ubatch || plan.n_outputs > plan.n_rows ||
                    (params.all_outputs && plan.n_outputs != plan.n_ubatch)) {
                n_failed++;
                std::printf("FAIL: a plan for %u tokens of %u sequences with %u rows and %u outputs\n", plan.n_ubatch, plan.n_slices, plan.n_rows, plan.n_outputs);
            }
        }

        const auto check = [&](uint32_t n_seqs, uint32_t n_seq_tokens, uint32_t n_rows, uint32_t n_outputs) {
            const llama_kv_compact_plan_shape ubatch = { n_seqs*n_seq_tokens, n_seq_tokens, n_seqs, n_rows, n_outputs };
            const auto plan = std::find_if(plans.begin(), plans.end(), [&](const auto & cur) { return cur.has_room(ubatch); });
            const char * why = why_not(params, plan == plans.end() ? nullptr : &*plan, ubatch);
            if (plan != plans.end()) {
                is_used[plan - plans.begin()] = true;
            }
            n_ubatches++;
            if (why != nullptr && n_failed++ < 10) {
                std::printf("FAIL: %s: %u sequences with %u tokens each, %u outputs, %u rows. Up to %u tokens and %u sequences, %u rows on the CPU, up to %u for each token%s%s%s%s%s%s\n",
                        why, n_seqs, n_seq_tokens, n_outputs, n_rows, n_tokens_max, n_seqs_max, params.n_host, rows_per_token.back(),
                        params.seq_rows     ? ", rows for the tokens of a sequence" : "",
                        params.pads_outputs ? ", pads the outputs"                  : "",
                        params.no_outputs   ? ", other graph without outputs"       : "",
                        params.all_outputs  ? ", all tokens are outputs"            : "",
                        params.one_seq      ? ", one sequence can need more"        : "",
                        params.any_seqs     ? ", fewer sequences can need more"     : "");
            }
        };
        for (uint32_t n_seqs = 1; n_seqs <= n_seqs_max; ++n_seqs) {
            for (uint32_t n_seq_tokens = 1; n_seq_tokens*n_seqs <= n_tokens_max; ++n_seq_tokens) {
                for (uint32_t n_outputs = params.all_outputs ? n_seq_tokens*n_seqs : 0; n_outputs <= n_seq_tokens*n_seqs; ++n_outputs) {
                    if (!params.pads_outputs) {
                        check(n_seqs, n_seq_tokens, n_outputs, n_outputs);
                        continue;
                    }
                    // as many rows of each sequence as the one with the most outputs has
                    for (uint32_t n_seq = (n_outputs + n_seqs - 1)/n_seqs; n_seq <= std::min(n_seq_tokens, n_outputs); ++n_seq) {
                        check(n_seqs, n_seq_tokens, n_seq*n_seqs, n_outputs);
                    }
                }
            }
        }
        for (size_t i = 0; i < plans.size(); ++i) {
            if (!is_used[i] && n_failed++ < 10) {
                std::printf("FAIL: the plan for %u tokens of %u sequences with %u rows and %u outputs is for no ubatch. Up to %u tokens and %u sequences, "
                        "%u rows on the CPU, up to %u for each token, kind %u\n", plans[i].n_ubatch, plans[i].n_slices, plans[i].n_rows, plans[i].n_outputs,
                        n_tokens_max, n_seqs_max, params.n_host, rows_per_token.back(), kind);
            }
        }
    }
    std::printf("%ld ubatches, %ld failed, up to %zu plans\n", n_ubatches, n_failed, n_most);
    return n_failed > 0 ? 1 : 0;
}
