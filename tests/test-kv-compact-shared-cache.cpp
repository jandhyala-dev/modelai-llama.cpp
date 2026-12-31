// KV cache compaction on a cache shared by several sequences.
//
// The server's default (-np auto) runs 4 slots in one unified KV cache. On a unified
// cache that holds two sequences, this test checks that:
//   1. compacting seq 0 and reclaiming its compacted range succeeds while seq 1 holds cells,
//      and frees exactly seq 0's cells below the live suffix;
//   2. seq 0 then decodes as it does when it is alone in the cache;
//   3. a compacted prefix that is enabled without a reclaim is not attended together with
//      the original cells it replaces (no prefix counted twice);
//   4. seq 1 decodes as it did before seq 0 was compacted;
//   5. in a batch that holds a token of each sequence (the server batches its slots), seq 0 still
//      attends to its compacted prefix (one compacted sequence shares a ubatch with others on a
//      unified cache; two compacted sequences, or a multi-stream cache, split by sequence);
//   6. a reclaim while another sequence's decode is still in flight leaves that sequence intact;
//   7. a context shift keeps the replaced cells of an unreclaimed prefix hidden, and moves the compacted
//      tokens like live ones (K carries the rotation of its position);
//   8. a copy of a compacted sequence (llama_memory_seq_cp: the server starts n > 1 completions and
//      prompts with a shared prefix this way) attends to the compacted prefix like its source, also
//      when only a part of the sequence is copied. A copy adds to its target, and a removal or a copy that
//      leaves no compacted token does not bring back the tokens that the compaction dropped;
//   9. the query capture of the self-study methods sees every token when it starts after a normal
//      generation, whose graph the context reuses, and a removed callback is not called again;
//  10. a non-zero beta (the methods with a solver) stays in use after llama_memory_seq_rm, and follows a cut of the
//      compacted tokens;
//  11. a compaction first runs the K-shift or the copy to another stream that waits for the next decode, also while a
//      draft context computes in the same compute buffers or after a setting that makes the graphs larger, and gives an
//      error if that fails or if there is no memory for the larger graphs;
//  12. the cells of a sequence can lie anywhere in the cache.
// Every measurement uses fresh contexts, so no check removes decoded tokens except the oracle and
// the context shift, which run only where the memory supports them: on generated iSWA and hybrid
// models the oracle is skipped (sliding-window layers keep their own cells, a recurrent state cannot
// drop tokens), and the context shift needs llama_memory_can_shift.
//
// Usage: ./test-kv-compact-shared-cache -m stories15M-q4_0.gguf

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "src/llama-context.h"
#include "src/llama-kv-cache.h"
#include "src/llama-kv-compact-pipeline.h"
#include "src/llama-kv-compact-prefill-q.h"
#include "src/llama-kv-compact-self-study.h"
#include "src/llama-kv-compact-utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

constexpr int         n_prompt    = 192;
constexpr int         n_suffix    = 64;  // live tail kept as is
constexpr uint32_t    n_target    = 32;  // size of the compacted prefix
constexpr llama_pos   suffix_pos0 = n_prompt - n_suffix;
constexpr llama_token probe_token = 1;

// Two runs of the same computation in different contexts agree to float rounding
// (the active KV window, and with it the reduction order, can differ).
constexpr double same_cos     = 0.99999;
constexpr double same_max_abs = 2e-3;

int n_failed = 0;

void check(bool cond, const std::string & msg) {
    std::printf("  %s: %s\n", cond ? "PASS" : "FAIL", msg.c_str());
    if (!cond) {
        n_failed++;
    }
}

// a sampler for the backend whose graph needs more memory than there is
// (on the CPU the address sanitizer stops at such a size, unless its option allocator_may_return_null is set)
llama_sampler_ptr make_huge_sampler() {
    static llama_sampler_i iface = {
        /* .name              = */ [](const llama_sampler *) { return "huge"; },
        /* .accept            = */ nullptr,
        /* .apply             = */ [](llama_sampler *, llama_token_data_array *) {},
        /* .reset             = */ nullptr,
        /* .clone             = */ nullptr,
        /* .free              = */ nullptr,
        /* .backend_init      = */ [](llama_sampler *, ggml_backend_buffer_type_t, uint32_t) { return true; },
        /* .backend_accept    = */ nullptr,
        /* .backend_apply     = */ [](llama_sampler *, ggml_context * ctx, ggml_cgraph * gf, llama_sampler_data * data) {
            ggml_tensor * first = ggml_view_1d(ctx, data->logits, 1, 0);
            ggml_build_forward_expand(gf, ggml_repeat_4d(ctx, first, 1 << 30, 1 << 18, 1, 1)); // 1 PiB
        },
        /* .backend_set_input = */ nullptr,
        /* .backend_reset     = */ nullptr,
        /* .copy_state        = */ nullptr,
    };
    llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(chain.get(), llama_sampler_init(&iface, nullptr));
    return chain;
}

int fail(const std::string & msg) {
    std::fprintf(stderr, "test-kv-compact-shared-cache: %s\n", msg.c_str());
    return 1;
}

std::vector<llama_token> tokenize_n(llama_context * ctx, const std::string & para, int n) {
    std::string text;
    std::vector<llama_token> tokens;
    while ((int) tokens.size() < n) {
        text += para;
        tokens = common_tokenize(ctx, text, true, false);
    }
    tokens.resize(n);
    return tokens;
}

bool decode_seq(llama_context * ctx, const std::vector<llama_token> & tokens, llama_pos pos0, llama_seq_id seq, bool logits_last) {
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        common_batch_add(batch, tokens[i], pos0 + (llama_pos) i, {seq}, logits_last && i + 1 == tokens.size());
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc == 0;
}

// decode one more token of seq at pos and return its logits
bool probe(llama_context * ctx, llama_seq_id seq, llama_pos pos, std::vector<float> & out) {
    out.clear();
    if (!decode_seq(ctx, {probe_token}, pos, seq, true)) {
        return false;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const float * logits = llama_get_logits_ith(ctx, -1);
    out.assign(logits, logits + n_vocab);
    return true;
}

struct logit_diff {
    double cos;
    double max_abs;
};

logit_diff compare(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.empty() || a.size() != b.size()) {
        return { NAN, INFINITY };
    }
    double dot = 0.0, na = 0.0, nb = 0.0, mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return { NAN, INFINITY };
        }
        dot += double(a[i]) * b[i];
        na  += double(a[i]) * a[i];
        nb  += double(b[i]) * b[i];
        mx   = std::max(mx, std::fabs(double(a[i]) - double(b[i])));
    }
    return { dot / (std::sqrt(na) * std::sqrt(nb)), mx };
}

bool same(const logit_diff & d) {
    return d.cos >= same_cos && d.max_abs <= same_max_abs;  // false for NaN
}

std::string fmt(const logit_diff & d) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "cos=%.7f max_abs=%.3e", d.cos, d.max_abs);
    return buf;
}

std::vector<llama_pos> live_positions(llama_kv_cache * kv, llama_seq_id seq) {
    std::vector<llama_pos> out;
    kv->compacted_prefix_seq_positions(seq, 0, -1, out);
    std::sort(out.begin(), out.end());
    return out;
}

bool is_range(const std::vector<llama_pos> & v, llama_pos lo, llama_pos hi) {
    if ((llama_pos) v.size() != hi - lo) {
        return false;
    }
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i] != lo + (llama_pos) i) {
            return false;
        }
    }
    return true;
}

struct ctx_ptr {
    llama_context * ctx = nullptr;
    ~ctx_ptr() { if (ctx) { llama_free(ctx); } }
};

} // namespace

int main(int argc, char ** argv) {
    common_params params;
    params.sampling.seed   = 1234;
    params.n_ctx           = 1024;
    params.n_parallel      = 2;
    params.kv_unified      = true;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    common_init();

    common_init_result_ptr init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx0  = init->context();
    if (model == nullptr || ctx0 == nullptr) {
        return fail("failed to initialize model/context");
    }

    auto * kv0 = llama_kv_compact_get_cache(ctx0->get_memory());
    if (kv0 == nullptr) {
        return fail("test requires a llama_kv_cache memory backend");
    }
    if (!kv0->supports_compaction()) {
        std::printf("SKIP: model does not support compaction\n");
        return 0;
    }

    // the oracle removes tokens from the middle of an uncompacted cache: exact for a plain KV cache;
    // a recurrent state cannot drop them, and sliding-window layers keep their own cells of them
    const bool oracle_valid = !llama_model_is_recurrent(model) && !llama_model_is_hybrid(model) && llama_model_n_swa(model) == 0;
    const bool can_shift    = llama_memory_can_shift(llama_get_memory(ctx0));
    std::printf("oracle checks: %s, context shift: %s\n", oracle_valid ? "on" : "off", can_shift ? "on" : "off");

    const auto text_a = tokenize_n(ctx0,
        "The quarterly letter reviewed liquidity, capital allocation, recurring revenue, customer retention, and operating leverage. "
        "Management discussed cash flow discipline, pricing pressure, inventory turns, software adoption, and regional demand. ", n_prompt);
    const auto text_b = tokenize_n(ctx0,
        "Once upon a time there was a little cat named Whiskers who lived in a cozy house by the river. "
        "Every morning she watched the boats and dreamed about the sea. ", 512);
    const std::vector<llama_token> text_b_prompt(text_b.begin(), text_b.begin() + n_prompt);

    auto make_ctx = [&](uint32_t n_seq_max, bool unified = true, const std::function<void(llama_context_params &)> & change = {}) {
        llama_context_params cparams = common_context_params_to_llama(params);
        cparams.n_seq_max  = n_seq_max;
        cparams.kv_unified = unified;
        if (change) {
            change(cparams);
        }
        return llama_init_from_model(model, cparams);
    };
    auto kv_of = [](llama_context * ctx) {
        return ctx ? llama_kv_compact_get_cache(ctx->get_memory()) : nullptr;
    };
    // compact [p0, suffix_pos0) of seq to n_target tokens and enable execution; the pipelines read the
    // KV cache from the host, so the decode that wrote it must have finished
    auto compact = [&](llama_context * ctx, llama_kv_cache * kv, llama_seq_id seq, llama_pos p0 = 0) {
        llama_synchronize(ctx);
        llama_kv_compact_pipeline_stats stats = {};
        return kv->compacted_prefix_select_from_live_kv(seq, n_target, suffix_pos0, &stats, p0) &&
               kv->compacted_prefix_set_execution(seq, true);
    };
    // select has zero beta, the methods with a solver do not: give the compacted tokens of seq 0 values up to beta, no two alike
    auto set_beta = [](llama_kv_cache * kv, float beta) {
        for (auto & layer : kv->get_compacted_prefix()->get_seq(0)->layers) {
            for (size_t i = 0; i < layer.beta_data.size(); ++i) {
                layer.beta_data[i] = beta * (float) (i + 1) / (float) layer.beta_data.size();
            }
        }
        return kv->compacted_prefix_set_execution(0, true);
    };
    // logits of one token of seq 0 and one of seq 1, decoded in one batch
    auto probe_mixed = [&](llama_context * ctx, llama_pos pos, std::vector<float> & m0, std::vector<float> & m1) {
        llama_batch batch = llama_batch_init(2, 0, 1);
        common_batch_add(batch, probe_token, pos, {0}, true);
        common_batch_add(batch, probe_token, pos, {1}, true);
        const bool ok = llama_decode(ctx, batch) == 0;
        llama_batch_free(batch);
        if (!ok) {
            return false;
        }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        const float * l0 = llama_get_logits_ith(ctx, 0);
        const float * l1 = llama_get_logits_ith(ctx, 1);
        m0.assign(l0, l0 + n_vocab);
        m1.assign(l1, l1 + n_vocab);
        return true;
    };

    // ------------------------------------------------------------------
    std::printf("\n=== Reference: seq 0 alone in the cache, compacted and reclaimed ===\n");
    std::vector<float> logits_ref;
    {
        ctx_ptr c; c.ctx = make_ctx(1);
        auto * kv = kv_of(c.ctx);
        if (kv == nullptr || !decode_seq(c.ctx, text_a, 0, 0, false) || !compact(c.ctx, kv, 0)) {
            return fail("reference compaction failed");
        }
        if (!kv->compacted_prefix_reclaim_live_kv(0)) {
            return fail("reference reclaim failed (seq 0 is alone in its stream)");
        }
        if (!probe(c.ctx, 0, n_prompt, logits_ref)) {
            return fail("reference decode failed");
        }
    }

    // select keeps the earliest tokens of the range verbatim with zero beta, so compacting
    // [p0, suffix_pos0) to n_target tokens equals removing [p0 + n_target, suffix_pos0) from an
    // uncompacted cache: an oracle that does not use the compaction code
    auto oracle = [&](llama_pos p0, std::vector<float> & out) {
        ctx_ptr c; c.ctx = make_ctx(1);
        return c.ctx != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) &&
               llama_memory_seq_rm(llama_get_memory(c.ctx), 0, p0 + (llama_pos) n_target, suffix_pos0) &&
               probe(c.ctx, 0, n_prompt, out);
    };
    if (oracle_valid) {
        std::printf("\n=== Oracle: the reference equals the uncompacted cache without the dropped tokens ===\n");
        std::vector<float> logits;
        const bool ok = oracle(0, logits);
        const auto d = compare(logits, logits_ref);
        check(ok && same(d), "compacted and reclaimed seq 0 matches the oracle (" + fmt(d) + ")");
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Compaction that starts at p0 > 0 (the tokens below p0 stay live) ===\n");
    {
        constexpr llama_pos p0 = 16;
        std::vector<float> logits_nr, logits_rc;
        {
            ctx_ptr c; c.ctx = make_ctx(1);
            auto * kv = kv_of(c.ctx);
            const bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && compact(c.ctx, kv, 0, p0) &&
                            probe(c.ctx, 0, n_prompt, logits_nr);
            check(ok, "compaction from p0 succeeds; without a reclaim it decodes");
        }
        {
            ctx_ptr c; c.ctx = make_ctx(1);
            auto * kv = kv_of(c.ctx);
            const bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && compact(c.ctx, kv, 0, p0) &&
                            kv->compacted_prefix_reclaim_live_kv(0);
            std::vector<llama_pos> expect;
            for (llama_pos p = 0; p < p0; ++p) { expect.push_back(p); }
            for (llama_pos p = suffix_pos0; p < n_prompt; ++p) { expect.push_back(p); }
            check(ok && live_positions(kv, 0) == expect, "the reclaim keeps the cells below p0 and the live suffix");
            check(ok && probe(c.ctx, 0, n_prompt, logits_rc), "after the reclaim it decodes");
        }
        const auto d = compare(logits_nr, logits_rc);
        check(same(d), "with and without the reclaim it decodes the same (" + fmt(d) + ")");
        if (oracle_valid) {
            std::vector<float> logits_or;
            const bool ok_or = oracle(p0, logits_or);
            const auto d_or = compare(logits_rc, logits_or);
            check(ok_or && same(d_or), "it matches the oracle (" + fmt(d_or) + ")");
        }
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Control: the same in a two-sequence context with seq 1 empty ===\n");
    {
        ctx_ptr c; c.ctx = make_ctx(2);
        auto * kv = kv_of(c.ctx);
        std::vector<float> logits;
        const bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && compact(c.ctx, kv, 0) &&
                        kv->compacted_prefix_reclaim_live_kv(0) && probe(c.ctx, 0, n_prompt, logits);
        const auto d = compare(logits, logits_ref);
        check(ok && same(d), "matches the reference (" + fmt(d) + ")");
    }

    std::printf("\n=== Compacted prefix enabled without a reclaim ===\n");
    {
        ctx_ptr c; c.ctx = make_ctx(1);
        auto * kv = kv_of(c.ctx);
        std::vector<float> logits;
        const bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && compact(c.ctx, kv, 0) &&
                        probe(c.ctx, 0, n_prompt, logits);
        const auto d = compare(logits, logits_ref);
        check(ok && same(d), "the original prefix cells are not attended (" + fmt(d) + ")");
    }

    std::printf("\n=== Reclaim before the compacted prefix is in use ===\n");
    {
        // until the compacted tokens are in use nothing stands for the cells
        ctx_ptr c; c.ctx = make_ctx(1);
        auto * kv = kv_of(c.ctx);
        bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false);
        if (ok) {
            llama_synchronize(c.ctx);
            llama_kv_compact_pipeline_stats stats = {};
            ok = kv->compacted_prefix_select_from_live_kv(0, n_target, suffix_pos0, &stats, 0);
        }
        check(ok && !kv->compacted_prefix_reclaim_live_kv(0) && is_range(live_positions(kv, 0), 0, n_prompt),
              "it is refused and frees nothing");
        check(ok && kv->compacted_prefix_set_execution(0, true) && kv->compacted_prefix_reclaim_live_kv(0) &&
              is_range(live_positions(kv, 0), suffix_pos0, n_prompt), "it works once the prefix is in use");
    }

    std::printf("\n=== Library API ===\n");
    {
        ctx_ptr c; c.ctx = make_ctx(1);
        std::vector<float> logits;
        bool ok = c.ctx != nullptr && decode_seq(c.ctx, text_a, 0, 0, false);
        if (ok) {
            llama_compact_params cp = llama_compact_default_params();
            cp.method             = LLAMA_COMPACT_METHOD_SELECT;
            cp.target_tokens      = n_target;
            cp.live_suffix_tokens = n_suffix;
            cp.p0                 = -1;
            check(llama_kv_cache_compact(c.ctx, 0, cp) == -1, "llama_kv_cache_compact returns -1 for p0 = -1");
            cp.p0      = 0;
            cp.reclaim = false;
            ok = llama_kv_cache_compact(c.ctx, 0, cp) == (int32_t) n_target && probe(c.ctx, 0, n_prompt, logits);
        }
        const auto d = compare(logits, logits_ref);
        check(ok && same(d), "with reclaim = false it decodes like the reclaimed reference (" + fmt(d) + ")");
    }
    {
        // the state after a fit, whose options depend on how many tokens are dropped. Every fit starts from the same bytes
        ctx_ptr c; c.ctx = make_ctx(1);
        auto save = [&]() {
            std::vector<uint8_t> state(llama_state_seq_get_size(c.ctx, 0));
            state.resize(llama_state_seq_get_data(c.ctx, state.data(), state.size(), 0));
            return state;
        };
        const bool ok   = c.ctx != nullptr && decode_seq(c.ctx, text_a, 0, 0, false);
        const auto full = ok ? save() : std::vector<uint8_t>();
        auto fit = [&](float ratio, int32_t nnls_iters) {
            llama_compact_params cp = llama_compact_default_params();
            cp.method             = LLAMA_COMPACT_METHOD_SOLVER;
            cp.target_tokens      = n_target;
            cp.ratio              = ratio;
            cp.nnls_iters         = nnls_iters;
            cp.live_suffix_tokens = n_suffix;
            const bool fitted = !full.empty() && llama_state_seq_set_data(c.ctx, full.data(), full.size(), 0) == full.size() &&
                                llama_kv_cache_compact(c.ctx, 0, cp) == (int32_t) n_target;
            return fitted ? save() : std::vector<uint8_t>();
        };
        const auto want = fit(2.0f, -1);
        check(!want.empty() && fit(2.0f, 4) != want, "the number of iterations changes the result of a fit");
        check(fit(100.0f, -1) == want, "it does not depend on ratio if there is a target");
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Shared cache: seq 0 compacted while seq 1 holds cells ===\n");
    std::vector<float> logits_b_ref;  // seq 1 next to an uncompacted seq 0
    {
        ctx_ptr c; c.ctx = make_ctx(2);
        if (c.ctx == nullptr || !decode_seq(c.ctx, text_a, 0, 0, false) || !decode_seq(c.ctx, text_b_prompt, 0, 1, false) ||
            !probe(c.ctx, 1, n_prompt, logits_b_ref)) {
            return fail("seq 1 reference decode failed");
        }
    }
    {
        ctx_ptr c; c.ctx = make_ctx(2);
        auto * kv = kv_of(c.ctx);
        bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && decode_seq(c.ctx, text_b_prompt, 0, 1, false) &&
                  compact(c.ctx, kv, 0);
        const bool reclaim_ok = ok && kv->compacted_prefix_reclaim_live_kv(0);
        check(reclaim_ok, "seq 0 reclaim succeeds while seq 1 holds cells");
        check(reclaim_ok && is_range(live_positions(kv, 0), suffix_pos0, n_prompt), "seq 0 keeps exactly its live suffix");
        check(reclaim_ok && is_range(live_positions(kv, 1), 0, n_prompt), "seq 1 keeps all of its cells");
        check(reclaim_ok && kv->compacted_prefix_reclaim_live_kv(0), "a second reclaim is a no-op success");

        std::vector<float> l0, l1, tmp;
        ok = reclaim_ok && probe(c.ctx, 0, n_prompt, l0) && probe(c.ctx, 1, n_prompt, l1);
        const auto d0 = compare(l0, logits_ref);
        const auto d1 = compare(l1, logits_b_ref);
        check(ok && same(d0), "seq 0 decodes as when alone in the cache (" + fmt(d0) + ")");
        check(ok && same(d1), "seq 1 decodes as next to an uncompacted seq 0 (" + fmt(d1) + ")");
        check(ok && probe(c.ctx, 0, n_prompt + 1, tmp) && probe(c.ctx, 1, n_prompt + 1, tmp), "both sequences keep generating");
    }

    // ------------------------------------------------------------------
    // one token of each sequence in one batch (the server batches its slots) against the same tokens
    // decoded one sequence at a time, in two contexts set up alike
    auto mixed_vs_alone = [&](const char * title, bool unified, bool compact_b) {
        std::printf("\n=== %s ===\n", title);
        auto setup = [&](llama_context * ctx) {
            auto * kv = kv_of(ctx);
            return kv != nullptr && decode_seq(ctx, text_a, 0, 0, false) && decode_seq(ctx, text_b_prompt, 0, 1, false) &&
                   compact(ctx, kv, 0) && (!compact_b || compact(ctx, kv, 1)) &&
                   kv->compacted_prefix_reclaim_live_kv(0) && (!compact_b || kv->compacted_prefix_reclaim_live_kv(1));
        };
        std::vector<float> a0, a1, m0, m1;
        ctx_ptr ca; ca.ctx = make_ctx(2, unified);
        ctx_ptr cm; cm.ctx = make_ctx(2, unified);
        const bool ok_a = ca.ctx != nullptr && setup(ca.ctx) && probe(ca.ctx, 0, n_prompt, a0) && probe(ca.ctx, 1, n_prompt, a1);
        const bool ok_m = cm.ctx != nullptr && setup(cm.ctx) && probe_mixed(cm.ctx, n_prompt, m0, m1);
        const auto d0 = compare(m0, a0);
        const auto d1 = compare(m1, a1);
        check(ok_a && ok_m && same(d0), "seq 0 decodes as alone (" + fmt(d0) + ")");
        check(ok_a && ok_m && same(d1), "seq 1 decodes as alone (" + fmt(d1) + ")");
    };
    mixed_vs_alone("One compacted sequence in a two-sequence batch (unified: one ubatch)", true,  false);
    mixed_vs_alone("Two compacted sequences in one batch (split by sequence)",            true,  true);
    mixed_vs_alone("Multi-stream cache, kv_unified = false (split by sequence)",          false, false);

    std::printf("\n=== Multi-stream cache: reclaim in the sequence's own stream ===\n");
    {
        ctx_ptr c; c.ctx = make_ctx(2, false);
        auto * kv = kv_of(c.ctx);
        const bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && decode_seq(c.ctx, text_b_prompt, 0, 1, false) &&
                        compact(c.ctx, kv, 0) && kv->compacted_prefix_reclaim_live_kv(0);
        check(ok && is_range(live_positions(kv, 0), suffix_pos0, n_prompt) && is_range(live_positions(kv, 1), 0, n_prompt),
              "seq 0 keeps its live suffix, seq 1 all of its cells");
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Cells that are not next to each other ===\n");
    {
        // a compaction reads neighbouring cells in one go. This one keeps the tokens [48, 80) of seq 0
        constexpr llama_pos p0 = 48;

        // the next n tokens of seq, in the next cells. seq -1 removes seq 1
        struct block { llama_seq_id seq; int n; };

        enum mode { KEEP_SEQ_1, REMOVE_SEQ_1, ORACLE };
        auto run = [&](const std::vector<block> & blocks, mode m, std::vector<float> & out) {
            ctx_ptr c; c.ctx = make_ctx(2, true, [](llama_context_params & cparams) { cparams.n_ctx = 512; });
            auto * kv = kv_of(c.ctx);
            if (kv == nullptr) {
                return false;
            }
            llama_memory_t mem = llama_get_memory(c.ctx);
            llama_batch batch = llama_batch_init(512, 0, 1);
            llama_pos n_past[2] = { 0, 0 };
            bool ok = true;
            auto flush = [&]() {
                ok = ok && llama_decode(c.ctx, batch) == 0;
                common_batch_clear(batch);
            };
            for (const auto & b : blocks) {
                if (b.seq < 0) {
                    flush();
                    ok = ok && llama_memory_seq_rm(mem, 1, -1, -1);
                    continue;
                }
                for (int i = 0; i < b.n; ++i) {
                    const llama_pos pos = n_past[b.seq]++;
                    common_batch_add(batch, b.seq == 0 ? text_a[pos] : text_b[pos], pos, { b.seq }, false);
                }
            }
            flush();
            llama_batch_free(batch);
            ok = ok && n_past[0] == n_prompt;
            if (m == ORACLE) {
                return ok && llama_memory_seq_rm(mem, 0, p0 + (llama_pos) n_target, suffix_pos0) && probe(c.ctx, 0, n_prompt, out);
            }
            ok = ok && compact(c.ctx, kv, 0, p0);
            if (m == REMOVE_SEQ_1) {
                ok = ok && llama_memory_seq_rm(mem, 1, -1, -1); // the reclaim then moves the cells of seq 0
            }
            return ok && kv->compacted_prefix_reclaim_live_kv(0) && probe(c.ctx, 0, n_prompt, out);
        };

        std::vector<block> alternating;
        for (int i = 0; i < n_prompt; ++i) {
            alternating.push_back({ 0, 1 });
            alternating.push_back({ 1, 1 });
        }
        const std::vector<block> far_apart = { { 0, 64 }, { 1, 240 }, { 0, 128 } };
        const std::vector<block> wrapped   = { { 1, 448 }, { 0, 64 }, { -1, 0 }, { 0, 128 } };

        // The reference has its cells in the same places: the K and V of a quantized model depend on the batch too (on the
        // CPU: 1e-1 in the logits). Without an oracle it is a compaction of cells in a row
        std::vector<float> l_ref, l;
        auto check_layout = [&](const char * what, const std::vector<block> & blocks, mode m) {
            const bool ok = (oracle_valid ? run(blocks, ORACLE, l_ref) : run({ { 0, n_prompt } }, KEEP_SEQ_1, l_ref)) && run(blocks, m, l);
            const auto d = compare(l, l_ref);
            check(ok && same(d), std::string(what) + (m == REMOVE_SEQ_1 ? ", then alone" : "") + " (" + fmt(d) + ")");
        };
        for (const mode m : { KEEP_SEQ_1, REMOVE_SEQ_1 }) {
            check_layout("alternating with those of seq 1", alternating, m);
            check_layout("a block of seq 1 in between", far_apart, m);
        }
        check_layout("wrapped around the end of the cache", wrapped, KEEP_SEQ_1);
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Reclaim while another sequence's decode is in flight ===\n");
    {
        const std::vector<llama_token> b_head(text_b.begin(), text_b.begin() + 128);
        const std::vector<llama_token> b_tail(text_b.begin() + 128, text_b.end());

        // seq 1 next to seq 0, decoded in the same chunks with no compaction: the reference
        std::vector<float> ref1;
        {
            ctx_ptr r; r.ctx = make_ctx(2);
            const bool ok = r.ctx != nullptr && decode_seq(r.ctx, text_a, 0, 0, false) && decode_seq(r.ctx, b_head, 0, 1, false) &&
                            decode_seq(r.ctx, b_tail, 128, 1, false) && probe(r.ctx, 1, (llama_pos) text_b.size(), ref1);
            if (!ok) {
                return fail("in-flight reference decode failed");
            }
        }
        ctx_ptr c; c.ctx = make_ctx(2);
        auto * kv = kv_of(c.ctx);
        bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && decode_seq(c.ctx, b_head, 0, 1, false) &&
                  compact(c.ctx, kv, 0);
        // a decode without outputs returns before the backend finishes (the server does not
        // synchronize after such a prefill); the reclaim of seq 0 runs while it writes seq 1's cells
        ok = ok && decode_seq(c.ctx, b_tail, 128, 1, false);
        ok = ok && kv->compacted_prefix_reclaim_live_kv(0);
        std::vector<float> l1;
        ok = ok && probe(c.ctx, 1, (llama_pos) text_b.size(), l1);
        const auto d = compare(l1, ref1);
        check(ok && same(d), "seq 1 is intact (" + fmt(d) + ")");
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Copy of a compacted sequence ===\n");
    // An empty range from seq 1 must leave both the compacted prefix and the live tail of seq 0 intact.
    // Check the next decode too, since a copy between streams can be deferred until then.
    for (const bool unified : { true, false }) {
        ctx_ptr c; c.ctx = make_ctx(2, unified);
        auto * kv = kv_of(c.ctx);
        bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && compact(c.ctx, kv, 0) &&
                  kv->compacted_prefix_reclaim_live_kv(0);
        if (ok) {
            auto * mem = llama_get_memory(c.ctx);
            for (const llama_pos start : { 0, -1, 32 }) {
                llama_memory_seq_cp(mem, 1, 0, start, std::max(0, start));
                if (!kv->compacted_prefix_execution_enabled(0) || llama_memory_seq_pos_max(mem, 0) != n_prompt - 1) {
                    ok = false;
                    break;
                }
            }
        }
        std::vector<float> logits;
        ok = ok && probe(c.ctx, 0, n_prompt, logits);
        const auto d = compare(logits, logits_ref);
        check(ok && same(d), std::string("empty copy preserves the destination, ") +
              (unified ? "unified" : "separate streams") + " (" + fmt(d) + ")");
    }

    // seq 1 = the first p1 tokens of seq 0 (-1: all of them). Its next token must decode as the one of
    // seq 0 does when seq 0 itself is cut at p1. p1 below suffix_pos0 cuts the replaced range.
    auto copy_vs_source = [&](const char * what, llama_pos p1, bool reclaim, bool unified, float beta = 0.0f) {
        const llama_pos pos = p1 < 0 ? n_prompt : p1;
        auto setup = [&](llama_context * ctx) {
            auto * kv = kv_of(ctx);
            if (kv == nullptr || !decode_seq(ctx, text_a, 0, 0, false) || !compact(ctx, kv, 0)) {
                return false;
            }
            if (beta != 0.0f && !set_beta(kv, beta)) {
                return false;
            }
            return !reclaim || kv->compacted_prefix_reclaim_live_kv(0);
        };
        std::vector<float> src, dst;
        ctx_ptr cs; cs.ctx = make_ctx(2, unified);
        ctx_ptr cd; cd.ctx = make_ctx(2, unified);
        const bool ok_s = cs.ctx != nullptr && setup(cs.ctx) &&
                          (p1 < 0 || llama_memory_seq_rm(llama_get_memory(cs.ctx), 0, p1, -1)) && probe(cs.ctx, 0, pos, src);
        bool ok_d = cd.ctx != nullptr && setup(cd.ctx);
        if (ok_d) {
            llama_memory_seq_cp(llama_get_memory(cd.ctx), 0, 1, p1 < 0 ? -1 : 0, p1);
            ok_d = probe(cd.ctx, 1, pos, dst);
        }
        const auto d = compare(dst, src);
        check(ok_s && ok_d && same(d), std::string(what) + (reclaim ? ", reclaimed" : ", not reclaimed") + " (" + fmt(d) + ")");
        return dst;
    };
    for (const bool reclaim : { true, false }) {
        copy_vs_source("the whole sequence", -1, reclaim, true);
        copy_vs_source("the whole sequence to another stream", -1, reclaim, false);
        // a recurrent state is copied as a whole, and sliding-window layers keep their own cells
        if (oracle_valid) {
            copy_vs_source("up to a token of the live suffix",      n_prompt - 16,    reclaim, true);
            copy_vs_source("up to the end of the replaced range",   suffix_pos0,      reclaim, true);
            copy_vs_source("up to a token of the replaced range",   suffix_pos0 - 16, reclaim, true);
            const auto kept = copy_vs_source("up to a token of the kept tokens", n_target - 8, reclaim, true);
            const auto kept_beta = copy_vs_source("up to a token of the kept tokens, with beta", n_target - 8, reclaim, true, 1.0f);
            const auto d = compare(kept_beta, kept);
            check(std::isfinite(d.max_abs) && !same(d), "beta changes the logits of the cut (" + fmt(d) + ")");
        }
    }

    {
        // the target ran a compacted prefix of the same size before: its uploaded tensors must not be reused
        ctx_ptr c; c.ctx = make_ctx(2);
        auto * kv = kv_of(c.ctx);
        std::vector<float> tmp, dst;
        bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && decode_seq(c.ctx, text_b_prompt, 0, 1, false) &&
                  compact(c.ctx, kv, 0) && kv->compacted_prefix_reclaim_live_kv(0) &&
                  compact(c.ctx, kv, 1) && kv->compacted_prefix_reclaim_live_kv(1) && probe(c.ctx, 1, n_prompt, tmp);
        if (ok) {
            llama_memory_t mem = llama_get_memory(c.ctx);
            llama_memory_seq_rm(mem, 1, -1, -1);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            ok = probe(c.ctx, 1, n_prompt, dst);
        }
        const auto d = compare(dst, logits_ref);
        check(ok && same(d), "onto a sequence that ran its own compacted prefix (" + fmt(d) + ")");
    }

    // ------------------------------------------------------------------
    if (oracle_valid) {
        std::printf("\n=== Parts of a compacted sequence ===\n");
        // With and without a reclaim, and after a restore, a sequence has to decode as in a cache that only ever lost the
        // tokens that the compaction drops
        enum mode { PLAIN, MASKED, RECLAIMED };
        struct part {
            const char * what;
            llama_seq_id seq;    // the one to look at
            llama_pos    pos0;   // its first position after the operation
            bool         in_use; // whether it still has compacted tokens
            llama_pos    p0;     // of the compaction, which keeps [p0, p0 + n_target)
            llama_pos    next;   // the position of its next token
            std::function<bool(llama_context *, llama_memory_t)> op;
            // What the cache holds besides the sequence, before the compaction. It has to be there before the reference
            // drops its cells: else its tokens go to the cells that the reference has free and the others do not, the next
            // token adds up its attention in another order, and the weights of a quantized model turn the last bits of that
            // into 1e-1 of the logits. Two references without any compaction differ by as much
            std::function<bool(llama_context *)> before = {};
        };
        const auto cp = [](llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) {
            return [=](llama_context *, llama_memory_t mem) { llama_memory_seq_cp(mem, src, dst, p0, p1); return true; };
        };
        const auto rm = [](llama_pos p0, llama_pos p1) {
            return [=](llama_context *, llama_memory_t mem) { return llama_memory_seq_rm(mem, 0, p0, p1); };
        };
        std::vector<part> parts = {
            { "no operation",                                       0,   0, true,   0, n_prompt, rm(n_prompt, -1) },
            { "a copy from 16, inside the kept tokens",             1,  16, true,   0, n_prompt, cp(0, 1, 16, -1) },
            { "a copy from 32, the first dropped token",            1, 128, false,  0, n_prompt, cp(0, 1, 32, -1) },
            { "a copy from 64, inside the dropped tokens",          1, 128, false,  0, n_prompt, cp(0, 1, 64, -1) },
            { "a removal of [0, 16)",                               0,  16, true,   0, n_prompt, rm(0, 16) },
            { "a removal of [0, 32), all kept tokens",              0, 128, false,  0, n_prompt, rm(0, 32) },
            { "a removal of [0, 64), kept and dropped tokens",      0, 128, false,  0, n_prompt, rm(0, 64) },
            { "a removal of [16, 24)",                              0,   0, true,   0, n_prompt, rm(16, 24) },
            { "an empty copy from an empty sequence",               0,   0, true,   0, n_prompt, cp(1, 0, 0, 0) },
            { "a copy of [150, 180) from an empty sequence",        0,   0, true,   0, n_prompt, cp(1, 0, 150, 180) },
            { "a copy of [160, 192) from an uncompacted sequence",  0,   0, true,   0, n_prompt,
                [&](llama_context *, llama_memory_t mem) {
                    if (!llama_memory_seq_rm(mem, 0, 160, -1)) {
                        return false;
                    }
                    llama_memory_seq_cp(mem, 1, 0, 160, 192);
                    return true;
                },
                [&](llama_context * ctx) { return decode_seq(ctx, text_b_prompt, 0, 1, false); } },
            { "compaction from 16: a removal of [16, 48), all kept tokens", 0, 0, false, 16, n_prompt, rm(16, 48) },
            { "compaction from 16: a copy from 48",                 1, 128, false, 16, n_prompt, cp(0, 1, 48, -1) },
            { "compaction from 16: a copy from 8",                  1,   8, true,  16, n_prompt, cp(0, 1, 8, -1) },
        };
        if (can_shift) {
            // the kept tokens move apart
            parts.push_back({ "a removal of [0, 16) and a shift of the rest by -16", 0, 0, true, 0, n_prompt - 16,
                [](llama_context *, llama_memory_t mem) {
                    const bool ok = llama_memory_seq_rm(mem, 0, 0, 16);
                    llama_memory_seq_add(mem, 0, 16, -1, -16);
                    return ok;
                } });
            parts.push_back({ "a shift from 24 on by 8", 0, 0, true, 0, n_prompt + 8,
                [](llama_context *, llama_memory_t mem) { llama_memory_seq_add(mem, 0, 24, -1, 8); return true; } });
            parts.push_back({ "a shift from 24 on by 8, then a removal of the kept tokens", 0, 136, false, 0, n_prompt + 8,
                [](llama_context *, llama_memory_t mem) { llama_memory_seq_add(mem, 0, 24, -1, 8); return llama_memory_seq_rm(mem, 0, 0, 40); } });
        }
        for (const auto & t : parts) {
            bool ok = true;
            const auto run = [&](mode m, bool restore, std::vector<float> & out) {
                ctx_ptr c; c.ctx = make_ctx(2);
                auto * kv = kv_of(c.ctx);
                if (kv == nullptr || !decode_seq(c.ctx, text_a, 0, 0, false) || (t.before && !t.before(c.ctx))) {
                    return false;
                }
                llama_memory_t mem = llama_get_memory(c.ctx);
                if (m == PLAIN ? !llama_memory_seq_rm(mem, 0, t.p0 + (llama_pos) n_target, suffix_pos0) : !compact(c.ctx, kv, 0, t.p0)) {
                    return false;
                }
                if ((m == RECLAIMED && !kv->compacted_prefix_reclaim_live_kv(0)) || !t.op(c.ctx, mem)) {
                    return false;
                }
                llama_seq_id seq = t.seq;
                ctx_ptr r;
                if (restore) {
                    // into the other sequence of a new context
                    std::vector<uint8_t> state(llama_state_seq_get_size(c.ctx, seq));
                    r.ctx = make_ctx(2);
                    kv    = kv_of(r.ctx);
                    if (kv == nullptr || llama_state_seq_get_data(c.ctx, state.data(), state.size(), seq) != state.size() ||
                        llama_state_seq_set_data(r.ctx, state.data(), state.size(), 1 - seq) != state.size()) {
                        return false;
                    }
                    mem = llama_get_memory(r.ctx);
                    seq = 1 - seq;
                }
                ok = ok && llama_memory_seq_pos_max(mem, seq) == t.next - 1 &&
                     (m == PLAIN || (llama_memory_seq_pos_min(mem, seq) == t.pos0 && kv->compacted_prefix_execution_enabled(seq) == t.in_use));
                return probe(restore ? r.ctx : c.ctx, seq, t.next, out);
            };
            std::vector<float> l_plain, l_masked, l_reclaimed, l_masked_rs, l_reclaimed_rs;
            const bool ran = run(PLAIN, false, l_plain) && run(MASKED, false, l_masked) && run(RECLAIMED, false, l_reclaimed) &&
                             run(MASKED, true, l_masked_rs) && run(RECLAIMED, true, l_reclaimed_rs);
            logit_diff d = { 1.0, 0.0 };
            for (const auto * l : { &l_masked, &l_reclaimed, &l_masked_rs, &l_reclaimed_rs }) {
                const auto di = compare(*l, l_plain);
                d = { std::min(d.cos, di.cos), std::max(d.max_abs, di.max_abs) };
                if (!same(di)) {
                    d = di;
                    break;
                }
            }
            check(ran && ok, std::string(t.what) + ": its positions and whether it has compacted tokens");
            check(ran && same(d), std::string(t.what) + ": as without compaction (" + fmt(d) + ")");
        }
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Non-zero beta ===\n");
    {
        // the server starts each request with a seq_rm of what follows the cached tokens, here nothing
        auto run = [&](float beta, bool rm, std::vector<float> & out) {
            ctx_ptr c; c.ctx = make_ctx(1);
            auto * kv = kv_of(c.ctx);
            return kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && compact(c.ctx, kv, 0) && set_beta(kv, beta) &&
                   kv->compacted_prefix_reclaim_live_kv(0) &&
                   (!rm || llama_memory_seq_rm(llama_get_memory(c.ctx), 0, n_prompt, -1)) && probe(c.ctx, 0, n_prompt, out);
        };
        std::vector<float> l_zero, l_beta, l_rm;
        const bool ok = run(0.0f, false, l_zero) && run(1.0f, false, l_beta) && run(1.0f, true, l_rm);
        const auto d    = compare(l_beta, l_zero);
        const auto d_rm = compare(l_rm, l_beta);
        // relative to what beta changes, which is little if the logits of a generated model depend little on attention
        check(ok && std::isfinite(d.max_abs) && d.max_abs > 1e-5 && d_rm.max_abs <= 0.01 * d.max_abs,
              "a removal of no tokens keeps it (" + fmt(d_rm) + ", without beta: " + fmt(d) + ")");
    }
    if (oracle_valid) {
        // the uploaded beta has a row for each token of the ubatch: 32 compacted tokens for a ubatch of one token take as
        // much space as 16 for a ubatch of two
        auto run = [&](bool probe_before, float beta, std::vector<float> & out) {
            ctx_ptr c; c.ctx = make_ctx(1);
            auto * kv = kv_of(c.ctx);
            if (kv == nullptr || !decode_seq(c.ctx, text_a, 0, 0, false) || !compact(c.ctx, kv, 0) || !set_beta(kv, beta) ||
                !kv->compacted_prefix_reclaim_live_kv(0) || (probe_before && !probe(c.ctx, 0, n_prompt, out)) ||
                !llama_memory_seq_rm(llama_get_memory(c.ctx), 0, n_target/2, -1) ||
                !decode_seq(c.ctx, { probe_token, probe_token }, n_target/2, 0, true)) {
                return false;
            }
            const float * logits = llama_get_logits_ith(c.ctx, -1);
            out.assign(logits, logits + llama_vocab_n_tokens(llama_model_get_vocab(model)));
            return true;
        };
        std::vector<float> l_ref, l_cut, l_zero;
        const bool ok = run(false, 1.0f, l_ref) && run(true, 1.0f, l_cut) && run(false, 0.0f, l_zero);
        const auto d      = compare(l_cut, l_ref);
        const auto d_beta = compare(l_zero, l_ref);
        check(ok && std::isfinite(d_beta.max_abs) && d_beta.max_abs > 1e-5 && d.max_abs <= 0.01 * d_beta.max_abs,
              "a cut of the compacted tokens after a decode cuts it too (" + fmt(d) + ", without beta: " + fmt(d_beta) + ")");
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Query capture after one-token decodes ===\n");
    // the context reuses the graph of the last decode for the next one of the same shape
    {
        constexpr uint32_t n_generate = 8;

        ctx_ptr c; c.ctx = make_ctx(2);
        auto * kv = kv_of(c.ctx);
        std::vector<float> tmp;
        llama_q_capture_state queries;
        bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) &&
                  probe(c.ctx, 0, n_prompt, tmp) && probe(c.ctx, 0, n_prompt + 1, tmp);
        if (ok) {
            llama_kv_compact_prepare_q_capture(c.ctx, queries);
            ok = llama_kv_compact_self_study_generate(c.ctx, queries, n_generate, 0, 0.0f, 1);
        }
        uint32_t n_min = ok ? n_generate : 0;
        if (ok) {
            for (const auto & layout : kv->get_compacted_prefix()->get_layouts()) {
                n_min = std::min(n_min, queries.layers[layout.layer_id].n_tokens);
            }
        }
        check(ok && n_min == n_generate, "self-study captures the queries of all " + std::to_string(n_generate) +
              " tokens (" + std::to_string(n_min) + ")");
    }
    {
        const auto count_nodes = [](ggml_tensor *, bool ask, void * user_data) {
            *static_cast<int *>(user_data) += ask;
            return false;
        };
        int n_nodes = 0;

        ctx_ptr c; c.ctx = make_ctx(2);
        std::vector<float> tmp;
        bool ok = c.ctx != nullptr && decode_seq(c.ctx, text_b_prompt, 0, 1, false);

        // the first one-token decode builds the graph with the callback, the second one reuses it:
        // by then the owner of the callback has freed the user data
        if (ok) {
            llama_set_eval_callback(c.ctx, count_nodes, &n_nodes);
            ok = probe(c.ctx, 1, n_prompt, tmp);
        }
        const int n_set = n_nodes;
        if (ok) {
            llama_set_eval_callback(c.ctx, nullptr, nullptr);
            ok = probe(c.ctx, 1, n_prompt + 1, tmp);
        }
        const int n_removed = n_nodes;
        if (ok) {
            llama_set_eval_callback(c.ctx, count_nodes, &n_nodes);
            ok = probe(c.ctx, 1, n_prompt + 2, tmp);
        }
        check(ok && n_set > 0 && n_removed == n_set, "a removed callback is not called again (" + std::to_string(n_removed - n_set) + " calls)");
        check(ok && n_nodes > n_removed, "a callback is called from the next decode on");
    }

    if (can_shift) {
        std::printf("\n=== Context shift ===\n");
        // compact [16, 128) to the tokens [16, 48), then remove [0, n_rm) and shift the rest by -n_rm: with 32 the shift
        // removes 16 of the compacted tokens, with 16 it moves all of them
        constexpr llama_pos p0 = 16;
        for (const llama_pos n_rm : { 32, 16 }) {
            const std::string what = "by " + std::to_string(n_rm) + ": ";
            // one token before the shift: it uploads the compacted K, which the shift then changes
            auto shift_and_probe = [&](llama_context * ctx, std::vector<float> & out) {
                llama_memory_t mem = llama_get_memory(ctx);
                if (!probe(ctx, 0, n_prompt, out) || !llama_memory_seq_rm(mem, 0, 0, n_rm)) {
                    return false;
                }
                llama_memory_seq_add(mem, 0, n_rm, n_prompt + 1, -n_rm);
                return probe(ctx, 0, n_prompt + 1 - n_rm, out);
            };
            auto run = [&](bool reclaim, std::vector<float> & out) {
                ctx_ptr c; c.ctx = make_ctx(1);
                auto * kv = kv_of(c.ctx);
                if (kv == nullptr || !decode_seq(c.ctx, text_a, 0, 0, false) || !compact(c.ctx, kv, 0, p0)) {
                    return false;
                }
                if (reclaim && !kv->compacted_prefix_reclaim_live_kv(0)) {
                    return false;
                }
                return shift_and_probe(c.ctx, out);
            };
            // without a reclaim the replaced cells, now in [0, 128 - n_rm), must stay hidden, as after a reclaim
            std::vector<float> l_nr, l_rc;
            const bool ok = run(false, l_nr) && run(true, l_rc);
            const auto d = compare(l_nr, l_rc);
            check(ok && same(d), what + "without a reclaim it decodes as with one (" + fmt(d) + ")");

            // the same tokens without compaction. The K of a compacted token carries the rotation of its position, so a
            // shift has to rotate it as it rotates a live cell
            if (oracle_valid) {
                std::vector<float> l_or;
                ctx_ptr c; c.ctx = make_ctx(1);
                const bool ok_or = c.ctx != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) &&
                                   llama_memory_seq_rm(llama_get_memory(c.ctx), 0, p0 + (llama_pos) n_target, suffix_pos0) &&
                                   shift_and_probe(c.ctx, l_or);
                const auto d_or = compare(l_rc, l_or);
                check(ok && ok_or && same(d_or), what + "it decodes as the kept tokens do without compaction (" + fmt(d_or) + ")");
            }
        }
    }

    if (can_shift) {
        // If all tokens of a sequence move by the same distance, nothing changes for the next one. YaRN gives a K a magnitude
        // together with its rotation, and a shift must not give it a second time
        for (const bool yarn : { false, true }) {
            auto moved_by = [&](llama_pos shift, bool compaction, std::vector<float> & out) {
                ctx_ptr c; c.ctx = make_ctx(1, true, [&](llama_context_params & cparams) {
                    if (yarn) {
                        cparams.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_YARN;
                        cparams.rope_freq_scale   = 0.25f;
                    }
                });
                auto * kv = kv_of(c.ctx);
                if (kv == nullptr || !decode_seq(c.ctx, text_a, 0, 0, false) || (compaction && !compact(c.ctx, kv, 0)) ||
                    !probe(c.ctx, 0, n_prompt, out)) {
                    return false;
                }
                for (int i = 1; i <= 3; ++i) {
                    llama_memory_seq_add(llama_get_memory(c.ctx), 0, 0, -1, shift);
                    if (!probe(c.ctx, 0, n_prompt + i*(shift + 1), out)) {
                        return false;
                    }
                }
                return true;
            };
            for (const bool compaction : { false, true }) {
                std::vector<float> l_there, l_moved;
                const bool ok = moved_by(0, compaction, l_there) && moved_by(8, compaction, l_moved);
                const auto d = compare(l_moved, l_there);
                check(ok && same(d), std::string("three shifts of the whole sequence change nothing") + (yarn ? ", with YaRN" : "") +
                                     (compaction ? ", compacted (" : " (") + fmt(d) + ")");
            }
        }
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Compaction while an update of the cache is pending ===\n");
    {
        // llama_memory_seq_add() and a copy to another stream change K and V only with the next decode,
        // a compaction before it must not read the old ones
        auto compact_api = [&](llama_context * ctx, llama_seq_id seq) {
            llama_compact_params cp = llama_compact_default_params();
            cp.target_tokens      = n_target;
            cp.live_suffix_tokens = n_suffix;
            return llama_kv_cache_compact(ctx, seq, cp) == (int32_t) n_target;
        };
        std::vector<float> l_src, l_dst;
        {
            ctx_ptr c; c.ctx = make_ctx(2, false);
            check(c.ctx != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && compact_api(c.ctx, 0) &&
                  probe(c.ctx, 0, n_prompt, l_src), "a sequence of a cache with one stream per sequence is compacted");
        }
        {
            ctx_ptr c; c.ctx = make_ctx(2, false);
            bool ok = c.ctx != nullptr && decode_seq(c.ctx, text_a, 0, 0, false);
            if (ok) {
                llama_memory_seq_cp(llama_get_memory(c.ctx), 0, 1, -1, -1);
                ok = compact_api(c.ctx, 1) && probe(c.ctx, 1, n_prompt, l_dst);
            }
            const auto d = compare(l_dst, l_src);
            check(ok && same(d), "a copy that was never decoded is compacted like its source (" + fmt(d) + ")");
        }
        {
            // the reclaim packs the cells of the source, which the copy has not read yet
            auto copied = [&](bool compaction, std::vector<float> & out) {
                ctx_ptr c; c.ctx = make_ctx(2, false);
                if (c.ctx == nullptr || !decode_seq(c.ctx, text_a, 0, 0, false)) {
                    return false;
                }
                llama_memory_seq_cp(llama_get_memory(c.ctx), 0, 1, -1, -1);
                return (!compaction || compact_api(c.ctx, 0)) && probe(c.ctx, 1, n_prompt, out);
            };
            std::vector<float> l_cp, l_full;
            const bool ok = copied(true, l_cp) && copied(false, l_full);
            const auto d = compare(l_cp, l_full);
            check(ok && same(d), "a compaction of the source leaves the copy complete (" + fmt(d) + ")");
        }
        {
            ctx_ptr c; c.ctx = make_ctx(2, false);
            auto * kv = kv_of(c.ctx);
            bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false);
            if (ok) {
                llama_memory_seq_cp(llama_get_memory(c.ctx), 0, 1, -1, -1);
                ok = compact(c.ctx, kv, 0);
            }
            std::vector<float> logits;
            check(ok && !kv->compacted_prefix_reclaim_live_kv(0) && probe(c.ctx, 1, n_prompt, logits) &&
                  kv->compacted_prefix_reclaim_live_kv(0), "a reclaim is refused until the copy is done");
        }
        {
            // the decode loop of the server catches an exception, but nothing does that for a compaction
            llama_sampler_ptr huge = make_huge_sampler();
            ctx_ptr c; c.ctx = make_ctx(2, false);
            bool ok = c.ctx != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && llama_set_sampler(c.ctx, 0, huge.get());
            std::vector<float> logits;
            if (ok) {
                const bool compacted = compact_api(c.ctx, 0);
                check(!compacted && is_range(live_positions(kv_of(c.ctx), 0), 0, n_prompt),
                      "a compaction gives an error if there is no memory for the graphs of a new setting, and changes nothing");
                ok = llama_set_sampler(c.ctx, 0, nullptr) && compact_api(c.ctx, 0) && probe(c.ctx, 0, n_prompt, logits);
            }
            const auto d = compare(logits, l_src);
            check(ok && same(d), "it works without that setting (" + fmt(d) + ")");
        }
        if (can_shift && oracle_valid) {
            // the K-shift for the last 160 tokens of the prompt waits for the next decode
            auto shift = [&](llama_context * ctx) {
                llama_memory_t mem = llama_get_memory(ctx);
                if (!decode_seq(ctx, text_a, 0, 0, false) || !llama_memory_seq_rm(mem, 0, 0, 32)) {
                    return false;
                }
                llama_memory_seq_add(mem, 0, 32, n_prompt, -32);
                return true;
            };
            {
                // a sampler on the backend makes the graphs larger. It is a setting that only the next decode reserves for
                llama_sampler_ptr sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                for (int i = 0; i < 2000; ++i) {
                    llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(0.99f));
                }
                auto shifted = [&](bool compaction, bool sampling, std::vector<float> & out) {
                    ctx_ptr c; c.ctx = make_ctx(1);
                    return c.ctx != nullptr && shift(c.ctx) &&
                           (!sampling || llama_set_sampler(c.ctx, 0, sampler.get())) &&
                           (compaction ? compact_api(c.ctx, 0) : llama_memory_seq_rm(llama_get_memory(c.ctx), 0, n_target, suffix_pos0 - 32)) &&
                           llama_set_sampler(c.ctx, 0, nullptr) &&
                           probe(c.ctx, 0, n_prompt - 32, out);
                };
                std::vector<float> l_or, l_cp, l_smpl;
                const bool ok = shifted(false, false, l_or) && shifted(true, false, l_cp) && shifted(true, true, l_smpl);
                const auto d      = compare(l_cp, l_or);
                const auto d_smpl = compare(l_smpl, l_or);
                check(ok && same(d),      "right after a shift it matches the kept tokens without compaction (" + fmt(d) + ")");
                check(ok && same(d_smpl), "also after a new setting that makes the graphs larger (" + fmt(d_smpl) + ")");
            }
            {
                // A draft context allocates its graphs in the compute buffers of its target. The decode of a prompt without
                // outputs returns while the backend still computes (Metal), so the K-shift has to wait for the draft too
                const auto text_dft = tokenize_n(ctx0, "One day the cat found a small boat and asked the river where it went. ", 4000);
                auto run = [&](bool compaction, bool draft, std::vector<float> & out, std::vector<float> & out_dft) {
                    auto large = [](llama_context_params & cparams) {
                        cparams.n_ctx = cparams.n_batch = 4096;
                        cparams.n_ubatch = 2048;
                    };
                    ctx_ptr c; c.ctx = make_ctx(1, true, large);
                    ctx_ptr d; d.ctx = make_ctx(1, true, [&](llama_context_params & cparams) { large(cparams); cparams.ctx_other = c.ctx; });
                    if (c.ctx == nullptr || d.ctx == nullptr || !shift(c.ctx)) {
                        return false;
                    }
                    llama_synchronize(c.ctx);
                    if (draft && !decode_seq(d.ctx, text_dft, 0, 0, false)) {
                        return false;
                    }
                    return (!compaction || compact_api(c.ctx, 0)) &&
                           (!draft || probe(d.ctx, 0, (llama_pos) text_dft.size(), out_dft)) &&
                           (!compaction || probe(c.ctx, 0, n_prompt - 32, out));
                };
                std::vector<float> l_ref, l_busy, l_dft_ref, l_dft, unused;
                const bool ok = run(true, false, l_ref, unused) && run(false, true, unused, l_dft_ref) && run(true, true, l_busy, l_dft);
                const auto d     = compare(l_busy, l_ref);
                const auto d_dft = compare(l_dft, l_dft_ref);
                check(ok && same(d),     "right after a shift, while a draft context computes: the target (" + fmt(d) + ")");
                check(ok && same(d_dft), "right after a shift, while a draft context computes: the draft (" + fmt(d_dft) + ")");
            }
            {
                // The abort callback cannot stop a K-shift between two layers: the shift rotates the K of the cells in place, and
                // the next try would rotate the layers that were done once more. The callback is asked after every node of a
                // graph, so it stops after its n-th call, for several n. Only the CPU backend looks at it
                struct abort_state {
                    bool armed = false;
                    int  calls = 0;
                    int  after = 0;
                };
                auto run = [&](int after, bool compaction, std::vector<float> & out) {
                    abort_state abort;
                    ctx_ptr c; c.ctx = make_ctx(1, true, [](llama_context_params & cparams) { cparams.offload_kqv = false; });
                    if (c.ctx == nullptr || !shift(c.ctx)) {
                        return false;
                    }
                    llama_set_abort_callback(c.ctx, [](void * data) {
                        auto * state = static_cast<abort_state *>(data);
                        return state->armed && ++state->calls >= state->after;
                    }, &abort);
                    abort.after = after;
                    abort.armed = after > 0;
                    // the shift runs with the compaction, which goes on, or with a decode, which the callback then stops
                    bool done = true;
                    if (compaction) {
                        done = compact_api(c.ctx, 0);
                    } else if (abort.armed && decode_seq(c.ctx, { probe_token }, n_prompt - 32, 0, true)) {
                        // the callback was not asked often enough, or by a backend that does not ask it: the token is decoded
                        done = llama_memory_seq_rm(llama_get_memory(c.ctx), 0, n_prompt - 32, -1);
                    }
                    abort.armed = false;
                    return done && probe(c.ctx, 0, n_prompt - 32, out);
                };
                for (const bool compaction : { false, true }) {
                    std::vector<float> l_ref, l_abort;
                    bool ok = run(0, compaction, l_ref);
                    logit_diff d = { 1.0, 0.0 };
                    for (const int after : { 1, 2, 3, 5, 8, 13 }) {
                        ok = ok && run(after, compaction, l_abort);
                        const auto di = compare(l_abort, l_ref);
                        if (!ok || !same(di)) {
                            d = di;
                            break;
                        }
                        d = { std::min(d.cos, di.cos), std::max(d.max_abs, di.max_abs) };
                    }
                    check(ok && same(d), std::string("an abort during the shift does not rotate a layer twice, ") +
                          (compaction ? "with a compaction" : "with a decode") + " (" + fmt(d) + ")");
                }
            }
        }
    }

    std::printf("\n%s (%d failed)\n", n_failed == 0 ? "PASSED" : "FAILED", n_failed);
    return n_failed == 0 ? 0 : 1;
}
