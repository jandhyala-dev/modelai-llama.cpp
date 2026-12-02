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
//      attends to its compacted prefix.
//
// Usage: ./test-kv-compact-shared-cache -m stories15M-q4_0.gguf

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "src/llama-context.h"
#include "src/llama-kv-cache.h"
#include "src/llama-kv-compact-pipeline.h"
#include "src/llama-kv-compact-utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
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
    params.sampling.seed  = 1234;
    params.n_ctx          = 1024;
    params.n_parallel     = 2;
    params.kv_unified     = true;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    common_init();

    common_init_result_ptr init = common_init_from_params(params);
    llama_model   * model      = init->model();
    llama_context * ctx_shared = init->context();
    if (model == nullptr || ctx_shared == nullptr) {
        return fail("failed to initialize model/context");
    }

    auto * kv_shared = llama_kv_compact_get_cache(ctx_shared->get_memory());
    if (kv_shared == nullptr) {
        return fail("test requires a llama_kv_cache memory backend");
    }
    if (!kv_shared->supports_compaction()) {
        std::printf("SKIP: model does not support compaction\n");
        return 0;
    }

    const auto text_a = tokenize_n(ctx_shared,
        "The quarterly letter reviewed liquidity, capital allocation, recurring revenue, customer retention, and operating leverage. "
        "Management discussed cash flow discipline, pricing pressure, inventory turns, software adoption, and regional demand. ", n_prompt);
    const auto text_b = tokenize_n(ctx_shared,
        "Once upon a time there was a little cat named Whiskers who lived in a cozy house by the river. "
        "Every morning she watched the boats and dreamed about the sea. ", n_prompt);

    auto make_ctx = [&](uint32_t n_seq_max) {
        llama_context_params cparams = common_context_params_to_llama(params);
        cparams.n_seq_max = n_seq_max;
        return llama_init_from_model(model, cparams);
    };

    // compact seq 0 to n_target tokens, keeping [suffix_pos0, n_prompt) live, and enable execution;
    // the pipelines read the KV cache from the host, so the decode that wrote it must have finished
    auto compact_seq0 = [&](llama_context * ctx, llama_kv_cache * kv) {
        llama_synchronize(ctx);
        llama_kv_compact_pipeline_stats stats = {};
        return kv->compacted_prefix_select_from_live_kv(0, n_target, suffix_pos0, &stats) &&
               kv->compacted_prefix_set_execution(0, true);
    };

    // ------------------------------------------------------------------
    std::printf("\n=== Reference: seq 0 alone in the cache, compacted and reclaimed ===\n");
    std::vector<float> logits_ref;
    {
        ctx_ptr c; c.ctx = make_ctx(1);
        auto * kv = c.ctx ? llama_kv_compact_get_cache(c.ctx->get_memory()) : nullptr;
        if (kv == nullptr || !decode_seq(c.ctx, text_a, 0, 0, false) || !compact_seq0(c.ctx, kv)) {
            return fail("reference compaction failed");
        }
        if (!kv->compacted_prefix_reclaim_live_kv(0)) {
            return fail("reference reclaim failed (seq 0 is alone in its stream)");
        }
        if (!probe(c.ctx, 0, n_prompt, logits_ref)) {
            return fail("reference decode failed");
        }
    }

    // ------------------------------------------------------------------
    // select keeps the earliest tokens of the range verbatim with zero beta, so compacting
    // [p0, suffix_pos0) to n_target tokens equals removing [p0 + n_target, suffix_pos0) from an
    // uncompacted cache: an oracle that does not use the compaction code
    auto oracle = [&](llama_pos p0, std::vector<float> & out) {
        ctx_ptr c; c.ctx = make_ctx(1);
        return c.ctx != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) &&
               llama_memory_seq_rm(llama_get_memory(c.ctx), 0, p0 + (llama_pos) n_target, suffix_pos0) &&
               probe(c.ctx, 0, n_prompt, out);
    };

    std::printf("\n=== Oracle: the reference equals the uncompacted cache without the dropped tokens ===\n");
    {
        std::vector<float> logits;
        const bool ok = oracle(0, logits);
        const auto d = compare(logits, logits_ref);
        check(ok && same(d), "compacted and reclaimed seq 0 matches the oracle (" + fmt(d) + ")");
    }

    std::printf("\n=== Compaction that starts at p0 > 0 (the tokens below p0 stay live) ===\n");
    {
        constexpr llama_pos p0 = 16;
        ctx_ptr c; c.ctx = make_ctx(1);
        auto * kv = c.ctx ? llama_kv_compact_get_cache(c.ctx->get_memory()) : nullptr;
        bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false);
        if (ok) {
            llama_synchronize(c.ctx);
            llama_kv_compact_pipeline_stats stats = {};
            ok = kv->compacted_prefix_select_from_live_kv(0, n_target, suffix_pos0, &stats, p0) &&
                 kv->compacted_prefix_set_execution(0, true);
        }
        std::vector<float> logits_no_reclaim, logits_reclaim, logits_oracle;
        const bool ok_nr = ok && probe(c.ctx, 0, n_prompt, logits_no_reclaim);
        if (ok_nr) {
            llama_memory_seq_rm(llama_get_memory(c.ctx), 0, n_prompt, -1);
        }
        const bool ok_rc = ok_nr && kv->compacted_prefix_reclaim_live_kv(0);
        check(ok_rc, "compaction from p0 and reclaim succeed");

        std::vector<llama_pos> expect;
        for (llama_pos p = 0; p < p0; ++p) { expect.push_back(p); }
        for (llama_pos p = suffix_pos0; p < n_prompt; ++p) { expect.push_back(p); }
        check(ok_rc && live_positions(kv, 0) == expect, "the reclaim keeps the cells below p0 and the live suffix");

        const bool ok_probe = ok_rc && probe(c.ctx, 0, n_prompt, logits_reclaim);
        const bool ok_or    = oracle(p0, logits_oracle);
        const auto d_nr = compare(logits_no_reclaim, logits_oracle);
        const auto d_rc = compare(logits_reclaim,    logits_oracle);
        check(ok_nr && ok_or && same(d_nr), "before the reclaim it matches the oracle (" + fmt(d_nr) + ")");
        check(ok_probe && ok_or && same(d_rc), "after the reclaim it matches the oracle (" + fmt(d_rc) + ")");
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Control: the same in a two-sequence context with seq 1 empty ===\n");
    {
        ctx_ptr c; c.ctx = make_ctx(2);
        auto * kv = c.ctx ? llama_kv_compact_get_cache(c.ctx->get_memory()) : nullptr;
        std::vector<float> logits;
        const bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && compact_seq0(c.ctx, kv) &&
                        kv->compacted_prefix_reclaim_live_kv(0) && probe(c.ctx, 0, n_prompt, logits);
        const auto d = compare(logits, logits_ref);
        check(ok && same(d), "matches the reference (" + fmt(d) + ")");
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Compacted prefix enabled without a reclaim ===\n");
    {
        ctx_ptr c; c.ctx = make_ctx(1);
        auto * kv = c.ctx ? llama_kv_compact_get_cache(c.ctx->get_memory()) : nullptr;
        std::vector<float> logits;
        const bool ok = kv != nullptr && decode_seq(c.ctx, text_a, 0, 0, false) && compact_seq0(c.ctx, kv) &&
                        probe(c.ctx, 0, n_prompt, logits);
        const auto d = compare(logits, logits_ref);
        check(ok && same(d), "the original prefix cells are not attended (" + fmt(d) + ")");
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Library API rejects a negative p0 ===\n");
    {
        ctx_ptr c; c.ctx = make_ctx(1);
        bool ok = c.ctx != nullptr && decode_seq(c.ctx, text_a, 0, 0, false);
        if (ok) {
            llama_compact_params cp = llama_compact_default_params();
            cp.method        = LLAMA_COMPACT_METHOD_SELECT;
            cp.target_tokens = n_target;
            cp.p0            = -1;
            ok = llama_kv_cache_compact(c.ctx, 0, cp) == -1;
        }
        check(ok, "llama_kv_cache_compact returns -1 for p0 = -1");
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Library API with reclaim = false ===\n");
    {
        ctx_ptr c; c.ctx = make_ctx(1);
        std::vector<float> logits;
        bool ok = c.ctx != nullptr && decode_seq(c.ctx, text_a, 0, 0, false);
        if (ok) {
            llama_compact_params cp = llama_compact_default_params();
            cp.method             = LLAMA_COMPACT_METHOD_SELECT;
            cp.target_tokens      = n_target;
            cp.live_suffix_tokens = n_suffix;
            cp.reclaim            = false;
            ok = llama_kv_cache_compact(c.ctx, 0, cp) == (int32_t) n_target && probe(c.ctx, 0, n_prompt, logits);
        }
        const auto d = compare(logits, logits_ref);
        check(ok && same(d), "decodes like the reclaimed reference (" + fmt(d) + ")");
    }

    // ------------------------------------------------------------------
    std::printf("\n=== Shared cache: seq 0 compacted while seq 1 holds cells ===\n");
    {
        llama_memory_t mem = llama_get_memory(ctx_shared);
        if (!decode_seq(ctx_shared, text_a, 0, 0, false) || !decode_seq(ctx_shared, text_b, 0, 1, false)) {
            return fail("failed to fill the shared cache");
        }

        std::vector<float> logits_b_before;
        if (!probe(ctx_shared, 1, n_prompt, logits_b_before)) {
            return fail("seq 1 baseline decode failed");
        }
        llama_memory_seq_rm(mem, 1, n_prompt, -1);

        if (!compact_seq0(ctx_shared, kv_shared)) {
            return fail("compaction of seq 0 failed");
        }
        const bool reclaim_ok = kv_shared->compacted_prefix_reclaim_live_kv(0);
        check(reclaim_ok, "seq 0 reclaim succeeds while seq 1 holds cells");
        if (reclaim_ok) {
            check(is_range(live_positions(kv_shared, 0), suffix_pos0, n_prompt), "seq 0 keeps exactly its live suffix");
            check(is_range(live_positions(kv_shared, 1), 0, n_prompt), "seq 1 keeps all of its cells");
            check(kv_shared->compacted_prefix_reclaim_live_kv(0), "a second reclaim is a no-op success");
        }

        std::vector<float> logits_a;
        const bool ok_a = probe(ctx_shared, 0, n_prompt, logits_a);
        const auto d_a = compare(logits_a, logits_ref);
        check(ok_a && same(d_a), "seq 0 decodes as when alone in the cache (" + fmt(d_a) + ")");

        std::vector<float> logits_b_after;
        const bool ok_b = probe(ctx_shared, 1, n_prompt, logits_b_after);
        const auto d_b = compare(logits_b_after, logits_b_before);
        check(ok_b && same(d_b), "seq 1 decodes as before seq 0 was compacted (" + fmt(d_b) + ")");

        std::vector<float> tmp;
        check(probe(ctx_shared, 0, n_prompt + 1, tmp) && probe(ctx_shared, 1, n_prompt + 1, tmp),
              "both sequences keep generating");

        // a batch with a token of each sequence (the server batches its slots): seq 0 must still
        // attend to its compacted prefix, which runs only in a ubatch of a single sequence
        const llama_pos pos_next = n_prompt + 2;
        std::vector<float> alone_a, alone_b;
        const bool ok_alone = probe(ctx_shared, 0, pos_next, alone_a) && probe(ctx_shared, 1, pos_next, alone_b);
        llama_memory_seq_rm(mem, 0, pos_next, -1);
        llama_memory_seq_rm(mem, 1, pos_next, -1);

        llama_batch batch = llama_batch_init(2, 0, 1);
        common_batch_add(batch, probe_token, pos_next, {0}, true);
        common_batch_add(batch, probe_token, pos_next, {1}, true);
        const bool ok_mixed = ok_alone && llama_decode(ctx_shared, batch) == 0;
        llama_batch_free(batch);

        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        std::vector<float> mixed_a, mixed_b;
        if (ok_mixed) {
            const float * la = llama_get_logits_ith(ctx_shared, 0);
            const float * lb = llama_get_logits_ith(ctx_shared, 1);
            mixed_a.assign(la, la + n_vocab);
            mixed_b.assign(lb, lb + n_vocab);
        }
        const auto d_ma = compare(mixed_a, alone_a);
        const auto d_mb = compare(mixed_b, alone_b);
        check(ok_mixed && same(d_ma), "in a two-sequence batch seq 0 decodes as alone (" + fmt(d_ma) + ")");
        check(ok_mixed && same(d_mb), "in a two-sequence batch seq 1 decodes as alone (" + fmt(d_mb) + ")");
    }

    std::printf("\n%s (%d failed)\n", n_failed == 0 ? "PASSED" : "FAILED", n_failed);
    return n_failed == 0 ? 0 : 1;
}
