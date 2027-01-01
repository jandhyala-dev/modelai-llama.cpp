// llama_memory_seq_cp() on every kind of memory: the target gets the tokens of the range, or it stays as it was, to the byte.
//
//   1. A range without a token of the source changes nothing: an empty one, one that begins behind the last token of the
//      source, or a part of a source that is empty. With and without a compacted prefix on the target.
//   2. A range that ends before the last token of the source cannot be copied from a recurrent state. No part of a hybrid memory
//      changes then: copied cells next to the old state, or the other way round, would be a mix of two texts.
//   3. A range that has all tokens of the source is a whole copy, however it is written.
//   4. A copy of everything from an empty source replaces the target where a copy replaces it, and changes nothing where the
//      cells are added to those of the target.
//   5. A sequence that was rolled back (its last tokens removed from a recurrent state) and not decoded since: its copy goes on
//      like the sequence itself, and the rollback does not stay behind for the next text.
//   6. llama_memory_seq_shares_cells() tells before a shift of one sequence whether it moves another one.
//
// "Nothing changes" is checked on the state of the whole context, on the positions, on the next token of both sequences against
// a context without the copy, and on a state that is saved and loaded.
//
// usage: test-seq-cp [-ngl N] <model>...

#include "common.h"
#include "llama-cpp.h"
#include "llama.h"
#include "src/llama-context.h"
#include "src/llama-kv-cache-dsv4.h"
#include "src/llama-kv-compact-utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace {

using bytes  = std::vector<uint8_t>;
using logits = std::vector<float>;

constexpr int n_ctx_seq = 512;

int n_checks = 0;
int n_failed = 0;

bool check(bool cond, const std::string & msg) {
    n_checks++;
    if (!cond) {
        n_failed++;
        std::printf("  FAIL: %s\n", msg.c_str());
    }
    return cond;
}

struct token_pos {
    llama_token               token;
    llama_pos                 pos;
    std::vector<llama_seq_id> seqs;
};

struct model_info {
    llama_model * model;
    int           n_vocab;
    bool          has_state;  // a recurrent state, alone or next to attention cells
    bool          recurrent;  // nothing but a recurrent state
};

enum compaction { NONE, MASKED, RECLAIMED };

const char * name_of(compaction c) {
    return c == NONE ? "" : c == MASKED ? ", target compacted" : ", target compacted and reclaimed";
}

llama_context_ptr make_ctx(const model_info & m, bool unified, uint32_t n_seq = 2, uint32_t n_rs_seq = 0, uint32_t n_ubatch = 256) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = unified ? n_ctx_seq : n_ctx_seq*n_seq;
    cparams.n_batch         = 256;
    cparams.n_ubatch        = n_ubatch;
    cparams.n_seq_max       = n_seq;
    cparams.n_rs_seq        = n_rs_seq;
    cparams.kv_unified      = unified;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context_ptr ctx(llama_init_from_model(m.model, cparams));
    GGML_ASSERT(ctx != nullptr);
    return ctx;
}

std::vector<token_pos> text(const model_info & m, int from, int n, llama_pos pos0, const std::vector<llama_seq_id> & seqs) {
    std::vector<token_pos> res;
    for (int i = 0; i < n; ++i) {
        const int k = from + i;
        res.push_back({ 5 + (k*7 + (k*k) % 11) % (m.n_vocab - 5), pos0 + i, seqs });
    }
    return res;
}

// the logits of the last token, empty if the decode fails
logits decode(const model_info & m, llama_context * ctx, const std::vector<token_pos> & tokens) {
    common_batch batch(ctx);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.add(tokens[i].token, tokens[i].pos, tokens[i].seqs, i + 1 == tokens.size());
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        return {};
    }
    const float * l = llama_get_logits_ith(ctx, -1);
    return { l, l + m.n_vocab };
}

// the largest difference, as a part of the largest logit of b
double diff(const logits & a, const logits & b) {
    if (a.empty() || a.size() != b.size()) {
        return INFINITY;
    }
    double res   = 0.0;
    double scale = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return INFINITY;
        }
        res   = std::max(res, std::fabs((double) a[i] - (double) b[i]));
        scale = std::max(scale, std::fabs((double) b[i]));
    }
    return scale > 0.0 ? res/scale : INFINITY;
}

bytes state_of(llama_context * ctx, llama_seq_id seq = -1) {
    bytes res(seq < 0 ? llama_state_get_size(ctx) : llama_state_seq_get_size(ctx, seq));
    const size_t n = seq < 0 ? llama_state_get_data(ctx, res.data(), res.size()) : llama_state_seq_get_data(ctx, res.data(), res.size(), seq);
    GGML_ASSERT(n == res.size() && n > 0);
    return res;
}

llama_pos end_of(llama_context * ctx, llama_seq_id seq) {
    return llama_memory_seq_pos_max(llama_get_memory(ctx), seq);
}

std::string range_str(llama_pos p0, llama_pos p1) {
    return "[" + std::to_string(p0) + ", " + std::to_string(p1) + ")";
}

// a range that must not change anything, and why
struct range {
    llama_pos    p0;
    llama_pos    p1;
    const char * why;
};

// sequence 0: 192 tokens, the target. sequence 1: another text, the source
constexpr int n_target = 192;

bool make_history(const model_info & m, llama_context * ctx, int n_source, compaction comp) {
    if (decode(m, ctx, text(m, 0, n_target, 0, { 0 })).empty()) {
        return false;
    }
    if (n_source > 0 && decode(m, ctx, text(m, 1000, n_source, 0, { 1 })).empty()) {
        return false;
    }
    if (comp != NONE) {
        llama_compact_params params = llama_compact_default_params();
        params.method             = LLAMA_COMPACT_METHOD_SELECT;
        params.p0                 = 0;
        params.target_tokens      = 32;
        params.live_suffix_tokens = 64;
        params.reclaim            = comp == RECLAIMED;
        return llama_kv_cache_compact(ctx, 0, params) == 32;
    }
    return true;
}

// the copies change nothing, one after the other, and the sequences go on as in a context without them
void check_no_change(const model_info & m, bool unified, compaction comp, int n_source, const std::vector<range> & ranges) {
    const std::string where = std::string(unified ? "one stream" : "a stream per sequence") + ", a source of " +
                              std::to_string(n_source) + " tokens" + name_of(comp);

    llama_context_ptr ctx = make_ctx(m, unified);
    llama_context_ptr ref = make_ctx(m, unified);
    if (!check(make_history(m, ctx.get(), n_source, comp) && make_history(m, ref.get(), n_source, comp), "the history: " + where)) {
        return;
    }

    const bytes before = state_of(ctx.get());
    for (const auto & r : ranges) {
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 1, 0, r.p0, r.p1);

        const llama_pos end_0 = end_of(ctx.get(), 0);
        const llama_pos end_1 = end_of(ctx.get(), 1);
        const bool same = state_of(ctx.get()) == before;
        if (!check(same && end_0 == n_target - 1 && end_1 == n_source - 1, "a copy of " + range_str(r.p0, r.p1) + ", " + r.why +
                    ", changed the memory (" + where + "): the target ends at " + std::to_string(end_0) + ", the source at " + std::to_string(end_1))) {
            return; // what follows would only show the same change
        }
    }

    // a state of the target, loaded into another context
    {
        const bytes state = state_of(ctx.get(), 0);
        check(state == state_of(ref.get(), 0), "the saved target differs from the one without the copies (" + where + ")");

        llama_context_ptr dst = make_ctx(m, unified);
        check(llama_state_seq_set_data(dst.get(), state.data(), state.size(), 0) == state.size() && end_of(dst.get(), 0) == n_target - 1,
                "the saved target ends at " + std::to_string(end_of(dst.get(), 0)) + " after it was loaded (" + where + ")");
    }

    // the same cells in both contexts: the next tokens are the same to the bit
    check(diff(decode(m, ctx.get(), text(m, 300, 3, n_target, { 0 })), decode(m, ref.get(), text(m, 300, 3, n_target, { 0 }))) == 0.0,
            "the target goes on in another way than without the copies (" + where + ")");
    check(diff(decode(m, ctx.get(), text(m, 400, 3, n_source, { 1 })), decode(m, ref.get(), text(m, 400, 3, n_source, { 1 }))) == 0.0,
            "the source goes on in another way than without the copies (" + where + ")");
}

void test_no_change(const model_info & m) {
    // which of the compacted targets this model has
    std::vector<compaction> comps = { NONE };
    {
        llama_context_ptr ctx = make_ctx(m, true);
        if (make_history(m, ctx.get(), 0, MASKED)) {
            comps.push_back(MASKED);
            comps.push_back(RECLAIMED);
        }
    }

    const std::vector<range> no_token = {
        {  0,  0, "an empty range" },
        { -1,  0, "an empty range" },
        { 64, 64, "an empty range" },
        { 40, 32, "a range that ends before its start" },
    };
    std::vector<range> behind = no_token;
    behind.push_back({ 12,            13,            "behind the last token of the source" });
    behind.push_back({ 12,            -1,            "behind the last token of the source" });
    behind.push_back({ 64,            96,            "behind the last token of the source" });
    behind.push_back({ 64,            -1,            "behind the last token of the source" });
    behind.push_back({ n_target - 1,  -1,            "behind the last token of the source" });
    behind.push_back({ n_ctx_seq - 1, n_ctx_seq,     "behind the last token of the source" });
    behind.push_back({ n_ctx_seq - 1, -1,            "behind the last token of the source" });
    behind.push_back({ 1 << 30,       -1,            "behind the last token of the source" });

    std::vector<range> of_empty = no_token;
    of_empty.push_back({  0, 96, "a part of an empty source" });
    of_empty.push_back({ -1, 96, "a part of an empty source" });
    of_empty.push_back({  0, n_ctx_seq, "a part of an empty source" });
    of_empty.push_back({  1, -1, "a part of an empty source" });
    of_empty.push_back({ 64, 96, "a part of an empty source" });
    of_empty.push_back({ 64, -1, "a part of an empty source" });

    // the state of a recurrent model is the one after the last token, 99 here
    const std::vector<range> before_end = {
        {  0,  1, "it ends before the last token" },
        {  0, 50, "it ends before the last token" },
        { -1, 99, "it ends before the last token" },
        { 10, 50, "it ends before the last token" },
        { 98, 99, "it ends before the last token" },
    };

    for (const bool unified : { true, false }) {
        for (const compaction comp : comps) {
            check_no_change(m, unified, comp, 12, behind);
            check_no_change(m, unified, comp,  0, of_empty);
            if (m.has_state) {
                check_no_change(m, unified, comp, 100, before_end);
            }
        }
    }
}

// a range with all tokens of the source, into an empty target
void test_whole(const model_info & m) {
    constexpr int n = 100;

    for (const bool unified : { true, false }) {
        const std::string where = unified ? " (one stream)" : " (a stream per sequence)";

        logits want;
        {
            llama_context_ptr ref = make_ctx(m, unified);
            decode(m, ref.get(), text(m, 0, n, 0, { 0 }));
            want = decode(m, ref.get(), text(m, 300, 3, n, { 0 }));
        }

        for (const auto & [p0, p1] : std::vector<std::pair<llama_pos, llama_pos>> {
                { -1, -1 }, { 0, -1 }, { 0, n }, { -1, n }, { 0, n + 1 }, { 0, n_ctx_seq - 1 }, { 0, n_ctx_seq }, { 0, 1 << 30 } }) {
            llama_context_ptr ctx = make_ctx(m, unified);
            auto * mem = llama_get_memory(ctx.get());

            decode(m, ctx.get(), text(m, 0, n, 0, { 0 }));
            llama_memory_seq_cp(mem, 0, 1, p0, p1);
            check(end_of(ctx.get(), 1) == n - 1, "a copy of " + range_str(p0, p1) + ", all tokens, ends at " + std::to_string(end_of(ctx.get(), 1)) + where);

            const double d = diff(decode(m, ctx.get(), text(m, 300, 3, n, { 1 })), want);
            check(d <= 1e-5, "a copy of " + range_str(p0, p1) + ", all tokens, goes on in another way than its source, by " + std::to_string(d) + where);
        }
    }
}

// a shift of one sequence moves the other one if they share the cells, and only then
void test_shared_cells(const model_info & m) {
    constexpr int n = 100;

    for (const bool unified : { true, false }) {
        const std::string where = unified ? " (one stream)" : " (a stream per sequence)";

        llama_context_ptr ctx = make_ctx(m, unified, 3);
        auto * mem = llama_get_memory(ctx.get());
        const auto shared = [&](llama_seq_id seq, llama_pos p0) { return llama_memory_seq_shares_cells(mem, seq, 1 - seq, p0); };

        decode(m, ctx.get(), text(m, 0, n, 0, { 0 }));
        check(!shared(0, 0) && !shared(1, 0), "cells are shared before the copy" + where);

        // each of them goes on with a text of its own
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
        decode(m, ctx.get(), text(m, 300, 3, n, { 0 }));
        decode(m, ctx.get(), text(m, 400, 3, n, { 1 }));
        check(shared(0, 0) == shared(1, 0) && shared(0, n - 1) == shared(0, 0), "the copy shares only a part of its cells" + where);
        check(!shared(0, n) && !shared(1, n), "the cells behind the copy are shared" + where);
        check(!llama_memory_seq_shares_cells(mem, 0, 0, 0) && !llama_memory_seq_shares_cells(mem, 0, 2, 0), "a sequence shares cells with itself or with an empty one" + where);

        if (llama_memory_can_shift(mem)) {
            const bool  expected = shared(0, 50);
            const bytes before   = state_of(ctx.get(), 1);
            llama_memory_seq_rm (mem, 0, 40, 50);
            llama_memory_seq_add(mem, 0, 50, -1, -10);
            const bytes after = state_of(ctx.get(), 1);

            // a move changes at least the position of each of the 50 cells. A few bytes can change without one: the K of an
            // indexer (DeepSeek V3.2) goes through a matrix and back in every row, and that can flip the last bit of a value
            int n_diff = 0;
            for (size_t i = 0; i < std::min(before.size(), after.size()); ++i) {
                n_diff += before[i] != after[i];
            }
            const bool moved = before.size() != after.size() || n_diff >= 50;
            check(moved == expected, std::string("a shift ") + (moved ? "moved" : "did not move") + " the other sequence, which " +
                                     (expected ? "shares" : "does not share") + " the cells" + where);
            check(moved == (ctx->get_cparams().kv_unified && !m.recurrent), "the cells of a copy are " + std::string(moved ? "" : "not ") + "shared" + where);
        }

        llama_memory_seq_rm(mem, 1, -1, -1);
        check(!shared(0, 0), "the cells are still shared after the copy is gone" + where);
    }
}

// a copy of everything from an empty sequence
void test_empty_source(const model_info & m) {
    for (const bool unified : { true, false }) {
        llama_context_ptr ctx = make_ctx(m, unified);

        // the cells of one stream are added to the target. A stream and a recurrent state replace it. Some models have only one
        // of both: Hy V4 Flash always has one stream, DeepSeek V4 one for each sequence
        const bool replaces = !ctx->get_cparams().kv_unified || m.recurrent || dynamic_cast<llama_kv_cache_dsv4 *>(ctx->get_memory()) != nullptr;

        if (!check(make_history(m, ctx.get(), 0, NONE), "the history")) {
            return;
        }
        const bytes before = state_of(ctx.get());

        llama_memory_seq_cp(llama_get_memory(ctx.get()), 1, 0, -1, -1);

        const std::string what = std::string("a copy of an empty sequence (") + (unified ? "one stream" : "a stream per sequence") + "): the target ends at " +
                                 std::to_string(end_of(ctx.get(), 0));
        if (replaces) {
            check(end_of(ctx.get(), 0) == -1, what + " and not at -1");
        } else {
            check(end_of(ctx.get(), 0) == n_target - 1 && state_of(ctx.get()) == before, what + ", and its state should not have changed");
        }

        // it can be used again either way
        const llama_pos pos0 = end_of(ctx.get(), 0) + 1;
        llama_context_ptr ref = make_ctx(m, unified);
        if (pos0 > 0) {
            make_history(m, ref.get(), 0, NONE);
        }
        check(diff(decode(m, ctx.get(), text(m, 300, 3, pos0, { 0 })), decode(m, ref.get(), text(m, 300, 3, pos0, { 0 }))) <= 1e-5,
                what + ", and it does not go on as it should");
    }
}

// The tokens of a rollback have to be in one ubatch, so a small ubatch leaves room for fewer of them, or for none
void test_rollback_small_ubatch(const model_info & m) {
    constexpr int n_rs_seq = 4;
    constexpr int n_first  = 11;
    for (const int n_ubatch : { 1, 2, 3, 4, 5, 6, 7 }) {
        const std::string where = " (ubatches of " + std::to_string(n_ubatch) + ")";

        llama_context_ptr ctx = make_ctx(m, true, 2, n_rs_seq, n_ubatch);
        llama_context_ptr ref = make_ctx(m, true, 2, n_rs_seq);

        const int n_back = llama_n_rs_seq(ctx.get());
        check(n_back == std::min(n_rs_seq, std::max(0, n_ubatch - 2)), "room for a rollback of " + std::to_string(n_back) + " tokens" + where);

        for (llama_context * c : { ctx.get(), ref.get() }) {
            decode(m, c, text(m, 0, n_first, 0, { 0 }));
        }
        if (n_back > 0) {
            decode(m, ctx.get(), text(m, n_first, 1 + n_back, n_first, { 0 }));
            decode(m, ref.get(), text(m, n_first, 1,          n_first, { 0 }));
            check(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, n_first + 1, -1), "the rollback was refused" + where);
        }
        const llama_pos pos0 = end_of(ref.get(), 0) + 1;
        const double d = diff(decode(m, ctx.get(), text(m, 300, 3, pos0, { 0 })), decode(m, ref.get(), text(m, 300, 3, pos0, { 0 })));
        check(d <= 1e-4, "after a rollback of " + std::to_string(n_back) + " tokens: off by " + std::to_string(d) + where);
    }
}

// The last n_back tokens of a sequence are removed. A recurrent state does this with a snapshot that the next decode takes, or
// with tokens that the next decode replays, so until then the rollback is a part of the state
void test_rollback(const model_info & m, int n_first, int n_back) {
    constexpr int n_batch = 4;  // tokens of the last batch, at most n_rs_seq + 1
    constexpr int n_after = 12; // some states are used only at the end of a group of tokens

    const llama_pos pos = n_first + n_batch - n_back; // the first position after the rollback
    const std::string where = " (" + std::to_string(n_first) + " tokens, then " + std::to_string(n_batch) + ", " + std::to_string(n_back) + " taken back)";

    const auto make = [&]() { return make_ctx(m, true, 4, 4); };

    const auto go_on = [&](llama_context * ctx, llama_seq_id seq) {
        logits l;
        for (int i = 0; i < n_after; ++i) {
            l = decode(m, ctx, text(m, 300 + i, 1, pos + i, { seq }));
        }
        return l;
    };

    // the same text without the tokens that are taken back
    logits want;
    {
        llama_context_ptr ref = make();
        decode(m, ref.get(), text(m, 0, n_first, 0, { 0 }));
        if (n_batch > n_back) {
            decode(m, ref.get(), text(m, n_first, n_batch - n_back, n_first, { 0 }));
        }
        want = go_on(ref.get(), 0);
    }
    // another text
    logits want_new;
    {
        llama_context_ptr ref = make();
        want_new = decode(m, ref.get(), text(m, 700, 30, 0, { 0 }));
    }

    const auto rolled_back = [&](llama_context * ctx, llama_seq_id seq) {
        decode(m, ctx, text(m, 0,       n_first, 0,       { seq }));
        decode(m, ctx, text(m, n_first, n_batch, n_first, { seq }));
        return check(llama_memory_seq_rm(llama_get_memory(ctx), seq, pos, -1), "the rollback was refused" + where);
    };
    const auto same = [&](const logits & l, const logits & l_want, const std::string & what) {
        const double d = diff(l, l_want);
        check(d <= 1e-4, what + ": off by " + std::to_string(d) + where);
    };

    {
        llama_context_ptr ctx = make();
        if (!rolled_back(ctx.get(), 0)) {
            return;
        }
        same(go_on(ctx.get(), 0), want, "a sequence after a rollback");
    }
    for (const bool copy_first : { true, false }) {
        llama_context_ptr ctx = make();
        rolled_back(ctx.get(), 0);
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);
        for (const llama_seq_id seq : { copy_first ? 1 : 0, copy_first ? 0 : 1 }) {
            same(go_on(ctx.get(), seq), want, std::string(seq == 1 ? "the copy" : "the source") + (copy_first ? ", the copy first" : ", the source first"));
        }
    }
    {
        // the cell of both lies between those of two others, and moves when they are decoded together
        llama_context_ptr ctx = make();
        decode(m, ctx.get(), text(m, 500, 9, 0, { 2 }));
        rolled_back(ctx.get(), 0);
        decode(m, ctx.get(), text(m, 600, 5, 0, { 3 }));
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);

        auto both = text(m, 509, 1, 9, { 2 });
        both.push_back(text(m, 605, 1, 5, { 3 })[0]);
        decode(m, ctx.get(), both);

        same(go_on(ctx.get(), 1), want, "the copy, after two other sequences");
        same(go_on(ctx.get(), 0), want, "the source, after two other sequences");
    }
    {
        // a state with a cell of two sequences that do not agree on the rollback stops the process
        llama_context_ptr ctx = make();
        rolled_back(ctx.get(), 0);
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);

        const bytes one = state_of(ctx.get(), 1);
        const bytes all = state_of(ctx.get());

        llama_context_ptr dst_one = make();
        check(llama_state_seq_set_data(dst_one.get(), one.data(), one.size(), 2) == one.size(), "the saved copy does not load" + where);
        same(go_on(dst_one.get(), 2), want, "the copy, saved and loaded");

        llama_context_ptr dst_all = make();
        check(llama_state_set_data(dst_all.get(), all.data(), all.size()) == all.size(), "the saved context does not load" + where);
        same(go_on(dst_all.get(), 1), want, "the copy, saved with the whole context");
        same(go_on(dst_all.get(), 0), want, "the source, saved with the whole context");
    }

    // a sequence that loses its state loses the rollback too
    {
        llama_context_ptr ctx = make();
        rolled_back(ctx.get(), 1);
        decode(m, ctx.get(), text(m, 500, 9, 0, { 0 }));
        llama_memory_seq_keep(llama_get_memory(ctx.get()), 0);
        same(decode(m, ctx.get(), text(m, 700, 30, 0, { 1 })), want_new, "a new text after llama_memory_seq_keep()");
    }
    {
        llama_context_ptr ctx = make();
        rolled_back(ctx.get(), 1);
        if (llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, 0, 1000)) { // DeepSeek V4 takes a range only if it goes through the end
            same(decode(m, ctx.get(), text(m, 700, 30, 0, { 1 })), want_new, "a new text after a removal of all positions");
        }
    }
    {
        // the target of a copy had one of its own
        llama_context_ptr ctx = make();
        rolled_back(ctx.get(), 1);
        decode(m, ctx.get(), text(m, 700, 30, 0, { 0 }));
        llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, -1, -1);
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);
        const logits l_copy = decode(m, ctx.get(), text(m, 730, 2, 30, { 1 }));
        const logits l_src  = decode(m, ctx.get(), text(m, 730, 2, 30, { 0 }));
        same(l_copy, l_src, "a copy over a sequence that was rolled back");
    }
    {
        // a token of two sequences goes on from one state. The other sequence gets it, without the rollback of its old one
        const auto run = [&](bool roll) {
            llama_context_ptr ctx = make();
            decode(m, ctx.get(), text(m, 0, n_first, 0, { 0 }));
            decode(m, ctx.get(), text(m, n_first, n_batch - n_back, n_first, { 0 }));
            if (roll) {
                rolled_back(ctx.get(), 1);
            } else {
                decode(m, ctx.get(), text(m, 0, n_first, 0, { 1 }));
                decode(m, ctx.get(), text(m, n_first, n_batch - n_back, n_first, { 1 }));
            }
            const bool ok = !decode(m, ctx.get(), text(m, 300, 1, pos, { 0, 1 })).empty();
            return ok ? decode(m, ctx.get(), text(m, 301, 3, pos + 1, { 1 })) : logits();
        };
        const logits l_ref = n_batch > n_back ? run(false) : logits();
        if (!l_ref.empty()) { // not every memory takes such tokens
            same(run(true), l_ref, "a sequence after a token that it shares with another");
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    int ngl = 0;
    std::vector<std::string> models;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-ngl" && i + 1 < argc) {
            ngl = std::atoi(argv[++i]);
        } else {
            models.push_back(arg);
        }
    }
    if (models.empty()) {
        std::fprintf(stderr, "usage: %s [-ngl N] <model>...\n", argv[0]);
        return 1;
    }

    // the copies that a recurrent state cannot do are logged as errors, they are expected here
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR && std::string(text).find("are not copied") == std::string::npos) {
            std::fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();

    for (const auto & path : models) {
        const std::string name = path.substr(path.find_last_of('/') + 1);

        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t no_devices[] = { nullptr };
        mparams.n_gpu_layers = ngl;
        if (ngl == 0) {
            mparams.devices = no_devices;
        }
        llama_model_ptr model(llama_model_load_from_file(path.c_str(), mparams));
        if (!check(model != nullptr, name + " did not load")) {
            continue;
        }

        model_info m;
        m.model     = model.get();
        m.n_vocab   = llama_vocab_n_tokens(llama_model_get_vocab(m.model));
        m.recurrent = llama_model_is_recurrent(m.model);
        m.has_state = m.recurrent || llama_model_is_hybrid(m.model);

        const int n_checks_0 = n_checks;
        const int n_failed_0 = n_failed;

        test_no_change   (m);
        test_whole       (m);
        test_empty_source(m);
        test_shared_cells(m);

        const bool rolls_back = llama_n_rs_seq(make_ctx(m, true, 4, 4).get()) > 0;
        if (rolls_back) {
            for (const auto & [n_first, n_back] : std::vector<std::pair<int, int>> { { 40, 1 }, { 41, 2 }, { 46, 3 } }) {
                test_rollback(m, n_first, n_back);
            }
            test_rollback_small_ubatch(m);
        }

        std::printf("%-32s %4d checks, %d failed%s\n", name.c_str(), n_checks - n_checks_0, n_failed - n_failed_0, rolls_back ? ", with rollbacks" : "");
        std::fflush(stdout);
    }

    llama_backend_free();

    std::printf("%s (%d checks, %d failed)\n", n_failed == 0 ? "PASSED" : "FAILED", n_checks, n_failed);
    return n_failed == 0 ? 0 : 1;
}
