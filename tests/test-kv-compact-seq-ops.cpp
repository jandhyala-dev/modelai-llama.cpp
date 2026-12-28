// A compacted sequence follows llama_memory_seq_* like an uncompacted one, whether or not its replaced cells were freed.
//
// `select` keeps the first tokens of the compacted range with their own K and V, so a compacted sequence attends to a set of
// tokens that a cache without compaction can hold too. Each history below runs in three contexts at once:
//   masked:    the cells that the compacted tokens replace stay in the cache
//   reclaimed: a reclaim frees them after each compaction
//   plain:     no compaction, the tokens that a compaction drops are removed instead (llama_memory_seq_rm)
// After every step the next token of each sequence must decode the same in all of them. A cache that shows a replaced cell
// again, loses compacted tokens or counts a token twice fails.
//
//   1. fixed histories: copies and removals that cut the replaced range at its edges, inside it and beside it, copies onto a
//      sequence with its own compacted tokens, shifts;
//   2. random histories of decodes, compactions, copies, removals, context shifts, saved and loaded states;
//   3. on iSWA and hybrid models, which cannot remove tokens from the middle: masked against reclaimed only.
//
// The contexts have their cells at different places, so a model is tested only if its logits do not depend on that, which a
// control without any compaction measures first (placement_noise()). Models with full-precision weights pass it, and
// quantized weights on a GPU. With quantized weights on the CPU the same tokens at other cells give other logits: for
// stories15M-q4_0 in 457 of 1500 trials, by up to 3.2e-2 of the largest logit. Such a model is refused, not compared.
//
// usage: test-kv-compact-seq-ops [-ngl N] [-s seed] [-n histories] [-c control trials] [-fa] [-d max_diff] <model>...
// max_diff is relative to the largest logit

#include "common.h"
#include "llama-cpp.h"
#include "llama.h"
#include "src/llama-context.h"
#include "src/llama-kv-cache.h"
#include "src/llama-kv-compact-pipeline.h"
#include "src/llama-kv-compact-utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using logits = std::vector<float>;

constexpr int n_seq   = 3;
constexpr int n_cells = 768;

// Different cells change the order of the sums, as they do between two contexts without a compaction. The limit is a part of
// the largest logit, which is 0.4 for a generated model and 18 for a trained one. In full precision on the CPU only the last
// bits change: up to 5e-6 of it. Flash attention (-fa) and Metal add up in half precision: up to 1.3e-3 of it for a trained
// model. A sequence that attends to a wrong token is off by 7e-3 of it or more
bool   flash    = false;
double max_diff = 0.0; // -d
double worst    = 0.0; // of the differences that passed

int n_failed = 0;
int n_checks = 0;

bool check(bool cond, const std::string & msg) {
    n_checks++;
    if (!cond) {
        n_failed++;
        std::printf("  FAIL: %s\n", msg.c_str());
    }
    return cond;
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
        res   = std::max(res, std::fabs(double(a[i]) - double(b[i])));
        scale = std::max(scale, std::fabs(double(b[i])));
    }
    return scale > 0.0 ? res/scale : INFINITY;
}

std::string fmt(double d) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1e", d);
    return buf;
}

enum kind { MASKED, RECLAIMED, PLAIN };

struct cache {
    kind              k;
    llama_context_ptr ctx;

    llama_memory_t   mem() const { return llama_get_memory(ctx.get()); }
    llama_kv_cache * kv()  const { return llama_kv_compact_get_cache(ctx->get_memory()); }
};

// the three contexts, and what the plain one needs to know about the compactions of the others
struct trio {
    std::vector<cache> caches;

    int  n_vocab = 0;
    bool unified = true;
    bool can_rm  = true; // false: a recurrent state

    // The plain cache can follow only as long as its last token is at the position of the others: a sequence that ends in a
    // replaced range goes on after that range, where the plain one has dropped the tokens.
    std::set<llama_seq_id> no_plain;

    std::string history;

    bool has_plain() const { return caches.size() > 2; }

    const cache & ref() const { return caches[RECLAIMED]; }

    llama_pos pos_max(llama_seq_id seq) const { return llama_memory_seq_pos_max(ref().mem(), seq); }
    llama_pos pos_min(llama_seq_id seq) const { return llama_memory_seq_pos_min(ref().mem(), seq); }

    void update_plain() {
        if (!has_plain()) {
            return;
        }
        for (llama_seq_id s = 0; s < n_seq; ++s) {
            const llama_pos p = llama_memory_seq_pos_max(caches[PLAIN].mem(), s);
            if (pos_max(s) < 0) {
                no_plain.erase(s);
            } else if (p != pos_max(s)) {
                no_plain.insert(s);
            }
        }
    }
};

trio make_trio(llama_model * model, bool unified, bool plain, int ngl) {
    trio t;
    t.unified = unified;
    t.can_rm  = !llama_model_is_recurrent(model) && !llama_model_is_hybrid(model);
    t.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (const kind k : { MASKED, RECLAIMED, PLAIN }) {
        if (k == PLAIN && !plain) {
            break;
        }
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = unified ? n_cells : n_cells * n_seq;
        cparams.n_batch         = 512;
        cparams.n_ubatch        = k == RECLAIMED ? 24 : 64; // fewer than compacted tokens, so that a K-shift takes them in parts
        cparams.n_seq_max       = n_seq;
        cparams.kv_unified      = unified;
        cparams.n_threads       = 2;
        cparams.n_threads_batch = 2;
        cparams.offload_kqv     = ngl > 0;
        cparams.type_k          = flash ? GGML_TYPE_F16 : GGML_TYPE_F32;
        cparams.type_v          = flash ? GGML_TYPE_F16 : GGML_TYPE_F32;
        cparams.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cache c { k, llama_context_ptr(llama_init_from_model(model, cparams)) };
        GGML_ASSERT(c.ctx != nullptr);
        t.caches.push_back(std::move(c));
    }
    return t;
}

llama_token token_at(const trio & t, llama_seq_id text, llama_pos pos) {
    return 5 + (llama_token) ((uint32_t) (pos*(7 + 2*text) + 13*text + (pos*pos) % 11) % (uint32_t) (t.n_vocab - 5));
}

logits decode(llama_context * ctx, const trio & t, llama_seq_id seq, int text, llama_pos pos0, int n_tokens) {
    common_batch batch(ctx);
    for (int i = 0; i < n_tokens; ++i) {
        batch.add(token_at(t, text, pos0 + i), pos0 + i, seq, i == n_tokens - 1);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        return {};
    }
    const float * l = llama_get_logits_ith(ctx, -1);
    return { l, l + t.n_vocab };
}

// The contexts of a history have their cells at different places by design: a masked context keeps the cells that the others
// free and use again, and compacted tokens need no cells. So the comparison is only valid for a model whose logits do not
// depend on where the cells of a sequence are. This measures it without any compaction: a sequence gets its next tokens
// behind its cells in one context, and in front of them, in cells that another sequence has left, in the other.
// Full-precision weights differ in the last bits (see max_diff). With quantized weights the CPU backend quantizes the
// activations as well, to 8 bits, and a last bit that tips one of them becomes a few percent of a logit: the logits are
// the same to the bit in most trials and far off in the others.
struct noise {
    int    n_trials = 0;
    int    n_above  = 0;   // trials above max_diff
    double largest  = 0.0;
};

noise placement_noise(llama_model * model, int ngl, int n_trials, int seed) {
    trio t = make_trio(model, true, false, ngl);
    llama_context * ctx_a = t.caches[0].ctx.get();
    llama_context * ctx_b = t.caches[1].ctx.get();

    std::mt19937 rng(seed * 7919 + 17);
    const auto rnd = [&](int lo, int hi) { return lo + (int) (rng() % (uint32_t) (hi - lo + 1)); }; // [lo, hi]

    noise res;
    for (int i = 0; i < n_trials; ++i) {
        const int text     = rnd(0, 2);
        const int n_first  = rnd(20, 120);
        const int n_next   = rnd(1, 50);
        const int n_before = rnd(1, 150);

        // a: the cells of a sequence in the order of its positions
        llama_memory_clear(llama_get_memory(ctx_a), true);
        bool ok = !decode(ctx_a, t, 0, text, 0, n_first).empty();
        const logits l_a = decode(ctx_a, t, 0, text, n_first, n_next);

        // b: its next tokens get the cells in front of it, which another sequence has left
        llama_memory_clear(llama_get_memory(ctx_b), true);
        ok = ok && !decode(ctx_b, t, 1, text + 1, 0, n_before).empty() && !decode(ctx_b, t, 0, text, 0, n_first).empty() &&
             llama_memory_seq_rm(llama_get_memory(ctx_b), 1, -1, -1);
        const double d = ok ? diff(decode(ctx_b, t, 0, text, n_first, n_next), l_a) : INFINITY;

        res.n_trials++;
        res.n_above += d > max_diff;
        res.largest  = std::max(res.largest, d);
    }
    return res;
}

// decodes n_tokens more tokens of a text to a sequence in every context and compares the logits of the last one
bool step_decode(trio & t, llama_seq_id seq, int text, int n_tokens) {
    const llama_pos pos0 = t.pos_max(seq) + 1;
    t.history += " decode(" + std::to_string(seq) + ",[" + std::to_string(pos0) + "," + std::to_string(pos0 + n_tokens) + "))";

    std::vector<logits> l;
    for (const auto & c : t.caches) {
        if (c.k == PLAIN && t.no_plain.count(seq)) {
            continue;
        }
        l.push_back(decode(c.ctx.get(), t, seq, text, pos0, n_tokens));
        if (l.back().empty()) {
            return check(false, "a decode failed (cache " + std::to_string(c.k) + "):" + t.history);
        }
    }
    const auto same = [&](kind a, kind b, const char * names) {
        const double d = diff(l[a], l[b]);
        if (d <= max_diff) {
            worst = std::max(worst, d);
        }
        return check(d <= max_diff, std::string(names) + " differ by " + fmt(d) + " after" + t.history);
    };
    bool ok = same(MASKED, RECLAIMED, "masked and reclaimed");
    if (l.size() > PLAIN) {
        ok = same(RECLAIMED, PLAIN, "reclaimed and plain") && ok;
    }
    return ok;
}

// decodes n_tokens more tokens that belong to two sequences, the first of which says what they attend to
bool step_decode_shared(trio & t, llama_seq_id first, llama_seq_id second, int text, int n_tokens) {
    const llama_pos pos0 = t.pos_max(first) + 1;
    t.history += " decode(" + std::to_string(first) + "+" + std::to_string(second) + ",[" + std::to_string(pos0) + "," + std::to_string(pos0 + n_tokens) + "))";
    if (t.pos_max(second) + 1 != pos0) {
        return check(false, "the two sequences do not end at the same position:" + t.history);
    }

    std::vector<logits> l;
    for (const auto & c : t.caches) {
        if (c.k == PLAIN && (t.no_plain.count(first) || t.no_plain.count(second))) {
            continue;
        }
        common_batch batch(c.ctx.get());
        for (int i = 0; i < n_tokens; ++i) {
            const int32_t idx = batch.add(token_at(t, text, pos0 + i), pos0 + i, first, i == n_tokens - 1);
            batch.add_seq(idx, second);
        }
        if (llama_process(c.ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return check(false, "a decode failed (cache " + std::to_string(c.k) + "):" + t.history);
        }
        const float * out = llama_get_logits_ith(c.ctx.get(), -1);
        l.emplace_back(out, out + t.n_vocab);
    }
    bool ok = true;
    for (size_t i = 1; i < l.size(); ++i) {
        const double d = diff(l[i], l[0]);
        if (d <= max_diff) {
            worst = std::max(worst, d);
        }
        ok = check(d <= max_diff, "the contexts differ by " + fmt(d) + " after" + t.history) && ok;
    }
    return ok;
}

// What the store says about a sequence has to fit its cells: a replaced position has a compacted token or none at all, and
// a cell there is one of those that the compacted tokens replace, which is hidden. Else the sequence would attend to a cell
// and to the compacted token for it, or count a position as replaced that it still has
bool check_replaced(const trio & t) {
    bool ok = true;
    for (const auto & c : t.caches) {
        if (c.k == PLAIN) {
            continue;
        }
        for (llama_seq_id s = 0; s < n_seq; ++s) {
            const auto * state = c.kv()->get_compacted_prefix()->get_seq(s);
            if (state == nullptr || !state->enabled || !state->is_execution_enabled()) {
                continue;
            }
            const std::string where = "sequence " + std::to_string(s) + " (cache " + std::to_string(c.k) + ")";

            std::vector<llama_pos> cells;
            c.kv()->compacted_prefix_seq_positions(s, 0, -1, cells);
            for (const llama_pos pos : cells) {
                if (state->replaced.has(pos) && !state->hidden.has(pos)) {
                    ok = check(false, where + " attends to a cell at the replaced position " + std::to_string(pos) + " after" + t.history);
                    break;
                }
            }
            ok = check(state->has_only(state->replaced), where + " has a compacted token at a position that is not replaced after" + t.history) && ok;
        }
    }
    return ok;
}

// The next token of every sequence, removed again. A recurrent state cannot remove it: there the probe stays, which the
// contexts have in common
bool probe_all(trio & t) {
    bool ok = check_replaced(t);
    for (llama_seq_id s = 0; s < n_seq && ok; ++s) {
        const llama_pos p_masked = llama_memory_seq_pos_max(t.caches[MASKED].mem(), s);
        ok = check(p_masked == t.pos_max(s), "masked and reclaimed end at " + std::to_string(p_masked) + " and " +
                std::to_string(t.pos_max(s)) + " after" + t.history);
        const llama_pos p = t.pos_max(s);
        if (!ok || p < 0) {
            continue;
        }
        const std::string before = t.history;
        ok = step_decode(t, s, 9, 1);
        if (!t.can_rm) {
            continue;
        }
        for (const auto & c : t.caches) {
            if (c.k != PLAIN || !t.no_plain.count(s)) {
                ok = check(llama_memory_seq_rm(c.mem(), s, p + 1, -1), "the removal of the last token failed") && ok;
            }
        }
        t.history = before;
    }
    return ok;
}

// compacts [p0, p1) of a sequence to its first n tokens
bool step_compact(trio & t, llama_seq_id seq, llama_pos p0, llama_pos p1, int n) {
    t.history += " compact(" + std::to_string(seq) + ",[" + std::to_string(p0) + "," + std::to_string(p1) + ")->" + std::to_string(n) + ")";
    for (const auto & c : t.caches) {
        auto * kv = c.kv();
        std::vector<llama_pos> pos;
        if (c.k == PLAIN) {
            if (t.no_plain.count(seq)) {
                continue;
            }
            kv->compacted_prefix_seq_positions(seq, p0, p1, pos);
            if ((int) pos.size() > n && !llama_memory_seq_rm(c.mem(), seq, pos[n], p1)) {
                return check(false, "a removal failed:" + t.history);
            }
            continue;
        }
        if (!llama_kv_compact_settle_cache(c.ctx.get(), kv) ||
            !kv->compacted_prefix_select_from_live_kv(seq, n, p1, nullptr, p0) ||
            !kv->compacted_prefix_set_execution(seq, true) ||
            (c.k == RECLAIMED && !kv->compacted_prefix_reclaim_live_kv(seq))) {
            return check(false, "a compaction failed (cache " + std::to_string(c.k) + "):" + t.history);
        }
    }
    t.update_plain();
    return true;
}

void step_rm(trio & t, llama_seq_id seq, llama_pos p0, llama_pos p1) {
    t.history += " rm(" + std::to_string(seq) + ",[" + std::to_string(p0) + "," + std::to_string(p1) + "))";
    for (const auto & c : t.caches) {
        check(llama_memory_seq_rm(c.mem(), seq, p0, p1), "a removal failed:" + t.history);
    }
    t.update_plain();
}

void step_cp(trio & t, llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) {
    t.history += " cp(" + std::to_string(src) + "->" + std::to_string(dst) + ",[" + std::to_string(p0) + "," + std::to_string(p1) + "))";
    for (const auto & c : t.caches) {
        llama_memory_seq_cp(c.mem(), src, dst, p0, p1);
    }
    if (t.no_plain.count(src)) {
        t.no_plain.insert(dst);
    }
    t.update_plain();
}

void step_add(trio & t, llama_seq_id seq, llama_pos p0, llama_pos p1, llama_pos shift) {
    t.history += " add(" + std::to_string(seq) + ",[" + std::to_string(p0) + "," + std::to_string(p1) + ")," + std::to_string(shift) + ")";
    for (const auto & c : t.caches) {
        llama_memory_seq_add(c.mem(), seq, p0, p1, shift);
    }
    t.update_plain();
}

// A copy from a sequence that has nothing in the range. The target keeps its tokens, or loses all of them where a copy
// replaces its target. The positions are checked in every context: all three can be wrong in the same way
void step_cp_nothing(trio & t, llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1, bool emptied) {
    std::vector<llama_pos> ends;
    for (const auto & c : t.caches) {
        ends.push_back(llama_memory_seq_pos_max(c.mem(), dst));
    }
    step_cp(t, src, dst, p0, p1);
    for (size_t k = 0; k < t.caches.size(); ++k) {
        const llama_pos end = llama_memory_seq_pos_max(t.caches[k].mem(), dst);
        const llama_pos exp = emptied ? -1 : ends[k];
        check(end == exp, "sequence " + std::to_string(dst) + " ends at " + std::to_string(end) + " instead of " +
                std::to_string(exp) + " (cache " + std::to_string(k) + ") after" + t.history);
    }
}

// the other sequences are gone afterwards, also those of another stream. All three contexts are checked for that: one
// without a compaction keeps the tokens of another stream just as well if seq_keep() forgets it
void step_keep(trio & t, llama_seq_id seq) {
    t.history += " keep(" + std::to_string(seq) + ")";
    for (const auto & c : t.caches) {
        llama_memory_seq_keep(c.mem(), seq);
        for (llama_seq_id s = 0; s < n_seq; ++s) {
            if (s != seq) {
                check(llama_memory_seq_pos_max(c.mem(), s) == -1 && !c.kv()->compacted_prefix_execution_enabled(s),
                      "sequence " + std::to_string(s) + " has tokens left (cache " + std::to_string(c.k) + ") after" + t.history);
            }
        }
    }
    t.update_plain();
}

// saves a sequence and loads it into the same or another one
bool step_reload(trio & t, llama_seq_id src, llama_seq_id dst) {
    t.history += " reload(" + std::to_string(src) + "->" + std::to_string(dst) + ")";
    for (const auto & c : t.caches) {
        std::vector<uint8_t> buf(llama_state_seq_get_size(c.ctx.get(), src));
        if (llama_state_seq_get_data(c.ctx.get(), buf.data(), buf.size(), src) != buf.size() ||
            llama_state_seq_set_data(c.ctx.get(), buf.data(), buf.size(), dst) != buf.size()) {
            return check(false, "a state did not load (cache " + std::to_string(c.k) + "):" + t.history);
        }
    }
    if (t.no_plain.count(src)) {
        t.no_plain.insert(dst);
    } else {
        t.no_plain.erase(dst);
    }
    t.update_plain();
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    int ngl     = 0;
    int seed    = 1;
    int n_hist  = 40;
    int n_control = 40;
    std::vector<std::string> models;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "-ngl" || arg == "-s" || arg == "-n" || arg == "-c") && i + 1 < argc) {
            (arg == "-ngl" ? ngl : arg == "-s" ? seed : arg == "-n" ? n_hist : n_control) = std::atoi(argv[++i]);
        } else if (arg == "-d" && i + 1 < argc) {
            max_diff = std::atof(argv[++i]);
        } else if (arg == "-fa") {
            flash = true;
        } else {
            models.push_back(arg);
        }
    }
    if (max_diff == 0.0) {
        max_diff = flash || ngl > 0 ? 4e-3 : 1e-4;
    }
    if (models.empty()) {
        std::fprintf(stderr, "usage: %s [-ngl N] [-s seed] [-n histories] [-c control trials] [-fa] [-d max_diff] <model>...\n", argv[0]);
        return 1;
    }

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();

    for (const auto & path : models) {
        std::printf("%s\n", path.substr(path.find_last_of('/') + 1).c_str());

        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t no_devices[] = { nullptr };
        mparams.n_gpu_layers = ngl;
        if (ngl == 0) {
            mparams.devices = no_devices;
        }
        llama_model_ptr model(llama_model_load_from_file(path.c_str(), mparams));
        if (!check(model != nullptr, "the model did not load")) {
            continue;
        }

        // a recurrent state cannot remove tokens from the middle, and sliding-window layers keep their own cells of them
        const bool plain = !llama_model_is_recurrent(model.get()) && !llama_model_is_hybrid(model.get()) && llama_model_n_swa(model.get()) == 0;

        {
            trio t = make_trio(model.get(), true, plain, ngl);
            if (!t.ref().kv() || !t.ref().kv()->supports_compaction()) {
                check(false, "the model does not support compaction");
                continue;
            }
        }

        // without this the histories would report the rounding of the model as differences between the contexts
        const noise pn = placement_noise(model.get(), ngl, n_control, seed);
        std::printf("  the same tokens at other cells, without a compaction: %d of %d trials above the limit, the largest difference is %s\n",
                pn.n_above, pn.n_trials, fmt(pn.largest).c_str());
        if (!check(pn.n_above == 0, "the logits of this model depend on where the cells of a sequence are, by more than the limit of " +
                    fmt(max_diff) + ": its contexts cannot be compared (see placement_noise())")) {
            continue;
        }

        // ------------------------------------------------------------------
        // sequence 0: 128 tokens compacted to 32, then 64 live ones
        struct fixed {
            const char * name;
            std::function<void(trio &)> run;
            bool any_model = false; // needs no removal from the middle
            bool streams   = false; // also with one stream per sequence
        };
        const std::vector<fixed> cases = {
            { "copy of everything",                                  [](trio & t) { step_cp(t, 0, 1, -1, -1); }, true },
            { "copy from inside the kept tokens",                    [](trio & t) { step_cp(t, 0, 1,  16, -1); } },
            { "copy from the end of the kept tokens",                [](trio & t) { step_cp(t, 0, 1,  32, -1); } },
            { "copy from inside the dropped tokens",                 [](trio & t) { step_cp(t, 0, 1,  64, -1); } },
            { "copy of the live tokens",                             [](trio & t) { step_cp(t, 0, 1, 128, -1); } },
            { "copy up to the last live token but one",              [](trio & t) { step_cp(t, 0, 1,   0, 191); } },
            { "removal of a part of the kept tokens",                [](trio & t) { step_rm(t, 0,   0,  16); } },
            { "removal of all kept tokens",                          [](trio & t) { step_rm(t, 0,   0,  32); } },
            { "removal of all kept tokens in two steps",             [](trio & t) { step_rm(t, 0,   0,  16); step_rm(t, 0, 16, 32); } },
            { "removal of the kept and some dropped tokens",         [](trio & t) { step_rm(t, 0,   0,  64); } },
            { "removal of the kept tokens of every sequence",        [](trio & t) { step_cp(t, 0, 1, -1, -1); step_rm(t, -1, 0, 32); } },
            { "removal of dropped tokens only",                      [](trio & t) { step_rm(t, 0,  64,  96); } },
            { "removal of the end of the range",                     [](trio & t) { step_rm(t, 0,  96, 128); } },
            // with one stream per sequence too: there a copy replaces its target, but a copy of no position is none
            { "copy of an empty range",                              [](trio & t) { step_cp_nothing(t, 1, 0,   0,   0, false); }, true, true },
            { "copy of an empty range that starts before 0",         [](trio & t) { step_cp_nothing(t, 1, 0,  -1,   0, false); }, true, true },
            { "copy of an empty range behind the kept tokens",       [](trio & t) { step_cp_nothing(t, 1, 0,  32,  32, false); }, true, true },
            { "copy of a range that ends before its start",          [](trio & t) { step_cp_nothing(t, 1, 0,  40,  32, false); }, true, true },
            { "copy from an empty sequence",                         [](trio & t) { step_cp_nothing(t, 1, 0, 150, 180, false); }, true, true },
            { "copy from behind the end of a short sequence",        [](trio & t) {
                step_decode(t, 1, 1, 12); step_cp_nothing(t, 1, 0, 64, 96, false); step_cp_nothing(t, 1, 0, 64, -1, false); }, true, true },
            { "copy from right behind the end of a short sequence",  [](trio & t) {
                step_decode(t, 1, 1, 12); step_cp_nothing(t, 1, 0, 12, -1, false); }, true, true },
            // a stream is copied as a whole, also if that is nothing. The cells of one stream stay, and so does the recurrent state next
            // to them (test-seq-cp has every kind of memory)
            { "full copy from an empty sequence",                    [](trio & t) { step_cp_nothing(t, 1, 0, -1, -1, !t.unified); }, true, true },
            { "the tail replaced by the one of another sequence",    [](trio & t) {
                step_decode(t, 1, 1, 192); step_rm(t, 0, 160, -1); step_cp(t, 1, 0, 160, 192); } },
            { "the same copy twice",                                 [](trio & t) { step_cp(t, 0, 1, -1, -1); step_cp(t, 0, 1, -1, -1); }, true },
            { "a copy that grows with its source",                   [](trio & t) {
                step_cp(t, 0, 1, -1, -1); step_decode(t, 0, 0, 20); step_cp(t, 0, 1, -1, -1); } },
            { "the uncompacted copy over its compacted original",    [](trio & t) {
                step_rm(t, 0, -1, -1); step_decode(t, 0, 0, 192); step_cp(t, 0, 1, -1, -1);
                step_compact(t, 0, 0, 128, 32); probe_all(t); step_cp(t, 1, 0, -1, -1); } },
            { "a part of the uncompacted copy over its original",    [](trio & t) {
                step_rm(t, 0, -1, -1); step_decode(t, 0, 0, 192); step_cp(t, 0, 1, -1, -1);
                step_compact(t, 0, 0, 128, 32); probe_all(t); step_cp(t, 1, 0, 24, 80); } },
            { "the compacted original over its uncompacted copy",    [](trio & t) {
                step_rm(t, 0, -1, -1); step_decode(t, 0, 0, 192); step_cp(t, 0, 1, -1, -1);
                step_compact(t, 0, 0, 128, 32); probe_all(t); step_cp(t, 0, 1, -1, -1); } },
            { "live tokens into the replaced range",                 [](trio & t) {
                step_decode(t, 1, 1, 192); step_rm(t, 0, 64, 96); step_cp(t, 1, 0, 64, 96); } },
            { "live tokens over kept ones",                          [](trio & t) {
                step_decode(t, 1, 1, 192); step_rm(t, 0, 16, 48); step_cp(t, 1, 0, 16, 48); } },
            { "one compacted range after another",                   [](trio & t) {
                step_decode(t, 1, 1, 260); step_compact(t, 1, 128, 200, 20);
                step_rm(t, 0, 128, -1); step_cp(t, 1, 0, 128, -1); } },
            { "one compacted range before another",                  [](trio & t) {
                step_decode(t, 1, 1, 260); step_compact(t, 1, 128, 200, 20);
                step_rm(t, 1, 0, 128); step_cp(t, 0, 1, 0, 128); } },
            { "two compacted ranges with live tokens in between",    [](trio & t) {
                step_decode(t, 1, 1, 260); step_compact(t, 1, 160, 200, 20);
                step_rm(t, 0, 160, -1); step_cp(t, 1, 0, 160, -1); } },
            { "two compacted ranges, then a cut in the first one",   [](trio & t) {
                step_decode(t, 1, 1, 260); step_compact(t, 1, 160, 200, 20);
                step_rm(t, 0, 160, -1); step_cp(t, 1, 0, 160, -1); step_rm(t, 0, 24, -1); } },
            { "a part of the kept tokens replaced by compacted ones", [](trio & t) {
                step_decode(t, 1, 1, 192); step_compact(t, 1, 0, 128, 32);
                step_rm(t, 0, 8, 128); step_cp(t, 1, 0, 8, 128); } },
            { "context shift inside the kept tokens",                [](trio & t) { step_rm(t, 0,  8, 24); step_add(t, 0, 24, -1, -16); } },
            { "context shift over all kept tokens",                  [](trio & t) { step_rm(t, 0,  0, 32); step_add(t, 0, 32, -1, -32); } },
            { "context shift over the end of the range",             [](trio & t) { step_rm(t, 0, 24, 140); step_add(t, 0, 140, -1, -116); } },
            { "context shift of the live tokens onto the range",     [](trio & t) { step_rm(t, 0, 96, 128); step_add(t, 0, 128, -1, -32); } },
            { "shift that opens a gap behind the range",             [](trio & t) { step_add(t, 0, 128, -1, 10); } },
            { "shift that moves some tokens below position 0",       [](trio & t) { step_add(t, 0, 0, -1, -10); } },
            { "shift that moves all kept tokens below position 0",   [](trio & t) { step_add(t, 0, 0, -1, -40); } },
            { "shift of dropped tokens out of the range",            [](trio & t) { step_add(t, 0, 40, 60, 400); step_rm(t, 0, 400, -1); } },
            { "division of the positions of the live tokens",        [](trio & t) { step_decode(t, 0, 0, 1);
                                                                                    for (const auto & c : t.caches) { llama_memory_seq_div(c.mem(), 0, 128, -1, 2); }
                                                                                    t.history += " div(0,[128,-1),2)"; t.update_plain(); } },
            { "division of the positions of all tokens",             [](trio & t) { for (const auto & c : t.caches) { llama_memory_seq_div(c.mem(), 0, 0, -1, 2); }
                                                                                    t.history += " div(0,[0,-1),2)"; t.update_plain(); } },
            // as a prompt that several sequences have in common: its tokens are decoded once
            { "tokens of the compacted sequence and its copy",       [](trio & t) {
                step_cp(t, 0, 1, -1, -1); step_decode_shared(t, 0, 1, 1, 20); } },
            { "tokens of a copy and the compacted sequence",         [](trio & t) {
                step_cp(t, 0, 1, -1, -1); step_decode_shared(t, 1, 0, 1, 20); step_decode(t, 0, 2, 5); } },
            // the sequences that are gone can be used again from position 0
            { "only one sequence kept",                              [](trio & t) {
                step_cp(t, 0, 1, -1, -1); step_decode(t, 2, 2, 30); step_keep(t, 1); step_decode(t, 0, 2, 20); step_decode(t, 2, 1, 20); }, true, true },
            { "the other sequence kept",                             [](trio & t) {
                step_decode(t, 1, 1, 50); step_keep(t, 1); step_decode(t, 0, 2, 20); }, true, true },
            { "a saved state after a partial copy",                  [](trio & t) { step_cp(t, 0, 1, 16, -1); step_reload(t, 1, 2); } },
            { "a saved state after live tokens into the range",      [](trio & t) {
                step_decode(t, 1, 1, 192); step_rm(t, 0, 64, 96); step_cp(t, 1, 0, 64, 96); step_reload(t, 0, 0); step_reload(t, 0, 2); } },
        };
        const bool can_shift = llama_memory_can_shift(make_trio(model.get(), true, false, ngl).ref().mem());

        int n_run = 0;
        for (const auto & c : cases) {
            if (!plain && !c.any_model) {
                continue;
            }
            const std::string name = c.name;
            if (!can_shift && (name.find("shift") != std::string::npos || name.find("division") != std::string::npos)) {
                continue;
            }
            for (const bool unified : { true, false }) {
                if (!unified && !c.streams) {
                    continue;
                }
                trio t = make_trio(model.get(), unified, plain, ngl);
                t.history = " [" + name + (unified ? "]" : ", one stream per sequence]");
                n_run++;
                if (step_decode(t, 0, 0, 192) && step_compact(t, 0, 0, 128, 32) && probe_all(t)) {
                    c.run(t);
                    // twice: the first decode uploads the compacted tokens, the next one reuses them
                    probe_all(t) && probe_all(t) && (t.pos_max(0) < 0 || step_decode(t, 0, 0, 3)) && probe_all(t);
                }
            }
        }
        std::printf("  %d fixed histories\n", n_run);

        // ------------------------------------------------------------------
        int n_steps = 0;
        std::map<std::string, int> n_ops;
        for (int h = 0; h < n_hist; ++h) {
            std::mt19937 rng(seed * 1000 + h);
            const auto rnd = [&](int lo, int hi) { return lo + (int) (rng() % (uint32_t) (hi - lo + 1)); }; // [lo, hi]

            const bool unified = h % 4 != 3;
            trio t = make_trio(model.get(), unified, plain, ngl);
            t.history = " [random " + std::to_string(h) + (unified ? "]" : ", one stream per sequence]");

            // sequences that share cells: a shift of one moves the cells of the other, also without a compaction
            std::set<llama_seq_id> shares;
            // where a sequence has compacted tokens already: a second compaction starts behind them
            std::map<llama_seq_id, bool> compacted;

            bool ok = step_decode(t, 0, 0, rnd(40, 120)) && step_decode(t, 1, 1, rnd(40, 120));
            for (int i = 0; i < 14 && ok; ++i, ++n_steps) {
                const llama_seq_id s = rnd(0, n_seq - 1);
                const llama_pos    n = t.pos_max(s) + 1;
                const int         op = rnd(0, 9);
                if (n < 8 || op <= 2) {
                    if (n < 300) {
                        ok = step_decode(t, s, rnd(0, 2), rnd(1, 50));
                        n_ops["decode"]++;
                    }
                } else if (op <= 4) {
                    if (!compacted[s] && n >= 16) {
                        const llama_pos p0 = rnd(0, 2) ? 0 : rnd(0, n/2);
                        const llama_pos p1 = std::max(p0 + 8, n - rnd(1, n/2));
                        std::vector<llama_pos> pos;
                        t.ref().kv()->compacted_prefix_seq_positions(s, p0, p1, pos);
                        if (p1 < n && pos.size() >= 8) {
                            ok = step_compact(t, s, p0, p1, rnd(4, (int) pos.size()));
                            compacted[s] = true;
                            n_ops["compact"]++;
                        }
                    }
                } else if (op == 5 && plain) {
                    const llama_pos a = rnd(0, n - 1);
                    const llama_pos b = rnd(0, 2) ? rnd(a, n) : -1;
                    step_rm(t, s, a, b);
                    n_ops["rm"]++;
                } else if (op <= 7) {
                    const llama_seq_id d = (s + rnd(1, n_seq - 1)) % n_seq;
                    llama_pos a = -1;
                    llama_pos b = -1;
                    if (unified && plain && rnd(0, 2)) {
                        a = rnd(0, n - 1);
                        b = rnd(0, 1) ? rnd(a + 1, n) : -1;
                        // the positions of the target must go on where the copy ends
                        step_rm(t, d, a, rnd(0, 1) ? b : -1);
                    } else {
                        step_rm(t, d, -1, -1);
                    }
                    step_cp(t, s, d, a, b);
                    if (unified) {
                        shares.insert(s);
                        shares.insert(d);
                    }
                    compacted[d] = t.ref().kv()->compacted_prefix_execution_enabled(d);
                    n_ops["cp"]++;
                } else if (op == 8 && plain && can_shift) {
                    if (!shares.count(s) && n > 16) {
                        const llama_pos a = rnd(0, n/2);
                        const llama_pos b = rnd(a + 1, n - 1);
                        step_rm (t, s, a, b);
                        step_add(t, s, b, -1, a - b);
                        n_ops["shift"]++;
                    }
                } else if (op == 9) {
                    const llama_seq_id d = rnd(0, n_seq - 1);
                    ok = step_reload(t, s, d);
                    compacted[d] = t.ref().kv()->compacted_prefix_execution_enabled(d);
                    shares.erase(d);
                    n_ops["reload"]++;
                }
                compacted[s] = t.ref().kv()->compacted_prefix_execution_enabled(s);
                ok = ok && probe_all(t);
            }
        }
        std::printf("  %d random histories with %d steps:", n_hist, n_steps);
        for (const auto & [name, n] : n_ops) {
            std::printf(" %d %s", n, name.c_str());
        }
        std::printf("\n");
    }

    llama_backend_free();

    std::printf("%d checks, %d failed, the logits differ by at most %.1e of the largest one where they passed\n", n_checks, n_failed, worst);
    return n_failed == 0 ? 0 : 1;
}
