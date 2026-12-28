// A state load replaces the whole sequence: its live cells together with its compacted tokens.
//
// The compacted tokens stand for cells that a reclaim has freed, and after a compaction without a live suffix, which is the
// default, a sequence has no live cell at all. A load that replaces only one of the two leaves a sequence with a hole in it,
// or with tokens of two texts. This test checks for each kind of memory that
//   1. a loaded sequence is the one that was saved, whatever the destination held before, and decodes like it;
//   2. the other sequences stay as they are, also one that shares its cells with the destination;
//   3. the same holds for a whole context, which replaces all sequences;
//   4. a load that fails leaves the sequence as it was, or empty: in all parts of an iSWA or a hybrid memory, which load one
//      after the other. The same holds for a file that is cut off;
//   5. a checkpoint, which has only the sliding window or the recurrent state of a sequence, leaves the other parts alone when it
//      fails, so that an older checkpoint still fits them;
//   6. a K-shift or a copy to another stream that waits for the next decode runs before a state is saved or loaded.
//
// usage: test-kv-compact-state-load <model>...

#include "common.h"
#include "ggml-backend.h"
#include "llama-cpp.h"
#include "llama.h"
#include "src/llama-context.h"
#include "src/llama-kv-cache.h"
#include "src/llama-kv-compact-utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using bytes  = std::vector<uint8_t>;
using logits = std::vector<float>;

constexpr int n_target = 24; // a compaction keeps this many tokens

int n_failed = 0;
int n_checks = 0;

void check(bool cond, const std::string & msg) {
    n_checks++;
    if (!cond) {
        n_failed++;
        std::printf("  FAIL: %s\n", msg.c_str());
    }
}

struct content {
    const char * name;
    int          n_tokens;
    int          n_live;   // size of the live suffix, -1: not compacted
    bool         reclaim;
    bool         copy;     // a copy of sequence 0
};

bool can_compact = false; // the models that cannot be compacted run the other cases

const content contents[] = {
    { "nothing",                        0, -1, false, false },
    { "a text",                        56, -1, false, false },
    { "a compacted text",              56,  0, true,  false }, // without a live cell
    { "a compacted text, 8 live",      56,  8, true,  false },
    { "a compacted text, no reclaim",  56,  8, false, false },
    { "a longer text",                100, -1, false, false },
    { "a longer compacted text",      100,  0, true,  false },
    { "a copy of sequence 0",          40, -1, false, true  },
};

bool skip(const content & c) {
    return c.n_live >= 0 && !can_compact;
}

llama_context_ptr make_ctx(llama_model * model, bool unified) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx      = unified ? 256 : 512;
    cparams.n_batch    = 128;
    cparams.n_ubatch   = 32;
    cparams.n_seq_max  = 2;
    cparams.kv_unified = unified;
    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    GGML_ASSERT(ctx != nullptr);
    return ctx;
}

// tokens [pos0, pos0 + n_tokens) of a text, returns the logits of the last one
logits decode(llama_context * ctx, llama_seq_id seq, int text, llama_pos pos0, int n_tokens) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    common_batch batch(ctx);
    for (int i = 0; i < n_tokens; ++i) {
        const llama_pos pos = pos0 + i;
        batch.add(5 + (pos*(7 + 2*text) + 3*text) % (n_vocab - 5), pos, seq, i == n_tokens - 1);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        return {};
    }
    const float * l = llama_get_logits_ith(ctx, -1);
    return { l, l + n_vocab };
}

void fill(llama_context * ctx, llama_seq_id seq, int text, const content & c) {
    if (c.copy) {
        llama_memory_seq_cp(llama_get_memory(ctx), 0, seq, -1, -1);
        return;
    }
    if (c.n_tokens > 0) {
        GGML_ASSERT(!decode(ctx, seq, text, 0, c.n_tokens).empty());
    }
    if (c.n_live >= 0) {
        llama_compact_params params = llama_compact_default_params();
        params.target_tokens      = n_target; // the default ratio compacts nothing on the hybrid models
        params.live_suffix_tokens = c.n_live;
        params.reclaim            = c.reclaim;
        GGML_ASSERT(llama_kv_cache_compact(ctx, seq, params) == n_target);
        GGML_ASSERT(llama_kv_compact_get_cache(ctx->get_memory())->compacted_prefix_execution_enabled(seq));
    }
}

bytes save(llama_context * ctx, llama_seq_id seq, llama_state_seq_flags flags = 0) {
    bytes res(llama_state_seq_get_size_ext(ctx, seq, flags));
    GGML_ASSERT(llama_state_seq_get_data_ext(ctx, res.data(), res.size(), seq, flags) == res.size());
    return res;
}

bytes save_all(llama_context * ctx) {
    bytes res(llama_state_get_size(ctx));
    GGML_ASSERT(llama_state_get_data(ctx, res.data(), res.size()) == res.size());
    return res;
}

bool load(llama_context * ctx, llama_seq_id seq, const bytes & state, llama_state_seq_flags flags = 0) {
    return llama_state_seq_set_data_ext(ctx, state.data(), state.size(), seq, flags) == state.size();
}

// Two loads of a state put the tokens that follow into the same order, a load and its source do not always: after the load of a
// whole context a cache with a sliding window uses the cells before the window first. A sum in another order is rounded in
// another way, and the table of half-precision values in which the CPU looks up GELU can turn that into 4e-4 of the largest logit
struct tolerance {
    const float limit;
    float       largest; // difference so far
};

tolerance to_load   = { 1e-4f, 0.0f };
tolerance to_source = { 3e-3f, 0.0f };

bool same(const logits & a, const logits & b, tolerance & tol) {
    if (a.empty() || a.size() != b.size()) {
        return false;
    }
    float diff = 0.0f, scale = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return false;
        }
        diff  = std::max(diff, std::fabs(a[i] - b[i]));
        scale = std::max(scale, std::fabs(b[i]));
    }
    if (scale == 0.0f) {
        return false;
    }
    tol.largest = std::max(tol.largest, diff/scale);
    return diff <= tol.limit*scale;
}

// where to cut off a state: at the header and the first cells, at the end (the compacted tokens, or the last part of the
// memory), and anywhere
std::set<size_t> cuts_of(size_t size, size_t n) {
    std::set<size_t> cuts;
    for (size_t i = 0; i < n; ++i) {
        cuts.insert(std::min(i, size - 1));
        cuts.insert(size - 1 - std::min(i, size - 1));
        cuts.insert((size - 1)*i/n);
    }
    return cuts;
}

void check_load(llama_model * model, bool unified) {
    for (const llama_state_seq_flags flags : { LLAMA_STATE_SEQ_FLAGS_NONE, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE }) {
        for (const content & src : contents) {
            // a state on the device stays in its context, so the source is sequence 0 of the context that loads it
            auto source = [&](llama_context * ctx, bytes & state) {
                fill(ctx, 0, 0, src);
                state = save(ctx, 0, flags);
            };
            if (src.copy || skip(src)) {
                continue;
            }

            // the reference: the same state in an empty sequence
            bytes  state, ref_state;
            logits ref_logits;
            {
                llama_context_ptr ctx = make_ctx(model, unified);
                source(ctx.get(), state);
                check(load(ctx.get(), 1, state, flags), std::string(src.name) + ", loaded into an empty sequence");
                ref_state  = save(ctx.get(), 1);
                ref_logits = decode(ctx.get(), 1, 0, src.n_tokens, 3);
                check(same(ref_logits, decode(ctx.get(), 0, 0, src.n_tokens, 3), to_source), std::string(src.name) + ", loaded into an empty sequence, decodes like its source");
            }

            llama_context_ptr ctx = make_ctx(model, unified);
            for (const content & dst : contents) {
                if ((dst.copy && !unified) || skip(dst)) {
                    continue; // check_pending() has the copies to another stream
                }
                const std::string what = std::string(src.name) + (flags != 0 ? " (on the device)" : "") + ", loaded over " + dst.name;

                llama_memory_clear(llama_get_memory(ctx.get()), true);
                source(ctx.get(), state);
                fill(ctx.get(), 1, 1, dst);

                const bytes other = save(ctx.get(), 0);
                check(load(ctx.get(), 1, state, flags), what + ": the load succeeds");
                check(save(ctx.get(), 1) == ref_state,  what + ": the sequence is the one that was saved");
                check(save(ctx.get(), 0) == other,      what + ": the other sequence stays as it was");
                check(same(decode(ctx.get(), 1, 0, src.n_tokens, 3), ref_logits, to_load), what + ": it decodes like the reference");
            }
        }
    }
}

void check_load_all(llama_model * model, bool unified) {
    const content & text = contents[1];

    for (const content & src : contents) {
        if (src.copy || skip(src)) {
            continue;
        }
        auto load_all = [](llama_context * ctx, const bytes & state) {
            return llama_state_set_data(ctx, state.data(), state.size()) == state.size();
        };
        auto same_all = [&](llama_context * ctx, const logits & ref_0, const logits & ref_1, tolerance & tol) {
            return same(decode(ctx, 0, 0, src.n_tokens,  3), ref_0, tol) &&
                   same(decode(ctx, 1, 2, text.n_tokens, 3), ref_1, tol);
        };

        llama_context_ptr ctx_src = make_ctx(model, unified);
        fill(ctx_src.get(), 0, 0, src);
        fill(ctx_src.get(), 1, 2, text);
        const bytes state = save_all(ctx_src.get());

        // the reference: the same state in an empty context
        llama_context_ptr ctx_ref = make_ctx(model, unified);
        check(load_all(ctx_ref.get(), state), std::string("a whole context with ") + src.name + ", loaded into an empty one");
        const logits ref_0 = decode(ctx_ref.get(), 0, 0, src.n_tokens,  3);
        const logits ref_1 = decode(ctx_ref.get(), 1, 2, text.n_tokens, 3);
        check(same_all(ctx_src.get(), ref_0, ref_1, to_source), std::string("a whole context with ") + src.name + ", loaded into an empty one, decodes like its source");

        llama_context_ptr ctx = make_ctx(model, unified);
        for (const content & dst : contents) {
            if (dst.copy || skip(dst)) {
                continue;
            }
            const std::string what = std::string("a whole context with ") + src.name + ", loaded over one with " + dst.name;

            llama_memory_clear(llama_get_memory(ctx.get()), true);
            fill(ctx.get(), 0, 1, dst);
            fill(ctx.get(), 1, 3, text);
            decode(ctx.get(), 0, 1, dst.n_tokens, 1); // now the compacted tokens of the destination are on the device

            check(load_all(ctx.get(), state),                   what + ": the load succeeds");
            check(save_all(ctx.get()) == state,                 what + ": it is the one that was saved");
            check(same_all(ctx.get(), ref_0, ref_1, to_load),   what + ": it decodes like the reference");
        }
    }
}

void check_failed_load(llama_model * model, bool unified) {
    const content & src_all = contents[1];

    const std::string file = "test-kv-compact-state-load-" + std::to_string(std::random_device()()) + ".tmp";

    for (const content & src : { contents[1], contents[2], contents[3] }) {
        if (skip(src)) {
            continue;
        }
        llama_context_ptr ctx_src       = make_ctx(model, unified);
        llama_context_ptr ctx_src_other = make_ctx(model, !unified);
        fill(ctx_src.get(),       0, 0, src);
        fill(ctx_src.get(),       1, 2, src_all);
        fill(ctx_src_other.get(), 0, 0, src);

        const bytes state       = save(ctx_src.get(), 0);
        const bytes state_other = save(ctx_src_other.get(), 0);
        const bytes whole       = save_all(ctx_src.get());
        const bytes whole_other = save_all(ctx_src_other.get());

        // a memory without streams (recurrent, DeepSeek V4) takes the state of both settings: nothing to refuse there
        const bool other_kind     = !load(make_ctx(model, unified).get(), 1, state_other);
        const bool other_kind_all = llama_state_set_data(make_ctx(model, unified).get(), whole_other.data(), whole_other.size()) == 0;

        const llama_token token = 1;
        const size_t      n_file = llama_state_seq_save_file(ctx_src.get(), file.c_str(), 0, &token, 1);
        bytes file_data(n_file);
        {
            std::ifstream in(file, std::ios::binary);
            in.read((char *) file_data.data(), n_file);
            GGML_ASSERT(in && in.peek() == EOF);
        }

        for (const content & dst : contents) {
            if (dst.copy || skip(dst)) {
                continue;
            }
            const std::string what = std::string(src.name) + ", loaded over " + dst.name;

            llama_context_ptr ctx = make_ctx(model, unified);
            const bytes empty     = save(ctx.get(), 1);
            const bytes empty_all = save_all(ctx.get());
            fill(ctx.get(), 0, 2, src_all);
            fill(ctx.get(), 1, 1, dst);

            const bytes before_all = save_all(ctx.get());
            const bytes before     = save(ctx.get(), 1);
            const bytes other      = save(ctx.get(), 0);
            const auto  restore    = [&]() {
                GGML_ASSERT(llama_state_set_data(ctx.get(), before_all.data(), before_all.size()) == before_all.size());
            };
            const logits ref_other = decode(ctx.get(), 0, 2, src_all.n_tokens, 1);
            restore();

            // whether a failed load of sequence 1 left it as it was (0), empty (1), or with something else (2)
            const auto left = [&]() {
                const bytes now = save(ctx.get(), 1);
                // a load can take a cell of the other sequence that the sliding window of its next token does not reach
                const bool other_ok = save(ctx.get(), 0) == other || same(decode(ctx.get(), 0, 2, src_all.n_tokens, 1), ref_other, to_source);
                return !other_ok ? 2 : now == before ? 0 : now == empty ? 1 : 2;
            };
            const auto left_all = [&]() {
                const bytes now = save_all(ctx.get());
                return now == before_all ? 0 : now == empty_all ? 1 : 2;
            };

            // the state of a cache with another number of streams. A cache in one part checks that before it changes anything
            const int limit = dynamic_cast<llama_kv_cache *>(ctx->get_memory()) != nullptr ? 0 : 1;
            if (other_kind) {
                check(!load(ctx.get(), 1, state_other) && left() <= limit, what + ": a state of another kind of cache does not leave a part of it");
                restore();
            }
            if (other_kind_all) {
                check(llama_state_set_data(ctx.get(), whole_other.data(), whole_other.size()) == 0 && left_all() <= limit,
                      what + ": a whole context of another kind does not leave a part of it");
                restore();
            }

            // a state that is cut off
            const auto check_cuts = [&](const char * kind, const std::set<size_t> & cuts, const std::function<bool(size_t)> & load_cut, const std::function<int()> & left) {
                int n_bad = 0;
                for (const size_t cut : cuts) {
                    const bool loaded = load_cut(cut);
                    if (loaded || left() == 2) {
                        if (n_bad++ == 0) {
                            std::printf("  the first bad cut is at %zu\n", cut);
                        }
                    }
                    restore();
                }
                check(n_bad == 0, what + ": " + kind + " that is cut off leaves it as it was or empty (" + std::to_string(n_bad) + " of " + std::to_string(cuts.size()) + " do not)");
            };
            check_cuts("a state", cuts_of(state.size(), 48), [&](size_t cut) {
                return llama_state_seq_set_data(ctx.get(), state.data(), cut, 1) != 0;
            }, left);
            check_cuts("a whole context", cuts_of(whole.size(), 32), [&](size_t cut) {
                return llama_state_set_data(ctx.get(), whole.data(), cut) != 0;
            }, left_all);
            check_cuts("a file", cuts_of(n_file, 12), [&](size_t cut) {
                {
                    std::ofstream out(file, std::ios::binary | std::ios::trunc);
                    out.write((const char *) file_data.data(), cut);
                    GGML_ASSERT(out);
                }
                llama_token out;
                size_t n_out = 0;
                return llama_state_seq_load_file(ctx.get(), file.c_str(), 1, &out, 1, &n_out) != 0;
            }, left);
        }
    }
    std::remove(file.c_str());
}

// a checkpoint that cannot be loaded, then an older one that can: the server goes back in this way to the last token that a
// prompt shares with the one before it
void check_failed_checkpoint(llama_model * model, bool unified) {
    const llama_state_seq_flags partial = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

    for (const content & src : contents) {
        if (src.n_tokens == 0 || src.copy || skip(src)) {
            continue;
        }
        const int n = src.n_tokens;

        llama_context_ptr ctx = make_ctx(model, unified);
        const auto filled = [&]() {
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            fill(ctx.get(), 0, 2, contents[1]);
            fill(ctx.get(), 1, 0, src);
        };
        filled();
        const logits ref_other = decode(ctx.get(), 0, 2, contents[1].n_tokens, 1);
        const logits ref       = decode(ctx.get(), 1, 0, n, 3);

        filled();
        const bytes older = save(ctx.get(), 1, partial);
        GGML_ASSERT(!decode(ctx.get(), 1, 0, n, 8).empty());
        const bytes newer = save(ctx.get(), 1, partial);
        const bytes all   = save_all(ctx.get());

        const auto go_back = [&]() {
            return load(ctx.get(), 1, older, partial) && llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, n, -1) &&
                   same(decode(ctx.get(), 1, 0, n, 3), ref, to_source) &&
                   same(decode(ctx.get(), 0, 2, contents[1].n_tokens, 1), ref_other, to_source);
        };
        check(go_back(), std::string(src.name) + ", back to a checkpoint");

        int n_bad = 0;
        const std::set<size_t> cuts = cuts_of(newer.size(), 12);
        for (const size_t cut : cuts) {
            GGML_ASSERT(llama_state_set_data(ctx.get(), all.data(), all.size()) == all.size());
            const bool loaded = llama_state_seq_set_data_ext(ctx.get(), newer.data(), cut, 1, partial) != 0;
            if ((loaded || !go_back()) && n_bad++ == 0) {
                std::printf("  the first bad cut is at %zu of %zu\n", cut, newer.size());
            }
        }
        check(n_bad == 0, std::string(src.name) + ", a checkpoint that is cut off, then back to an older one (" + std::to_string(n_bad) + " of " +
              std::to_string(cuts.size()) + " are wrong)");
    }
}

// llama_memory_seq_add() and a copy to another stream change K and V with the next decode. A state that is saved before it
// has to have the new ones, and a load must not mix with a copy that comes after it
void check_pending(llama_model * model, bool unified) {
    const content & other = contents[1];

    for (const content & src : { contents[1], contents[3], contents[4] }) {
        if (skip(src)) {
            continue;
        }
        const auto filled = [&]() {
            llama_context_ptr ctx = make_ctx(model, unified);
            fill(ctx.get(), 0, 0, src);
            return ctx;
        };
        const int n = src.n_tokens;

        bytes  state_other;
        logits ref, ref_other;
        {
            llama_context_ptr ctx = filled();
            fill(ctx.get(), 1, 1, other);
            state_other = save(ctx.get(), 1);
            ref         = decode(ctx.get(), 0, 0, n, 3);
            ref_other   = decode(ctx.get(), 1, 1, other.n_tokens, 3);
        }

        if (llama_memory_can_shift(llama_get_memory(filled().get()))) {
            llama_context_ptr ctx = filled();
            llama_memory_seq_add(llama_get_memory(ctx.get()), 0, 0, -1, 5);
            const bytes  state       = save(ctx.get(), 0);
            const logits ref_shifted = decode(ctx.get(), 0, 0, n + 5, 3);

            llama_context_ptr ctx_dst = make_ctx(model, unified);
            check(load(ctx_dst.get(), 1, state) && same(decode(ctx_dst.get(), 1, 0, n + 5, 3), ref_shifted, to_source),
                  std::string(src.name) + ", saved right after a shift");
        }
        if (unified) {
            continue; // a copy only adds its cells to the other sequence
        }
        {
            llama_context_ptr ctx = filled();
            llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);
            const bytes state = save(ctx.get(), 1);

            llama_context_ptr ctx_dst = make_ctx(model, unified);
            check(load(ctx_dst.get(), 0, state) && same(decode(ctx_dst.get(), 0, 0, n, 3), ref, to_source),
                  std::string(src.name) + ", saved right after it was copied to another stream");
        }
        {
            llama_context_ptr ctx = filled();
            llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);
            check(load(ctx.get(), 1, state_other) && same(decode(ctx.get(), 1, 1, other.n_tokens, 3), ref_other, to_source) &&
                  same(decode(ctx.get(), 0, 0, n, 3), ref, to_source), std::string(src.name) + ", copied, then another state loaded over the copy");
        }
        {
            llama_context_ptr ctx = filled();
            llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);
            check(load(ctx.get(), 0, state_other) && same(decode(ctx.get(), 0, 1, other.n_tokens, 3), ref_other, to_source) &&
                  same(decode(ctx.get(), 1, 0, n, 3), ref, to_source), std::string(src.name) + ", copied, then another state loaded over the source");
        }
    }
}

// a sampler for the backend whose graph needs more memory than there is: the context cannot reserve its graphs, and with
// that it cannot run the updates that a state waits for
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

// a state that cannot be saved is an error, and the file that was there stays
void check_failed_save(llama_model * model) {
    const content & src = contents[1];
    const std::string file = "test-kv-compact-state-save-" + std::to_string(std::random_device()()) + ".tmp";
    const auto read_file = [&]() {
        std::ifstream in(file, std::ios::binary);
        return bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };

    llama_context_ptr ctx = make_ctx(model, true);
    fill(ctx.get(), 0, 0, src);
    const llama_token token = 1;
    const size_t n_saved = llama_state_seq_save_file(ctx.get(), file.c_str(), 0, &token, 1);
    const bytes  saved   = read_file();
    check(n_saved > 0 && saved.size() == n_saved, "a state is saved to a file");

    // the context tries to reserve its graphs once for a new setting, so each try gets a new sampler
    std::vector<llama_sampler_ptr> samplers;
    const auto set_huge = [&]() {
        samplers.push_back(make_huge_sampler());
        return llama_set_sampler(ctx.get(), 0, nullptr) && llama_set_sampler(ctx.get(), 0, samplers.back().get());
    };
    if (set_huge()) {
        check(llama_state_seq_get_size(ctx.get(), 0) == 0, "a state that cannot be saved has no size");
        check(set_huge() && llama_state_seq_save_file(ctx.get(), file.c_str(), 0, &token, 1) == 0 && read_file() == saved,
              "a state that cannot be saved leaves the file as it was");
        check(set_huge() && !llama_state_save_file(ctx.get(), file.c_str(), &token, 1) && read_file() == saved,
              "a whole context that cannot be saved leaves the file as it was");
        check(llama_set_sampler(ctx.get(), 0, nullptr) && llama_state_seq_save_file(ctx.get(), file.c_str(), 0, &token, 1) == n_saved &&
              read_file() == saved, "it is saved again without that sampler");
    }
    std::remove(file.c_str());
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model>...\n", argv[0]);
        return 1;
    }

    llama_backend_init();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr); // the failed loads log an error each

    for (int i = 1; i < argc; ++i) {
        // the thousands of loads that fail run on the CPU, a GPU can take a while for each access to its memory
        llama_model_params mparams = llama_model_default_params();
        llama_model_ptr model(llama_model_load_from_file(argv[i], mparams));
        mparams.n_gpu_layers = 0;
        llama_model_ptr model_cpu(llama_model_load_from_file(argv[i], mparams));
        if (!model || !model_cpu) {
            std::fprintf(stderr, "failed to load %s\n", argv[i]);
            return 1;
        }
        {
            llama_context_ptr ctx = make_ctx(model.get(), true);
            const auto * kv = llama_kv_compact_get_cache(ctx->get_memory());
            can_compact = kv != nullptr && kv->supports_compaction();
        }
        for (const bool unified : { true, false }) {
            n_checks = 0;
            to_load.largest = to_source.largest = 0.0f;
            const int n_failed_before = n_failed;
            std::printf("%s, %s%s\n", argv[i], unified ? "one stream" : "one stream per sequence", can_compact ? "" : ", no compaction");
            check_load(model.get(), unified);
            check_load_all(model.get(), unified);
            check_pending(model.get(), unified);
            check_failed_load(model_cpu.get(), unified);
            check_failed_checkpoint(model_cpu.get(), unified);
            if (unified) {
                check_failed_save(model.get());
            }
            std::printf("  %d checks, %d failed, logits off by up to %.1e (source: %.1e) of the largest one\n",
                    n_checks, n_failed - n_failed_before, to_load.largest, to_source.largest);
        }
    }

    llama_backend_free();

    std::printf("%s\n", n_failed == 0 ? "PASSED" : "FAILED");
    return n_failed == 0 ? 0 : 1;
}
