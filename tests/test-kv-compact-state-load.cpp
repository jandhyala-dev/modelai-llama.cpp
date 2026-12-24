// A state load replaces the whole sequence: its live cells together with its compacted tokens.
//
// The compacted tokens stand for cells that a reclaim has freed, and after a compaction without a live suffix, which is the
// default, a sequence has no live cell at all. A load that replaces only one of the two leaves a sequence with a hole in it,
// or with tokens of two texts. This test checks for each kind of memory that
//   1. a loaded sequence is the one that was saved, whatever the destination held before, and decodes like it;
//   2. the other sequences stay as they are, also one that shares its cells with the destination;
//   3. the same holds for a whole context, which replaces all sequences;
//   4. a load that fails in the KV cache with the compacted tokens leaves the sequence there as it was, or empty. An iSWA or a
//      hybrid memory loads its parts one after the other, and after a failure its other parts can hold the new state or still
//      the old one. That is the same without a compaction, so a caller has to clear the sequence after a failed load.
//
// usage: test-kv-compact-state-load <model>...

#include "common.h"
#include "ggml-backend.h"
#include "llama-cpp.h"
#include "llama.h"
#include "src/llama-context.h"
#include "src/llama-io.h"
#include "src/llama-kv-cache.h"
#include "src/llama-kv-compact-utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

// what the KV cache that holds the compacted tokens has of a sequence (-1: of all), without the other parts of the memory
bytes save_kv(llama_context * ctx, llama_seq_id seq) {
    struct writer : llama_io_write_i {
        bytes buf;
        void write(const void * src, size_t size) override {
            buf.insert(buf.end(), (const uint8_t *) src, (const uint8_t *) src + size);
        }
        void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
            buf.resize(buf.size() + size);
            ggml_backend_tensor_get(tensor, buf.data() + buf.size() - size, offset, size);
        }
        size_t n_bytes() override {
            return buf.size();
        }
    };
    writer io;
    llama_synchronize(ctx);
    llama_kv_compact_get_cache(ctx->get_memory())->state_write(io, seq, 0);
    return io.buf;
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

void check_load(llama_model * model, bool unified) {
    for (const llama_state_seq_flags flags : { LLAMA_STATE_SEQ_FLAGS_NONE, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE }) {
        for (const content & src : contents) {
            // a state on the device stays in its context, so the source is sequence 0 of the context that loads it
            auto source = [&](llama_context * ctx, bytes & state) {
                fill(ctx, 0, 0, src);
                state = save(ctx, 0, flags);
            };
            if (src.copy) {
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
                if (dst.copy && !unified) {
                    continue; // a copy to another stream waits for the next decode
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
        if (src.copy) {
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
            if (dst.copy) {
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

    for (const content & src : { contents[1], contents[2], contents[3] }) {
        llama_context_ptr ctx_src       = make_ctx(model, unified);
        llama_context_ptr ctx_src_other = make_ctx(model, !unified);
        fill(ctx_src.get(),       0, 0, src);
        fill(ctx_src.get(),       1, 2, src_all);
        fill(ctx_src_other.get(), 0, 0, src);

        const bytes state       = save(ctx_src.get(), 0);
        const bytes state_other = save(ctx_src_other.get(), 0);
        const bytes whole       = save_all(ctx_src.get());
        const bytes whole_other = save_all(ctx_src_other.get());

        for (const content & dst : contents) {
            if (dst.copy) {
                continue;
            }
            const std::string what = std::string(src.name) + ", loaded over " + dst.name;

            llama_context_ptr ctx = make_ctx(model, unified);
            const bytes empty     = save_kv(ctx.get(), 1);
            const bytes empty_all = save_kv(ctx.get(), -1);
            fill(ctx.get(), 0, 2, src_all);
            fill(ctx.get(), 1, 1, dst);

            const bytes before_all = save_all(ctx.get());
            const bytes before     = save(ctx.get(), 1);

            // the state of a cache with another number of streams
            check(!load(ctx.get(), 1, state_other) && save_all(ctx.get()) == before_all, what + ": a state of another kind of cache changes nothing");
            check(llama_state_set_data(ctx.get(), whole_other.data(), whole_other.size()) == 0 && save_all(ctx.get()) == before_all,
                  what + ": a whole context of another kind changes nothing");

            // A state that is cut off in the KV cache with the compacted tokens, which comes first. Only this cache is checked
            const bytes  kv_before     = save_kv(ctx.get(), 1);
            const bytes  kv_before_all = save_kv(ctx.get(), -1);
            const size_t n_kv          = save_kv(ctx_src.get(), 0).size();
            const size_t n_prefix      = src.n_live < 0 ? 8 : 0; // the size of a state without compacted tokens is known
            const size_t n_head        = 2*sizeof(uint32_t);

            std::set<size_t> cuts;
            for (size_t i = 0; i < 48; ++i) {
                cuts.insert(i);                                   // the header and the first cells
                cuts.insert(n_head + n_kv - n_prefix - i);        // the end of the cells
                cuts.insert(n_head + (n_kv - 1)*i/48);            // anywhere
            }
            size_t n_bad = 0, n_unchanged = 0;
            for (const size_t cut : cuts) {
                if (cut >= n_head + n_kv) {
                    continue;
                }
                const bool  loaded = llama_state_seq_set_data(ctx.get(), state.data(), cut, 1) != 0;
                const bytes now    = save_kv(ctx.get(), 1);
                if (loaded || (now != kv_before && now != empty)) {
                    if (n_bad++ == 0) {
                        std::printf("  the first bad cut is at %zu of %zu bytes\n", cut, n_head + n_kv);
                    }
                }
                n_unchanged += now == kv_before;
                GGML_ASSERT(load(ctx.get(), 1, before));
            }
            check(n_bad == 0, what + ": cut off, it leaves the sequence in this cache as it was or empty (" + std::to_string(n_bad) + " of " + std::to_string(cuts.size()) + " do not)");
            check(n_unchanged >= n_head, what + ": cut off in its header, it changes nothing");

            // the same for a whole context, only if there is nothing but this KV cache
            if (dynamic_cast<llama_kv_cache *>(ctx->get_memory()) == nullptr) {
                continue;
            }
            n_bad = 0;
            for (size_t i = 0; i < 160; ++i) {
                const size_t cut    = i < 96 ? i : (whole.size() - 1)*(i - 96)/63;
                const bool   loaded = llama_state_set_data(ctx.get(), whole.data(), cut) != 0;
                const bytes  now    = save_kv(ctx.get(), -1);
                if (loaded || (now != kv_before_all && now != empty_all)) {
                    if (n_bad++ == 0) {
                        std::printf("  the first bad cut is at %zu of %zu bytes\n", cut, whole.size());
                    }
                }
                GGML_ASSERT(llama_state_set_data(ctx.get(), before_all.data(), before_all.size()) == before_all.size());
            }
            check(n_bad == 0, what + ": a whole context that is cut off leaves the cache as it was or empty (" + std::to_string(n_bad) + " of 160 do not)");
        }
    }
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
        for (const bool unified : { true, false }) {
            n_checks = 0;
            to_load.largest = to_source.largest = 0.0f;
            const int n_failed_before = n_failed;
            std::printf("%s, %s\n", argv[i], unified ? "one stream" : "one stream per sequence");
            check_load(model.get(), unified);
            check_load_all(model.get(), unified);
            check_failed_load(model_cpu.get(), unified);
            std::printf("  %d checks, %d failed, logits off by up to %.1e (source: %.1e) of the largest one\n",
                    n_checks, n_failed - n_failed_before, to_load.largest, to_source.largest);
        }
    }

    llama_backend_free();

    std::printf("%s\n", n_failed == 0 ? "PASSED" : "FAILED");
    return n_failed == 0 ? 0 : 1;
}
