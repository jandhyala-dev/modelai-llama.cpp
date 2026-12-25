// A decode call whose tokens take several ubatches must give every token its whole attention window.
//
// llama_kv_cache::prepare() places all ubatches of a call to see whether they fit, and takes them out again. With a sliding
// window (Gemma 3 and 4, EXAONE 4) a ubatch can reuse the cell of a token that is out of the window, and apply_ubatch() then
// takes all earlier positions from that sequence too. prepare() did not put those back. The window of a later ubatch ends
// later, so the tokens of an earlier ubatch of the same call lost cells that they still attend to. A cell is reused once a
// removal has moved the head of the cache back, which the server does at the start of every request.
//
// This test decodes a sequence in pieces of one or two ubatches. Other contexts decode the same pieces, but in between they
// decode and remove pieces of a second sequence, or remove the last tokens of the first one and decode them again with the next
// piece. The logits at the end of each piece must be those of the context that only decodes the pieces.
//
// usage: test-kv-cache-ubatches [-n histories] [-s seed] [-d max_diff] <model>...

#include "common.h"
#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

using logits = std::vector<float>;

constexpr int n_tokens_all = 285;

// The contexts put their tokens into other cells, which changes the order of the sums: the last bits of the logits, up to
// 2e-5 of the largest one in the generated models of 24 seeds. A token that misses a part of its window is off by 7e-4 of it
// or more.
// Gemma 4 needs -d 3e-3: the CPU looks up GELU in a table of half-precision values, which turns these last bits into 6e-4 of
// the largest logit (with a GELU that is computed it is 5e-5). There a token that misses a part of its window is off by 1e-2
double max_diff = 1e-4;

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

// what a context does besides the pieces
enum kind { NOTHING, OTHER_SEQUENCE, REWIND };

struct history {
    std::vector<logits>      pieces; // the logits of the last token of each piece
    std::vector<std::string> events; // what happened before each piece
    bool                     ok = true;
};

history run(llama_model * model, const std::vector<llama_token> & tokens, kind k, int seed) {
    history res;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 2048;
    cparams.n_batch         = 64;
    cparams.n_ubatch        = 32;
    cparams.n_seq_max       = 2;
    cparams.kv_unified      = true;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    if (!ctx) {
        res.ok = false;
        return res;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(ctx.get());

    // tokens[pos0, pos0 + n) of a sequence, in one call
    const auto decode = [&](const std::vector<llama_token> & t, llama_seq_id seq, llama_pos pos0, int n) {
        common_batch batch(ctx.get());
        for (int i = 0; i < n; ++i) {
            batch.add(t[pos0 + i], pos0 + i, seq, i == n - 1);
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            res.ok = false;
        }
    };

    std::mt19937 rng_sizes(99);     // the same pieces in every context
    std::mt19937 rng(1000 + seed);
    const int sizes[] = { 7, 19, 33, 50 };

    llama_pos   n_other  = 0; // tokens of the second sequence
    int         n_rewind = 0; // tokens of the first one to decode again
    std::string event;

    for (llama_pos cut = 0; cut < n_tokens_all && res.ok;) {
        const bool last = cut + 1 == n_tokens_all;
        const int  n    = last ? 1 : std::min(n_tokens_all - 1 - cut, sizes[rng_sizes() % 4]);

        if (last && n_other > 0) {
            res.ok = res.ok && llama_memory_seq_rm(mem, 1, -1, -1);
            event += " rm";
        }

        decode(tokens, 0, cut - n_rewind, n + n_rewind);
        cut += n;
        n_rewind = 0;
        if (!res.ok) {
            break;
        }

        const float * l = llama_get_logits_ith(ctx.get(), -1);
        res.pieces.emplace_back(l, l + n_vocab);
        res.events.push_back(event);
        event.clear();

        if (cut >= n_tokens_all - 1) {
            continue;
        }
        if (k == OTHER_SEQUENCE) {
            const int n_new = 1 + rng() % 45;
            std::vector<llama_token> other(n_other + n_new);
            for (auto & t : other) {
                t = 5 + rng() % (n_vocab - 5);
            }
            decode(other, 1, n_other, n_new);
            event    = " other[" + std::to_string(n_other) + "," + std::to_string(n_other + n_new) + ")";
            n_other += n_new;
            if (rng() % 2) {
                res.ok  = res.ok && llama_memory_seq_rm(mem, 1, -1, -1);
                n_other = 0;
                event  += " rm";
            }
        } else if (k == REWIND && rng() % 2) {
            // as a server does for a request that shares only a part of the cached prompt
            n_rewind = 1 + rng() % 8;
            res.ok   = res.ok && llama_memory_seq_rm(mem, 0, cut - n_rewind, -1);
            event    = " rewind " + std::to_string(n_rewind);
        }
    }

    return res;
}

} // namespace

int main(int argc, char ** argv) {
    int n_hist = 40;
    int seed   = 5;
    std::vector<std::string> models;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "-n" || arg == "-s") && i + 1 < argc) {
            (arg == "-n" ? n_hist : seed) = std::atoi(argv[++i]);
        } else if (arg == "-d" && i + 1 < argc) {
            max_diff = std::atof(argv[++i]);
        } else {
            models.push_back(arg);
        }
    }
    if (models.empty()) {
        std::fprintf(stderr, "usage: %s [-n histories] [-s seed] [-d max_diff] <model>...\n", argv[0]);
        return 1;
    }

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR && level != GGML_LOG_LEVEL_CONT) {
            std::fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();

    int n_failed = 0;

    for (const auto & path : models) {
        // on the CPU: there the same tokens in other cells give the same logits but for the last bits
        llama_model_params mparams = llama_model_default_params();
        ggml_backend_dev_t no_devices[] = { nullptr };
        mparams.devices      = no_devices;
        mparams.n_gpu_layers = 0;
        llama_model_ptr model(llama_model_load_from_file(path.c_str(), mparams));
        if (!model) {
            std::fprintf(stderr, "failed to load %s\n", path.c_str());
            return 1;
        }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        std::mt19937 rng(seed);
        std::vector<llama_token> tokens(n_tokens_all);
        for (auto & t : tokens) {
            t = 5 + rng() % (n_vocab - 5);
        }

        const history ref = run(model.get(), tokens, NOTHING, 0);
        if (!ref.ok) {
            std::fprintf(stderr, "the reference failed to decode\n");
            return 1;
        }

        int    n_wrong = 0;
        double worst   = 0.0;
        for (int h = 1; h <= n_hist; ++h) {
            const kind    k   = h % 2 ? OTHER_SEQUENCE : REWIND;
            const history cur = run(model.get(), tokens, k, h);
            bool wrong = !cur.ok || cur.pieces.size() != ref.pieces.size();
            for (size_t i = 0; i < ref.pieces.size() && !wrong; ++i) {
                const double d = diff(cur.pieces[i], ref.pieces[i]);
                if (d > max_diff) {
                    wrong = true;
                    std::printf("  FAIL: history %d (%s): piece %zu of %zu is off by %.1e of the largest logit, after%s\n",
                            h, k == OTHER_SEQUENCE ? "a second sequence" : "rewinds", i, ref.pieces.size(), d, cur.events[i].c_str());
                } else {
                    worst = std::max(worst, d);
                }
            }
            if (!cur.ok) {
                std::printf("  FAIL: history %d did not decode\n", h);
            }
            n_wrong += wrong;
        }
        std::printf("%s (sliding window %d): %d of %d histories wrong, the others are off by at most %.1e of the largest logit\n",
                path.substr(path.find_last_of('/') + 1).c_str(), llama_model_n_swa(model.get()), n_wrong, n_hist, worst);
        n_failed += n_wrong;
    }

    llama_backend_free();

    std::printf("%s\n", n_failed == 0 ? "PASSED" : "FAILED");
    return n_failed == 0 ? 0 : 1;
}
