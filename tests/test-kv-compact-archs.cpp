// A compaction must give the right logits on every architecture that the gate accepts.
//
// select keeps the earliest tokens of the range as they are, with zero beta. So compacting a range is the same as removing
// its other tokens from the KV cache: a reference that does not use the compaction code and holds for any weights. The test
// does both on every generated model and compares the logits of the batches that a server sends: one token, several tokens
// with the logits of the last one or of all of them, more tokens than a ubatch holds, and tokens of two sequences. For the
// last batch the second sequence is compacted too.
//
// The scale of the comparison comes from the model: how far its logits move when one more token is removed. The tolerance is
// 3% of that, because an error can move them much less than a missing token does: a wrong K in one layer, or a K and a V that
// do not belong together. It has a floor for the rounding, which is not always small: Metal multiplies matrices in half
// precision, the CPU looks up GELU in a table of half-precision values, and a number at the edge between two such values can
// fall to either side. None of 112000 steps with random models of all architectures was beyond the tolerance, but about one in
// 1000 of the architectures with the most rounding is, by up to 4 times. So a step fails if it is beyond the tolerance with
// every one of four prompts, or far beyond it with one of them.
//
// If an architecture fails, its graph does not give the compacted tokens to every attention layer, or its memory keeps
// something else per KV cell. Support it, or refuse it in llama_kv_cache::compaction_unsupported_reason() and add it to the
// refusals below. The test fails as well if the gate refuses a model that is not in that list.
//
// usage: test-kv-compact-archs --models <dir> [--filter <regex>] [-j <workers>] [-v]

#include "common.h"
#include "ggml.h"
#include "llama-cpp.h"
#include "llama.h"
#include "src/llama-context.h"
#include "src/llama-kv-cache.h"
#include "src/llama-kv-compact-utils.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr llama_pos n_prompt    = 96;
constexpr llama_pos suffix_pos0 = 72; // [0, suffix_pos0) is compacted ...
constexpr llama_pos n_keep      = 32; // ... to its first n_keep tokens
constexpr int       n_tries     = 4;  // prompts, the next one only if a step was beyond the tolerance
constexpr float     tol_effect  = 0.03f; // of the effect of one token
constexpr float     tol_scale   = 5e-5f; // of the largest logit
constexpr float     tol_far     = 20.0f; // times the tolerance: not rounding

struct step {
    const char * name;
    int          n_tokens_0; // tokens of sequence 0
    int          n_tokens_1; // tokens of sequence 1
    bool         all_logits; // else those of the last token of each sequence
    bool         compact_1;  // compact sequence 1 before this step
};

const step steps[] = {
    { "one token",                    1, 0, false, false },
    { "6 tokens, logits of the last", 6, 0, false, false },
    { "6 tokens, all logits",         6, 0, true,  false },
    { "24 tokens in 2 ubatches",     24, 0, false, false },
    { "two sequences",                3, 3, false, false },
    { "two compacted sequences",      3, 3, false, true  },
};

enum class variant { COMPACTED, REFERENCE, ONE_FEWER };

struct config {
    const char *          name;
    llama_flash_attn_type flash_attn;
    bool                  unified;
};

const config configs[] = {
    { "unified cache",                      LLAMA_FLASH_ATTN_TYPE_AUTO,     true  },
    { "one stream each, no flash attention", LLAMA_FLASH_ATTN_TYPE_DISABLED, false },
};

// the generated models that the gate refuses, by reason (docs/kv-compaction-integration.md explains them)
const std::map<std::string, std::vector<std::string>> refusals = {
    { "k_only_cache",           { "deepseek2-moe", "glm5-next-moe", "kimi-k3-moe", "kimi-k31-moe", "kimi-linear-moe",
                                  "mistral4-moe", "raon1-moe", "xing4_0-moe" } },
    { "mrope_positions",        { "bailingmoe3-moe", "glm4-dense", "glm4moe-moe", "hunyuan_vl-dense", "paddleocr-moe",
                                  "qwen2vl-dense" } },
    { "ngram_token_history",    { "qwen4exp-moe" } },
    { "no_attention_layers",    { "lfm2-dense" } },
    { "no_kv_cache",            { "deepseek32-moe", "deepseek4-moe", "deepseek41-moe", "dots3note-moe", "dream-dense",
                                  "glm-dsa-moe", "hy_v4-moe", "hy_v4_flash-moe", "llada-dense", "llada-moe-moe", "mamba-dense",
                                  "mamba2-dense", "minimax-m3-moe", "mistral-large4-moe", "rnd1-moe" } },
    { "qsa_attention",          { "qwen4exp-dense-no-ple", "qwen4exp-qsa-no-ple" } },
    { "relative_position_bias", { "inkling2-moe" } },
    { "swa_cache",              { "moshi-dense" } },
};

using logits_t = std::vector<std::vector<float>>; // per step

thread_local std::string current_model; // for an assertion that fails in the library

void on_abort(const char * message) {
    std::fprintf(stderr, "%s: %s\n", current_model.c_str(), message);
}

logits_t run(llama_model * model, const config & cfg, variant v, int prompt) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = cfg.unified ? 256 : 512;
    cparams.n_batch         = 128;
    cparams.n_ubatch        = 16;
    cparams.n_seq_max       = 2;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    cparams.kv_unified      = cfg.unified;
    cparams.flash_attn_type = cfg.flash_attn;

    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    if (!ctx) {
        throw std::runtime_error("failed to create a context");
    }

    llama_kv_cache * kv = llama_kv_compact_get_cache(ctx->get_memory());
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_pos n_past[2] = { 0, 0 };

    // one batch, or one per sequence
    auto decode = [&](int n_tokens_0, int n_tokens_1, bool all_logits, bool no_logits, bool split) {
        std::vector<float> res;
        const int n_tokens[2] = { n_tokens_0, n_tokens_1 };
        common_batch batch(ctx.get());
        std::vector<int> outputs;
        for (llama_seq_id s = 0; s < 2; ++s) {
            for (int i = 0; i < n_tokens[s]; ++i) {
                const bool        output = !no_logits && (all_logits || i == n_tokens[s] - 1);
                const llama_token token  = 5 + (n_past[s]*(7 + 2*prompt) + s*3 + prompt) % (n_vocab - 5);
                if (output) {
                    outputs.push_back(batch.size());
                }
                batch.add(token, n_past[s]++, s, output);
            }
            if (batch.size() == 0 || (s == 0 && !split)) {
                continue;
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                throw std::runtime_error("failed to decode");
            }
            for (const int i : outputs) {
                const float * logits = llama_get_logits_ith(ctx.get(), i);
                res.insert(res.end(), logits, logits + n_vocab);
            }
            batch.clear();
            outputs.clear();
        }
        return res;
    };

    // sequence 0 gives its cells back, sequence 1 keeps them, masked
    auto compact = [&](llama_seq_id seq) {
        if (v == variant::COMPACTED) {
            llama_compact_params params = llama_compact_default_params();
            params.target_tokens      = n_keep;
            params.live_suffix_tokens = n_past[seq] - suffix_pos0;
            params.reclaim            = seq == 0;
            if (llama_kv_cache_compact(ctx.get(), seq, params) != n_keep) {
                throw std::runtime_error("failed to compact");
            }
        } else {
            llama_synchronize(ctx.get());
            kv->seq_rm(seq, v == variant::ONE_FEWER ? n_keep - 1 : n_keep, suffix_pos0);
        }
    };

    decode(n_prompt, 0, false, true, false);
    decode(0, n_prompt, false, true, false);
    compact(0);

    logits_t res;
    for (const auto & st : steps) {
        if (st.compact_1) {
            compact(1);
        }
        // Two compacted sequences, or a compacted one in a cache with several streams, get a ubatch each. The reference has
        // to do the same: the logits of some models depend on it (plamo2 and metis16: the recurrent layers, cogvlm: all outputs)
        const bool split = v != variant::COMPACTED && (st.compact_1 || !cfg.unified);
        res.push_back(decode(st.n_tokens_0, st.n_tokens_1, st.all_logits, false, split));
    }
    return res;
}

float max_abs(const std::vector<float> & a) {
    float res = 0.0f;
    for (const float x : a) {
        res = std::max(res, std::fabs(x));
    }
    return res;
}

// infinite if a value is not finite
float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.empty() || a.size() != b.size()) {
        return INFINITY;
    }
    float res = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (!std::isfinite(d)) {
            return INFINITY;
        }
        res = std::max(res, d);
    }
    return res;
}

struct result {
    enum { OK, FAIL, REFUSED } status = FAIL;
    std::string details;
};

result check_model(llama_model * model, bool verbose) {
    {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx     = 256;
        cparams.n_seq_max = 2;
        llama_context_ptr ctx(llama_init_from_model(model, cparams));
        if (!ctx) {
            return { result::FAIL, "failed to create a context" };
        }
        const llama_kv_cache * kv = llama_kv_compact_get_cache(ctx->get_memory());
        if (kv == nullptr) {
            return { result::REFUSED, "no_kv_cache" };
        }
        if (!kv->supports_compaction()) {
            return { result::REFUSED, kv->compaction_unsupported_reason() };
        }
    }

    result res;
    res.status = result::OK;

    float worst = 0.0f; // relative to the tolerance
    for (const auto & cfg : configs) {
        std::vector<bool> passed(std::size(steps), false); // with one of the prompts
        bool wrong = false;
        for (int prompt = 0; prompt < n_tries && !wrong && std::count(passed.begin(), passed.end(), false) > 0; ++prompt) {
            const logits_t compacted = run(model, cfg, variant::COMPACTED, prompt);
            const logits_t reference = run(model, cfg, variant::REFERENCE, prompt);
            const logits_t one_fewer = run(model, cfg, variant::ONE_FEWER, prompt);

            for (size_t i = 0; i < std::size(steps); ++i) {
                const float scale  = max_abs(reference[i]);
                const float effect = max_abs_diff(one_fewer[i], reference[i]);
                const float diff   = max_abs_diff(compacted[i], reference[i]);
                const float tol    = std::max(tol_effect*effect, tol_scale*scale);
                const bool  usable = effect > 0.0f && std::isfinite(effect); // else the logits do not depend on the cells, or are NaN
                const bool  ok     = usable && diff <= tol;

                worst     = std::max(worst, diff/tol);
                passed[i] = passed[i] || ok;
                wrong     = wrong || diff > tol_far*tol;

                if (!ok || verbose) {
                    char line[256];
                    std::snprintf(line, sizeof(line), "\n    prompt %d, %s, %s: off by %.2e, one token fewer %.2e, largest logit %.2e%s",
                            prompt + 1, cfg.name, steps[i].name, diff, effect, scale,
                            ok ? "" : usable ? " (beyond the tolerance)" : " (nothing to compare)");
                    res.details += line;
                }
            }
        }
        if (wrong || std::count(passed.begin(), passed.end(), false) > 0) {
            res.status = result::FAIL;
        }
    }

    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.2f of the tolerance", worst);
    res.details = buf + res.details;

    return res;
}

} // namespace

int main(int argc, char ** argv) {
    std::string models_dir;
    std::string filter    = ".*";
    int         n_workers = 4;
    bool        verbose   = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--models" && i + 1 < argc) {
            models_dir = argv[++i];
        } else if (arg == "--filter" && i + 1 < argc) {
            filter = argv[++i];
        } else if (arg == "-j" && i + 1 < argc) {
            n_workers = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "-v") {
            verbose = true;
        } else {
            models_dir.clear();
            break;
        }
    }
    if (models_dir.empty()) {
        std::fprintf(stderr, "usage: %s --models <dir> [--filter <regex>] [-j <workers>] [-v]\n", argv[0]);
        return 1;
    }

    std::vector<std::string> paths;
    for (const auto & entry : std::filesystem::directory_iterator(models_dir)) {
        if (entry.path().extension() == ".gguf" && std::regex_search(entry.path().stem().string(), std::regex(filter))) {
            paths.push_back(entry.path().string());
        }
    }
    std::sort(paths.begin(), paths.end());

    llama_backend_init();
    ggml_set_abort_callback(on_abort);
    if (!verbose) {
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    }

    std::vector<result> results(paths.size());
    std::atomic<size_t> next { 0 };
    auto worker = [&]() {
        for (size_t i = next++; i < paths.size(); i = next++) {
            current_model = std::filesystem::path(paths[i]).stem().string();
            try {
                llama_model_ptr model(llama_model_load_from_file(paths[i].c_str(), llama_model_default_params()));
                results[i] = model ? check_model(model.get(), verbose) : result { result::FAIL, "failed to load" };
            } catch (const std::exception & err) {
                results[i] = { result::FAIL, err.what() };
            }
        }
    };
    std::vector<std::thread> workers;
    for (int i = 0; i < n_workers; ++i) {
        workers.emplace_back(worker);
    }
    for (auto & w : workers) {
        w.join();
    }

    std::map<std::string, std::string> expected; // model -> reason
    for (const auto & [reason, names] : refusals) {
        for (const auto & name : names) {
            expected[name] = reason;
        }
    }

    size_t n_ok = 0, n_failed = 0;
    std::map<std::string, std::string> refused; // reason -> models
    for (size_t i = 0; i < paths.size(); ++i) {
        const std::string name = std::filesystem::path(paths[i]).stem().string();

        const std::string reason     = results[i].status == result::REFUSED ? results[i].details : "";
        const std::string reason_exp = expected.count(name) > 0 ? expected[name] : "";
        if (reason != reason_exp && results[i].status != result::FAIL) {
            auto text = [](const std::string & r) { return r.empty() ? std::string("accepts it") : "refuses it (" + r + ")"; };
            results[i] = { result::FAIL, "the gate " + text(reason) + ", expected: " + text(reason_exp) };
        }

        switch (results[i].status) {
            case result::OK:      n_ok++;     std::printf("OK   %-22s %s\n", name.c_str(), results[i].details.c_str()); break;
            case result::FAIL:    n_failed++; std::printf("FAIL %-22s %s\n", name.c_str(), results[i].details.c_str()); break;
            case result::REFUSED: refused[results[i].details] += " " + name; break;
        }
    }
    for (const auto & [reason, names] : refused) {
        std::printf("refused (%s):%s\n", reason.c_str(), names.c_str());
    }
    std::printf("%zu models: %zu OK, %zu failed, %zu refused by the gate\n", paths.size(), n_ok, n_failed, paths.size() - n_ok - n_failed);

    llama_backend_free();

    if (n_ok == 0) {
        std::fprintf(stderr, "no model was compared\n");
        return 1;
    }
    return n_failed == 0 ? 0 : 1;
}
