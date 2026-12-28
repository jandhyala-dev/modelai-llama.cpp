// Compacted-prefix beta must reach the attention logits in the units the solver fits it in:
//
//     logit = kq_scale * (q . k) + beta        (llama_kv_compact_fit_beta, reconstruct)
//
// i.e. beta is added after the softmax scale, not before it.
//
// The check is an identity that holds for any weights, so it needs no reference outputs:
//
//   X: each pair of compacted tokens carries the same key and value, both with beta c
//   Y: the same keys and values, the first token of each pair with beta c + ln 2 and the
//      second masked with beta -inf
//
// After the scale, both weigh the pair's key by 2 e^(l + c), so X and Y must give the same
// logits. Before the scale (logit = s (q . k + beta)), X weighs it by 2 e^(s l + s c) and Y by
// 2^s e^(s l + s c), which differ whenever kq_scale != 1.
//
// With ALiBi the two copies sit at different positions, so their distance terms differ: for
// head h with slope m_h and the copy d = p_b - p_a later, X weighs the pair by
// e^(l + c) (e^(m_h p_a) + e^(m_h p_b)) relative to the query, and Y matches it with
// beta = c + ln(1 + e^(m_h d)) on the first copy. That also pins beta outside the slope:
// scaled by m_h like the mask, Y would come out as e^(m_h beta) instead.
//
//   W: as Y with the pair's roles swapped, so the -inf copy comes first. The first compacted
//      entry of the bias is then -inf, which must not leak into the live tokens' bias
//      (-inf * 0 = NaN).
//
// A last variant Z (as X, but every beta raised by 1) sets the scale of the checks: how far
// the logits move for a unit change of beta depends on the model, so X and Y must agree to
// within 1% of that, and that move must itself be clear of float noise (if beta were dropped
// entirely, X and Y would also agree, and the identity alone would pass vacuously). A beta
// applied before the scale leaves X and Y apart by a large fraction of it.
//
// Each variant runs in a fresh context and the comparisons are between runs, so X also runs
// twice: the runs must reproduce each other. The prompt is decoded without logits, so nothing
// has waited for the backend when llama_kv_cache_compact() reads the cache; without its own
// synchronization, an asynchronous backend hands it a partly written cache.
//
// usage: test-kv-compact-beta-units -m <model>

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "src/llama-context.h"
#include "src/llama-kv-cache.h"
#include "src/llama-kv-compact-utils.h"
#include "src/llama-kv-compacted-prefix.h"
#include "src/llama-model.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int   n_prompt         = 96;  // tokens decoded before compaction
constexpr int   live_suffix_pos0 = 64;  // positions [0, 64) are compacted ...
constexpr int   n_compacted      = 32;  // ... into 32 tokens (16 pairs)
constexpr int   n_continue       = 4;   // tokens decoded after compaction, logits compared at each
constexpr float beta_c           = 0.25f;

enum class variant { X, Y, W, Z };

const char * variant_name(variant v) {
    switch (v) {
        case variant::X: return "X";
        case variant::Y: return "Y";
        case variant::W: return "W";
        case variant::Z: return "Z";
    }
    return "?";
}

int fail(const std::string & message) {
    std::fprintf(stderr, "test-kv-compact-beta-units: %s\n", message.c_str());
    return 1;
}

std::vector<llama_token> build_prompt(llama_context * ctx, size_t n_tokens) {
    const std::string para =
        "The harbor master logged each arrival, the tonnage of the cargo, the weather at the breakwater, "
        "and the name of the pilot who brought the ship in. Clerks copied the entries into the ledger, "
        "and the ledger went to the customs house at the end of every week. ";

    std::string text;
    std::vector<llama_token> tokens;
    while (tokens.size() < n_tokens) {
        text += para;
        tokens = common_tokenize(ctx, text, true, false);
    }
    tokens.resize(n_tokens);
    return tokens;
}

bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens, int pos0, bool logits_last) {
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        common_batch_add(batch, tokens[i], pos0 + (int) i, {0}, logits_last && i + 1 == tokens.size());
    }
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return ok;
}

// ALiBi slope of query head h, as ggml_soft_max_ext applies it (1 without ALiBi)
float alibi_slope(float max_bias, uint32_t n_head, uint32_t h) {
    if (max_bias <= 0.0f) {
        return 1.0f;
    }
    const uint32_t n_head_log2 = 1u << (uint32_t) std::floor(std::log2((float) n_head));
    const float m0 = std::pow(2.0f, -(max_bias)        / n_head_log2);
    const float m1 = std::pow(2.0f, -(max_bias / 2.0f) / n_head_log2);
    return h < n_head_log2 ? std::pow(m0, (float) (h + 1)) : std::pow(m1, (float) (2*(h - n_head_log2) + 1));
}

// beta that makes one copy at position p_keep carry both copies (p_keep and p_drop) of head h:
// c + ln 2 without ALiBi, c + ln(1 + e^(m_h (p_drop - p_keep))) with it
float merged_beta(const llama_hparams & hparams, uint32_t n_head, uint32_t h, llama_pos p_keep, llama_pos p_drop) {
    const float d = hparams.use_alibi ? alibi_slope(hparams.f_max_alibi_bias, n_head, h) * float(p_drop - p_keep) : 0.0f;
    return beta_c + std::log1p(std::exp(d));
}

// rewrites the compacted prefix of seq 0 into the given variant
bool rewrite_prefix(llama_kv_cache * kv, const llama_hparams & hparams, variant v, std::string & err) {
    auto * store = kv->get_compacted_prefix();
    auto * state = store ? store->get_seq(0) : nullptr;
    if (state == nullptr || state->layers.empty()) {
        err = "no compacted prefix for seq 0";
        return false;
    }

    for (auto & layer : state->layers) {
        const uint32_t n = layer.n_compacted_tokens;
        if (n < 2) {
            err = "compacted prefix has fewer than 2 tokens in a layer";
            return false;
        }
        if (state->logical_positions.size() != n) {
            err = "compacted prefix has a different token count than its positions";
            return false;
        }
        const uint32_t n_head = hparams.n_head(layer.layout.layer_id);
        if (hparams.use_alibi && n_head != layer.layout.n_head_kv) {
            // beta is stored per KV head, the ALiBi slope is per query head
            err = "ALiBi with grouped KV heads is not covered by this test";
            return false;
        }
        const auto & pos = state->logical_positions;

        // [n_head_kv][n_tokens] rows, as llama_compacted_prefix_set_input_k/v read them
        const size_t k_row = ggml_row_size(layer.layout.type_k, layer.layout.n_embd_head_k);
        const size_t v_row = layer.layout.n_embd_head_v > 0 ? ggml_row_size(layer.layout.type_v, layer.layout.n_embd_head_v) : 0;

        if (layer.k_data.size() < size_t(layer.layout.n_head_kv) * n * k_row ||
            layer.v_data.size() < size_t(layer.layout.n_head_kv) * n * v_row ||
            layer.beta_data.size() < size_t(layer.layout.n_head_kv) * n) {
            err = "compacted prefix payload is smaller than its layout";
            return false;
        }

        for (uint32_t h = 0; h < layer.layout.n_head_kv; ++h) {
            float * beta = layer.beta_data.data() + size_t(h) * n;

            for (uint32_t j = 0; j + 1 < n; j += 2) {
                // second token of the pair: same key and value as the first
                std::memcpy(layer.k_data.data() + (size_t(h) * n + j + 1) * k_row,
                            layer.k_data.data() + (size_t(h) * n + j)     * k_row, k_row);
                if (v_row > 0) {
                    std::memcpy(layer.v_data.data() + (size_t(h) * n + j + 1) * v_row,
                                layer.v_data.data() + (size_t(h) * n + j)     * v_row, v_row);
                }

                switch (v) {
                    case variant::X: beta[j] = beta_c;                                         beta[j + 1] = beta_c;                                         break;
                    case variant::Y: beta[j] = merged_beta(hparams, n_head, h, pos[j], pos[j + 1]); beta[j + 1] = -INFINITY;                                      break;
                    case variant::W: beta[j] = -INFINITY;                                      beta[j + 1] = merged_beta(hparams, n_head, h, pos[j + 1], pos[j]); break;
                    case variant::Z: beta[j] = beta_c + 1.0f;                                  beta[j + 1] = beta_c + 1.0f;                                  break;
                }
            }
            if (n % 2 == 1) {
                // an unpaired last token has the same beta in X, Y and W
                beta[n - 1] = v == variant::Z ? beta_c + 1.0f : beta_c;
            }
        }

        layer.update_zero_beta_cache();
    }

    store->data_changed(0);

    if (state->is_zero_beta()) {
        err = "rewritten prefix still reports zero beta";
        return false;
    }
    return true;
}

// one fresh context per variant, so no compacted-prefix staging cache carries over
int run_variant(llama_model * model, const common_params & params, variant v, std::vector<float> & out) {
    llama_context_params cparams = common_context_params_to_llama(params);
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        return fail("failed to create context");
    }

    int rc = 0;
    auto * kv = llama_kv_compact_get_cache(ctx->get_memory());
    const std::vector<llama_token> tokens = build_prompt(ctx, n_prompt + n_continue);
    const std::vector<llama_token> prompt(tokens.begin(), tokens.begin() + n_prompt);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::string err;

    llama_compact_params cp = llama_compact_default_params();
    cp.method             = LLAMA_COMPACT_METHOD_SELECT;
    cp.target_tokens      = n_compacted;
    cp.live_suffix_tokens = n_prompt - live_suffix_pos0;
    cp.p0                 = 0;
    cp.reclaim            = true;

    if (kv == nullptr) {
        rc = fail("test requires a llama_kv_cache memory backend");
    } else if (!decode_tokens(ctx, prompt, 0, false)) {
        rc = fail("failed to decode the prompt");
    } else if (llama_kv_cache_compact(ctx, 0, cp) != n_compacted) {
        rc = fail("failed to compact the prompt prefix");
    } else if (!rewrite_prefix(kv, model->hparams, v, err)) {
        // no decode has run since the compaction, so the first graph reads the rewritten prefix
        rc = fail(std::string("variant ") + variant_name(v) + ": " + err);
    } else {
        for (int i = 0; i < n_continue; ++i) {
            if (!decode_tokens(ctx, { tokens[n_prompt + i] }, n_prompt + i, true)) {
                rc = fail("failed to decode a continuation token");
                break;
            }
            const float * logits = llama_get_logits_ith(ctx, -1);
            out.insert(out.end(), logits, logits + n_vocab);
        }
    }

    llama_free(ctx);
    return rc;
}

// infinite when any element differs by a non-finite amount (std::max would drop a NaN)
float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float di = std::fabs(a[i] - b[i]);
        if (!std::isfinite(di)) {
            return INFINITY;
        }
        d = std::max(d, di);
    }
    return d;
}

bool all_finite(const std::vector<float> & a) {
    for (float x : a) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

float max_abs(const std::vector<float> & a) {
    float m = 0.0f;
    for (float x : a) {
        m = std::max(m, std::fabs(x));
    }
    return m;
}

} // namespace

int main(int argc, char ** argv) {
    common_params params;
    params.kv_unified      = true;
    params.n_parallel      = 1;
    params.n_ctx           = 512;
    // non-zero beta runs on the non-flash path; pin it so every variant takes the same path
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    common_init();

    common_init_result_ptr llama_init = common_init_from_params(params);
    llama_model * model = llama_init->model();
    if (model == nullptr) {
        return fail("failed to load the model");
    }

    std::vector<float> lx, lx2, ly, lw, lz;
    if (run_variant(model, params, variant::X, lx)  != 0 ||
        run_variant(model, params, variant::X, lx2) != 0 ||
        run_variant(model, params, variant::Y, ly)  != 0 ||
        run_variant(model, params, variant::W, lw)  != 0 ||
        run_variant(model, params, variant::Z, lz)  != 0) {
        return 1;
    }
    if (lx.empty() || lx.size() != lx2.size() || lx.size() != ly.size() || lx.size() != lw.size() || lx.size() != lz.size()) {
        return fail("variants produced different logit counts");
    }

    int rc = 0;
    const std::pair<const char *, const std::vector<float> *> runs[] = {
        { "X", &lx }, { "X2", &lx2 }, { "Y", &ly }, { "W", &lw }, { "Z", &lz },
    };
    for (const auto & [name, l] : runs) {
        if (!all_finite(*l)) {
            std::fprintf(stderr, "FAIL: variant %s produced non-finite logits\n", name);
            rc = 1;
        }
    }

    const float scale = std::max(1.0f, max_abs(lx));
    const float d_xx  = max_abs_diff(lx, lx2) / scale;
    const float d_xy  = max_abs_diff(lx, ly)  / scale;
    const float d_xw  = max_abs_diff(lx, lw)  / scale;
    const float d_xz  = max_abs_diff(lx, lz)  / scale;

    std::printf("max |logit| = %.4f\n", scale);
    std::printf("X vs X (same variant, fresh context):       relative max diff = %.3e (must be <= 1e-6)\n", d_xx);
    std::printf("X vs Z (every beta raised by 1):            relative max diff = %.3e (must be >= 1e-5)\n", d_xz);
    std::printf("X vs Y (beta c twice vs c + ln 2 and -inf): relative max diff = %.3e (must be <= 1%% of X vs Z)\n", d_xy);
    std::printf("X vs W (as Y, -inf copy first):             relative max diff = %.3e (must be <= 1%% of X vs Z)\n", d_xw);

    // the identities compare separate runs, which only means something if a run reproduces itself
    if (!(d_xx <= 1e-6f)) {
        std::fprintf(stderr, "FAIL: the same variant gives different logits in a fresh context\n");
        rc = 1;
    }
    // a beta applied before the scale leaves X and Y apart by ~60% of X vs Z (stories15M: 7.2e-2
    // against 1.6e-1); after the scale they agree to backend rounding (2.3e-5 on Metal)
    if (!(d_xy <= 0.01f * d_xz)) {
        std::fprintf(stderr, "FAIL: beta is not applied after the softmax scale (X and Y differ)\n");
        rc = 1;
    }
    if (!(d_xw <= 0.01f * d_xz)) {
        std::fprintf(stderr, "FAIL: a leading -inf beta changes the result (X and W differ)\n");
        rc = 1;
    }
    if (!(d_xz >= 1e-5f)) {
        std::fprintf(stderr, "FAIL: beta has no effect on the logits (X and Z agree)\n");
        rc = 1;
    }

    std::printf("%s\n", rc == 0 ? "OK" : "FAIL");
    return rc;
}
