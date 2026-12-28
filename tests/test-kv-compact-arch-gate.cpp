// Compaction support gate on generated models: architectures whose graph reads state that a
// compacted prefix cannot provide must be refused, both by the gate and by the public API.
//
// usage: test-kv-compact-arch-gate <qwen4exp model> <qwen35 model> <deepseek2 model> <inkling2 model> <qwen4exp QSA only> <qwen4exp dense only> <lfm2 SWA> <llama model>
//
// also checks caches the compacted prefix cannot serve: scaled FP8 K/V, K-only (MLA) caches, models whose attention
// bias depends on the query-key distance, a cache that split mode tensor spreads over several devices (also when a state
// with a compacted prefix is restored into it), and one that reads the cells of another context
//
// nemochonk cannot be saved to a file (llama_arch_supports_save), so its model is built in memory

#include "common.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "src/llama-context.h"
#include "src/llama-kv-cache.h"
#include "src/llama-kv-compact-utils.h"
#include "src/llama-model.h"

#include <cstdio>
#include <string>
#include <vector>

// takes ownership of model
static int check_loaded_model(llama_model * model, const char * path, bool expect_supported,
                              const std::string & expect_reason, ggml_type type_kv) {
    if (model == nullptr) {
        fprintf(stderr, "%s: failed to load model\n", path);
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 256;
    cparams.n_batch   = 64;
    cparams.n_ubatch  = 64;
    cparams.n_seq_max = 1;
    cparams.type_k    = type_kv;
    cparams.type_v    = type_kv;
    if (type_kv != GGML_TYPE_F16) {
        // quantized and scaled V caches need flash attention
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "%s: failed to create context\n", path);
        llama_model_free(model);
        return 1;
    }

    int rc = 0;

    const llama_kv_cache * kv = llama_kv_compact_get_cache(ctx->get_memory());
    if (kv == nullptr) {
        fprintf(stderr, "%s: no llama_kv_cache in this memory layout\n", path);
        rc = 1;
    } else {
        const bool        supported = kv->supports_compaction();
        const std::string reason    = kv->compaction_unsupported_reason();

        printf("%s: supports_compaction=%d reason='%s'\n", path, supported ? 1 : 0, reason.c_str());

        if (supported != expect_supported) {
            fprintf(stderr, "%s: expected supports_compaction=%d\n", path, expect_supported ? 1 : 0);
            rc = 1;
        }
        if (reason != expect_reason) {
            fprintf(stderr, "%s: expected reason '%s'\n", path, expect_reason.c_str());
            rc = 1;
        }
        // the reason must name the blocker whenever the gate refuses
        if (!supported && reason.empty()) {
            fprintf(stderr, "%s: refused without a reason\n", path);
            rc = 1;
        }
        if (!expect_supported && llama_kv_cache_compact(ctx, 0, llama_compact_default_params()) != -1) {
            fprintf(stderr, "%s: llama_kv_cache_compact() did not refuse\n", path);
            rc = 1;
        }
    }

    llama_free(ctx);
    llama_model_free(model);

    return rc;
}

static int check_model(const char * path, bool expect_supported, const std::string & expect_reason,
                       ggml_type type_kv = GGML_TYPE_F16) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0; // only the cache configuration is checked

    return check_loaded_model(llama_model_load_from_file(path, mparams), path, expect_supported, expect_reason, type_kv);
}

static int check_split_tensor(const char * path, std::vector<ggml_backend_dev_t> devices) {
    const size_t n_devices = devices.size();
    devices.push_back(nullptr);

    llama_model_params mparams = llama_model_default_params();
    mparams.devices    = devices.data();
    mparams.split_mode = LLAMA_SPLIT_MODE_TENSOR;

    const std::string name = std::string(path) + " on " + std::to_string(n_devices) + " GPUs";

    return check_loaded_model(llama_model_load_from_file(path, mparams), name.c_str(), n_devices == 1,
            n_devices == 1 ? "" : "tensor_split", GGML_TYPE_F16);
}

// the draft context of a gemma4 target (gemma4-assistant) has such a cache
static int check_shared_cells(const char * path) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 256;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_model_ptr   model(llama_model_load_from_file(path, mparams));
    llama_context_ptr ctx(model ? llama_init_from_model(model.get(), cparams) : nullptr);
    if (!ctx) {
        fprintf(stderr, "%s: failed to create a context\n", path);
        return 1;
    }

    llama_kv_cache * kv = llama_kv_compact_get_cache(ctx->get_memory());
    const llama_kv_cache shared(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans =*/ false,
            /*offload =*/ false, /*unified =*/ true, kv->get_size(), 1, 0, LLAMA_SWA_TYPE_NONE,
            /*mem_other =*/ kv, nullptr, nullptr, [](int32_t il) { return il; });

    const std::string reason = shared.compaction_unsupported_reason();
    printf("%s, shared cells: supports_compaction=%d reason='%s'\n", path, shared.supports_compaction() ? 1 : 0, reason.c_str());
    if (!kv->supports_compaction() || shared.supports_compaction() || reason != "shared_cells") {
        fprintf(stderr, "%s: only the cache that owns the cells can be compacted\n", path);
        return 1;
    }
    return 0;
}

// A state with a compacted prefix must not load where that prefix cannot run: the cells that it replaces are not in the
// state, so the sequence would lose that context without a message
static int check_restore(const char * path, std::vector<ggml_backend_dev_t> devices) {
    devices.push_back(nullptr);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model_params mparams_split = llama_model_default_params();
    mparams_split.devices    = devices.data();
    mparams_split.split_mode = LLAMA_SPLIT_MODE_TENSOR;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 256;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_model_ptr   model(llama_model_load_from_file(path, mparams));
    llama_model_ptr   model_split(llama_model_load_from_file(path, mparams_split));
    llama_context_ptr ctx(model ? llama_init_from_model(model.get(), cparams) : nullptr);
    llama_context_ptr ctx_split(model_split ? llama_init_from_model(model_split.get(), cparams) : nullptr);
    if (!ctx || !ctx_split) {
        fprintf(stderr, "%s: failed to create the contexts\n", path);
        return 1;
    }

    // a sequence without a compacted prefix, the same one with it, and the whole context with it
    std::vector<uint8_t> states[3];

    common_batch batch(ctx.get());
    for (int i = 0; i < 64; ++i) {
        batch.add(5 + i, i, 0, false);
    }
    llama_compact_params params = llama_compact_default_params();
    params.target_tokens      = 16;
    params.live_suffix_tokens = 16;

    bool ok = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    for (int i = 0; ok && i < 2; ++i) {
        ok = i == 0 || llama_kv_cache_compact(ctx.get(), 0, params) == 16;
        states[i].resize(llama_state_seq_get_size(ctx.get(), 0));
        ok = ok && llama_state_seq_get_data(ctx.get(), states[i].data(), states[i].size(), 0) == states[i].size();
    }
    states[2].resize(llama_state_get_size(ctx.get()));
    ok = ok && llama_state_get_data(ctx.get(), states[2].data(), states[2].size()) == states[2].size();
    if (!ok) {
        fprintf(stderr, "%s: failed to save the states\n", path);
        return 1;
    }

    int rc = 0;

    llama_memory_t mem = llama_get_memory(ctx_split.get());
    for (int i = 1; i < 3; ++i) {
        const size_t    n_full   = llama_state_seq_set_data(ctx_split.get(), states[0].data(), states[0].size(), 0);
        const llama_pos pos_full = llama_memory_seq_pos_max(mem, 0);
        const size_t    n_read   = i == 1 ? llama_state_seq_set_data(ctx_split.get(), states[i].data(), states[i].size(), 0)
                                          : llama_state_set_data    (ctx_split.get(), states[i].data(), states[i].size());
        const llama_pos pos_max  = llama_memory_seq_pos_max(mem, 0);

        printf("%s, %s state from one device into split mode tensor: read %zu of %zu bytes, with a compacted prefix %zu of %zu\n",
                path, i == 1 ? "sequence" : "context", n_full, states[0].size(), n_read, states[i].size());
        // a refused state leaves nothing behind, also not what the sequence held before
        if (n_full != states[0].size() || pos_full != 63 || n_read != 0 || pos_max != -1) {
            fprintf(stderr, "%s: only the state without a compacted prefix can be restored (last position %d, then %d)\n",
                    path, pos_full, pos_max);
            rc = 1;
        }
    }

    return rc;
}

// one recurrent layer and one attention layer whose indexer picks 8 cells per query
static llama_model * make_nemochonk() {
    gguf_context * meta = gguf_init_empty();

    auto key = [](const char * name) { return std::string("nemochonk.") + name; };
    auto u32 = [&](const char * name, uint32_t value) { gguf_set_val_u32(meta, key(name).c_str(), value); };
    auto f32 = [&](const char * name, float    value) { gguf_set_val_f32(meta, key(name).c_str(), value); };
    auto arr = [&](const char * name, const std::vector<uint32_t> & value) {
        gguf_set_arr_data(meta, key(name).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
    };

    gguf_set_val_str(meta, "general.architecture", "nemochonk");
    gguf_set_val_str(meta, "tokenizer.ggml.model", "no_vocab");

    u32("vocab_size",       128);
    u32("context_length",   256);
    u32("embedding_length", 256);
    u32("block_count",      2);
    arr("feed_forward_length",        { 384, 0 });
    arr("expert_feed_forward_length", { 0, 384 });

    u32("attention.head_count", 2);
    arr("attention.head_count_kv", { 0, 1 });
    f32("attention.layer_norm_epsilon",     1e-5f);
    f32("attention.layer_norm_rms_epsilon", 1e-5f);
    u32("attention.indexer.head_count", 64);
    u32("attention.indexer.key_length", 128);
    u32("attention.indexer.top_k",      8);

    u32("ssm.conv_kernel",    4);
    u32("ssm.inner_size",     128);
    u32("ssm.state_size",     128);
    u32("ssm.time_step_rank", 2);
    u32("ssm.group_count",    2);

    u32("hyper_connection.count", 3);
    u32("moe_latent_size",        128);
    u32("expert_count",           2);
    u32("expert_used_count",      2);
    u32("expert_shared_count",    1);
    u32("expert_gating_func",     2);
    f32("expert_weights_scale",   1.0f);
    gguf_set_val_bool(meta, key("expert_weights_norm").c_str(), true);
    gguf_set_val_str (meta, key("router_bias_space").c_str(), "logit");

    // nothing is decoded, so the weights do not matter
    auto set_zero = [](ggml_tensor * tensor, void *) {
        const std::vector<uint8_t> zeros(ggml_nbytes(tensor));
        ggml_backend_tensor_set(tensor, zeros.data(), 0, zeros.size());
    };

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model * model = llama_model_init_from_user(meta, set_zero, nullptr, mparams);
    gguf_free(meta);

    return model;
}

int main(int argc, char ** argv) {
    if (argc < 9) {
        fprintf(stderr, "usage: %s <qwen4exp model> <qwen35 model> <deepseek2 model> <inkling2 model> <qwen4exp QSA only> <qwen4exp dense only> <lfm2 SWA> <llama model>\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    int rc = 0;

    // qwen4exp: n-gram input embeddings read the preceding tokens from the KV cells
    rc |= check_model(argv[1], false, "ngram_token_history");

    // qwen35: hybrid attention + recurrent layers, supported (control)
    rc |= check_model(argv[2], true, "");

    // the same model with a scaled FP8 KV cache: K/s and V/s are stored, which the solver does not undo
    rc |= check_model(argv[2], false, "scaled_kv_type", GGML_TYPE_F8_E4M3);

    // deepseek2 (MLA): the cache has no V, and the K-only attention path has no compacted-prefix input
    rc |= check_model(argv[3], false, "k_only_cache");

    // inkling2: no RoPE, a relative-position bias carries the positions, and a compacted key has none
    rc |= check_model(argv[4], false, "relative_position_bias");

    // without PLE: the indexer cache has a row per attention cell, also if no layer uses the indexer
    rc |= check_model(argv[5], false, "qsa_attention");
    rc |= check_model(argv[6], false, "qsa_attention");

    // nemochonk: an indexer picks the cells of every attention layer
    rc |= check_loaded_model(make_nemochonk(), "nemochonk (in memory)", false, "qsa_attention", GGML_TYPE_F16);

    // All attention layers use SWA, leaving the base KV cache empty.
    rc |= check_model(argv[7], false, "no_attention_layers");

    rc |= check_shared_cells(argv[8]);

    // split mode tensor spreads the KV cells over the devices, with one device it changes nothing
    std::vector<ggml_backend_dev_t> devices;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            devices.push_back(dev);
        }
    }
    for (const size_t n_devices : { size_t(1), size_t(2) }) {
        if (devices.size() < n_devices) {
            printf("SKIP: split mode tensor on %zu GPUs, found %zu\n", n_devices, devices.size());
            continue;
        }
        rc |= check_split_tensor(argv[8], { devices.begin(), devices.begin() + n_devices });
        if (n_devices == 2) {
            rc |= check_restore(argv[8], { devices.begin(), devices.begin() + n_devices });
        }
    }

    llama_backend_free();

    printf("%s\n", rc == 0 ? "OK" : "FAIL");

    return rc;
}
