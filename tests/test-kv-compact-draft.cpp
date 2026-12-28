// Compaction of a target whose KV cells a draft context reads.
//
// The attention layers of gemma4-assistant have no K and V of their own, they read the cells of the last layers of the target.
// This test checks, with and without shared compute buffers and flash attention, that
//   1. a compaction of the target waits for a draft that still computes: a reclaim moves the cells that the draft reads;
//   2. after it the draft sees the cells that are left, as if the others had been removed;
//   3. the target decodes as it does without a draft;
//   4. a compaction of the draft is refused, because it would free the cells of the target.
//
// test-llama-archs does not generate a draft model, because it needs a target. So the test makes one that fits the target.
//
// usage: test-kv-compact-draft <gemma4 model>

#include "common.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "src/llama-context.h"
#include "src/llama-ext.h"
#include "src/llama-kv-cache.h"
#include "src/llama-kv-compact-utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int n_prompt  = 480; // tokens of the target
constexpr int n_draft   = 64;  // tokens of the draft in one batch, enough to keep a GPU busy while the compaction starts
constexpr int n_swa     = 80;  // the sliding window of the target. The draft has no cells of its own, so a token that is a window
                               // away from the last cell sees nothing, and gets NaN without flash attention
constexpr int n_target  = 100; // the compaction keeps this many tokens ...
constexpr int n_suffix  = 100; // ... and this many live ones, more than the window
constexpr int n_shift   = 8;
constexpr int n_repeats = 5;

int n_failed = 0;

void check(bool cond, const std::string & msg) {
    std::printf("  %s: %s\n", cond ? "PASS" : "FAIL", msg.c_str());
    n_failed += cond ? 0 : 1;
}

void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// a draft model for the generated gemma4 models, with random weights
llama_model_ptr make_draft_model(const llama_model * target, bool vocab_only) {
    constexpr int64_t n_layer     = 4;
    constexpr int64_t n_embd      = 128;
    constexpr int64_t n_ff        = 192;
    constexpr int64_t n_embd_head = 64; // like the target
    const     int64_t n_head      = llama_model_n_head(target);
    const     int64_t n_embd_out  = llama_model_n_embd(target);
    const     int64_t n_vocab     = llama_vocab_n_tokens(llama_model_get_vocab(target));

    gguf_context_ptr meta(gguf_init_empty());

    auto key = [](const char * name) { return std::string("gemma4-assistant.") + name; };
    auto u32 = [&](const char * name, uint32_t value) { gguf_set_val_u32(meta.get(), key(name).c_str(), value); };
    auto f32 = [&](const char * name, float    value) { gguf_set_val_f32(meta.get(), key(name).c_str(), value); };

    gguf_set_val_str(meta.get(), "general.architecture", "gemma4-assistant");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "no_vocab");

    u32("vocab_size",                       n_vocab);
    u32("context_length",                   llama_model_n_ctx_train(target));
    u32("embedding_length",                 n_embd);
    u32("embedding_length_out",             n_embd_out);
    u32("feed_forward_length",              n_ff);
    u32("block_count",                      n_layer);
    u32("nextn_predict_layers",             n_layer);
    u32("attention.head_count",             n_head);
    u32("attention.head_count_kv",          llama_model_n_head_kv(target));
    u32("attention.key_length",             n_embd_head);
    u32("attention.key_length_swa",         n_embd_head);
    u32("attention.value_length",           n_embd_head);
    u32("attention.value_length_swa",       n_embd_head);
    u32("attention.sliding_window",         llama_model_n_swa(target));
    u32("rope.dimension_count",             n_embd_head);
    u32("rope.dimension_count_swa",         n_embd_head);
    f32("rope.freq_base_swa",               10000.0f);
    f32("attention.layer_norm_rms_epsilon", 1e-5f);
    const bool is_swa[n_layer] = { true, true, true, false };
    gguf_set_arr_data(meta.get(), key("attention.sliding_window_pattern").c_str(), GGUF_TYPE_BOOL, is_swa, n_layer);

    ggml_context_ptr ctx(ggml_init({ /*.mem_size =*/ 8*1024*1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false }));

    std::mt19937 rng(1);
    std::normal_distribution<float> normal(0.0f, 0.1f);

    auto add = [&](const std::string & name, std::initializer_list<int64_t> ne, bool ones = false) {
        ggml_tensor * tensor = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, (int) ne.size(), ne.begin());
        ggml_set_name(tensor, name.c_str());
        for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
            ggml_get_data_f32(tensor)[i] = ones ? 1.0f : normal(rng);
        }
        gguf_add_tensor(meta.get(), tensor);
    };

    add("token_embd.weight",            { n_embd, n_vocab });
    add("output_norm.weight",           { n_embd });
    add("nextn.pre_projection.weight",  { 2*n_embd_out, n_embd });
    add("nextn.post_projection.weight", { n_embd, n_embd_out });
    add("rope_freqs.weight",            { n_embd_head/2 }, true);
    for (int il = 0; il < n_layer; ++il) {
        const std::string blk = "blk." + std::to_string(il) + ".";
        add(blk + "attn_norm.weight",           { n_embd });
        add(blk + "attn_q.weight",              { n_embd, n_embd_head*n_head });
        add(blk + "attn_q_norm.weight",         { n_embd_head });
        add(blk + "attn_output.weight",         { n_embd_head*n_head, n_embd });
        add(blk + "post_attention_norm.weight", { n_embd });
        add(blk + "layer_output_scale.weight",  { 1 }, true);
        add(blk + "ffn_norm.weight",            { n_embd });
        add(blk + "ffn_gate.weight",            { n_embd, n_ff });
        add(blk + "ffn_up.weight",              { n_embd, n_ff });
        add(blk + "ffn_down.weight",            { n_ff, n_embd });
        add(blk + "post_ffw_norm.weight",       { n_embd });
    }

    FILE * file = std::tmpfile();
#ifdef _WIN32
    if (file == nullptr) {
        std::printf("skipped: failed to create a temporary file, this needs elevated privileges on Windows\n");
        std::exit(0);
    }
#else
    GGML_ASSERT(file != nullptr);
#endif
    GGML_ASSERT(gguf_write_to_file_ptr(meta.get(), file, /*only_meta =*/ false));
    std::rewind(file);
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = vocab_only;
    llama_model_ptr model(llama_model_load_from_file_ptr(file, mparams));
    std::fclose(file);
    return model;
}

enum class change {
    NONE,
    COMPACT,         // compact the target while the draft computes
    COMPACT_WAIT,    // the same, but wait for the draft first
    REMOVE,          // remove the range from the cache instead
};

struct result {
    std::vector<float> draft_busy; // logits of the draft that computes during the change
    std::vector<float> draft;      // of its next decode
    std::vector<float> target;     // of the next decode of the target
};

class test {
public:
    test(const llama_model * target, const llama_model * draft, bool flash) :
            n_vocab(llama_vocab_n_tokens(llama_model_get_vocab(target))), state(llama_model_n_embd(target), 0.01f) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx      = 1024;
        cparams.n_batch    = 512;
        cparams.n_ubatch   = 512;
        cparams.n_seq_max  = 1;
        cparams.kv_unified = true;
        cparams.n_threads       = 2;
        cparams.n_threads_batch = 2;
        cparams.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx_tgt.reset(llama_init_from_model(const_cast<llama_model *>(target), cparams));
        GGML_ASSERT(ctx_tgt);

        if (draft != nullptr) {
            cparams.ctx_other = ctx_tgt.get();
            cparams.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
            ctx_dft.reset(llama_init_from_model(const_cast<llama_model *>(draft), cparams));
            GGML_ASSERT(ctx_dft);
            llama_set_embeddings_nextn(ctx_dft.get(), true, true);
        }
        llama_set_embeddings_nextn(ctx_tgt.get(), true, true);
    }

    ~test() {
        ctx_dft.reset(); // before its target
    }

    void decode(llama_context * ctx, llama_pos pos0, int n) {
        common_batch batch(ctx);
        for (int i = 0; i < n; ++i) {
            const int idx = batch.add(5 + ((pos0 + i)*7) % (n_vocab - 5), pos0 + i, 0, i == n - 1);
            if (ctx == ctx_dft.get()) {
                batch.set_embd_state(idx, { state.data(), 1, state.size() });
            }
        }
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    }

    std::vector<float> logits(llama_context * ctx, int n) const {
        const float * l = llama_get_logits_ith(ctx, n - 1);
        return { l, l + n_vocab };
    }

    result run(change c, bool shift) {
        result res;

        decode(ctx_tgt.get(), 0, n_prompt);
        llama_synchronize(ctx_tgt.get());

        llama_pos n_past = n_prompt;
        if (shift) {
            llama_memory_seq_rm (llama_get_memory(ctx_tgt.get()), 0, 0, n_shift);
            llama_memory_seq_add(llama_get_memory(ctx_tgt.get()), 0, n_shift, -1, -n_shift);
            n_past -= n_shift;
        }

        // this returns while the backend still computes
        if (ctx_dft) {
            decode(ctx_dft.get(), n_past, n_draft);
        }
        if (c == change::COMPACT_WAIT || c == change::REMOVE) {
            llama_synchronize(ctx_dft.get());
        }
        if (c == change::COMPACT || c == change::COMPACT_WAIT) {
            llama_compact_params params = llama_compact_default_params();
            params.target_tokens      = n_target;
            params.live_suffix_tokens = n_suffix;
            GGML_ASSERT(llama_kv_cache_compact(ctx_tgt.get(), 0, params) == n_target);
        }
        if (c == change::REMOVE) {
            ctx_tgt->memory_update(false); // the K-shift, which a compaction runs too
            llama_synchronize(ctx_tgt.get());
            llama_kv_compact_get_cache(ctx_tgt->get_memory())->seq_rm(0, 0, n_past - n_suffix);
        }

        if (ctx_dft) {
            res.draft_busy = logits(ctx_dft.get(), n_draft);
            decode(ctx_dft.get(), n_past, 3);
            res.draft = logits(ctx_dft.get(), 3);
        }
        decode(ctx_tgt.get(), n_past, 3);
        res.target = logits(ctx_tgt.get(), 3);
        return res;
    }

    llama_context_ptr ctx_tgt;
    llama_context_ptr ctx_dft;

private:
    const int          n_vocab;
    std::vector<float> state; // the hidden state of the target that the draft gets
};

// largest difference, relative to the largest logit
double diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.empty() || a.size() != b.size()) {
        return INFINITY;
    }
    double d = 0.0, scale = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return INFINITY;
        }
        d     = std::max(d,     std::fabs((double) a[i] - b[i]));
        scale = std::max(scale, std::fabs((double) b[i]));
    }
    return scale > 0.0 ? d/scale : INFINITY;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <gemma4 model>\n", argv[0]);
        return 1;
    }

    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR && level != GGML_LOG_LEVEL_CONT) {
            std::fputs(text, stderr);
        }
    }, nullptr);

    llama_model_kv_override overrides[2] = {};
    overrides[0].tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
    overrides[0].val_i64 = n_swa;
    std::snprintf(overrides[0].key, sizeof(overrides[0].key), "gemma4.attention.sliding_window");
    llama_model_params mparams = llama_model_default_params();
    mparams.kv_overrides = overrides;

    llama_model_ptr target(llama_model_load_from_file(argv[1], mparams));
    llama_model_ptr draft(target ? make_draft_model(target.get(), /*vocab_only =*/ false) : nullptr);
    llama_model_ptr vocab(target ? make_draft_model(target.get(), /*vocab_only =*/ true)  : nullptr);
    if (!draft || !vocab) {
        std::fprintf(stderr, "failed to load the models\n");
        return 1;
    }
    GGML_ASSERT(llama_model_n_swa(target.get()) == n_swa);

    for (const int variant : { 0, 1, 2, 3 }) {
        const bool shared = variant < 2;
        const bool flash  = variant % 2 == 0;
        set_env("LLAMA_SHARE_COMPUTE_BUFFERS", shared ? "1" : "0");

        for (const bool shift : { false, true }) {
            std::printf("%s compute buffers%s%s\n", shared ? "shared" : "own", flash ? "" : ", no flash attention", shift ? ", with a pending K-shift" : "");

            auto run = [&](change c) { return test(target.get(), draft.get(), flash).run(c, shift); };

            const result ref    = run(change::COMPACT_WAIT);
            const result none   = run(change::NONE);
            const result remove = run(change::REMOVE);
            const result alone  = test(target.get(), nullptr, flash).run(change::COMPACT, shift);

            double d_busy = 0.0, d_draft = 0.0, d_target = 0.0;
            for (int i = 0; i < n_repeats; ++i) {
                const result res = run(change::COMPACT);
                d_busy   = std::max(d_busy,   diff(res.draft_busy, ref.draft_busy));
                d_draft  = std::max(d_draft,  diff(res.draft,      ref.draft));
                d_target = std::max(d_target, diff(res.target,     ref.target));
            }
            auto num = [](double x) { char buf[32]; std::snprintf(buf, sizeof(buf), "%.1e", x); return std::string(buf); };

            check(d_busy   < 1e-6, "a draft that computes when the compaction starts is not disturbed (" + num(d_busy) + ")");
            check(d_draft  < 1e-6, "neither is its next decode (" + num(d_draft) + ")");
            check(d_target < 1e-6, "nor the target (" + num(d_target) + ")");

            const double d_remove = diff(ref.draft, remove.draft);
            const double d_none   = diff(ref.draft, none.draft);
            check(d_remove < 1e-5 && d_none > 10*d_remove, "the draft sees the cells that are left (" + num(d_remove) + ", without a compaction " + num(d_none) + ")");

            const double d_alone = diff(ref.target, alone.target);
            check(d_alone < 1e-6, "the target decodes as it does without a draft (" + num(d_alone) + ")");
        }

        test t(target.get(), draft.get(), flash);
        t.decode(t.ctx_tgt.get(), 0, n_prompt);
        const llama_kv_cache * kv = llama_kv_compact_get_cache(t.ctx_dft->get_memory());
        std::vector<llama_pos> cells;
        llama_kv_compact_get_cache(t.ctx_tgt->get_memory())->compacted_prefix_seq_positions(0, 0, -1, cells);
        llama_compact_params params = llama_compact_default_params();
        const int32_t n = llama_kv_cache_compact(t.ctx_dft.get(), 0, params);
        std::vector<llama_pos> cells_after;
        llama_kv_compact_get_cache(t.ctx_tgt->get_memory())->compacted_prefix_seq_positions(0, 0, -1, cells_after);
        check(n == -1 && kv->compaction_unsupported_reason() == "shared_cells" && cells.size() == n_prompt && cells == cells_after,
              "a compaction of the draft is refused and frees nothing");

        // the target must not wait for a draft that is gone, or for one that cannot compute
        t.ctx_dft.reset();
        llama_context_params cparams = llama_context_default_params();
        cparams.ctx_other = t.ctx_tgt.get();
        llama_context_ptr ctx_vocab(llama_init_from_model(vocab.get(), cparams));
        params.target_tokens = n_target;
        check(ctx_vocab && llama_kv_cache_compact(t.ctx_tgt.get(), 0, params) == n_target,
              "the target can be compacted after the draft is freed, and with a draft that has only the vocabulary");
    }

    llama_backend_free();

    std::printf("%s\n", n_failed == 0 ? "PASSED" : "FAILED");
    return n_failed == 0 ? 0 : 1;
}
