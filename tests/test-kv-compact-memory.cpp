// The memory of compacted tokens.
//
// Their K, V and weights are in the memory of the device next to the cells, and the graphs with them are larger than the ones
// without: they stand in front of the cells, and weights need attention without flash attention. A compaction frees the cells that
// it replaces, so a decode that finds out that there is no memory comes too late. This test checks for each kind of attention input
// that
//   1. a compaction allocates all of this memory, and no decode after it allocates anything or needs another plan for its graph,
//      whatever is in it, also after a K-shift and for a copy of the sequence, which shares the memory. In a plan of its own, the
//      graph of a few tokens can need more memory than the one of a whole ubatch, so all sizes take turns with and without
//      compacted tokens. The memory of the compacted tokens is free again when they are gone;
//   2. a compaction without enough memory fails, and leaves the sequence as it was;
//   3. so does the load of a state, which leaves the other sequences as they were;
//   4. a decode or encode without enough memory returns an error and changes nothing, and works as soon as there is enough;
//   5. after each of these failures, all memory that was lost comes back at once, and not in a later decode. So it does after a decode
//      or a reservation that failed because its graph is larger than the reserved ones;
//   6. the weights take one row for each layer, and not one for each token of a ubatch;
//   7. a compaction without enough memory of the host fails too, with every method: it throws nothing, and the sequences go on.
//
// For 2 to 4, a device with memory of its own runs the same thing again and again, and each time another allocation fails: only that
// one, or all from that one on. For 1, it also runs with buffers of a limited size, and with some layers of the model on the CPU. For 7,
// some of the calls of operator new fail.
//
// Without a model, it checks the MoE cache, which keeps experts in the part of the compute buffer that only large ubatches use: small
// ubatches with compacted tokens need more of it than the ones without.
//
// With --random, it decodes random ubatches in as many random contexts for each model, on the default device, on the test device and
// with a part of the model on the CPU, some of them with samplers on the device, with the few outputs of the server, or with what a
// draft model reads. The logits must be the ones of a context that has the kept tokens in cells. A failure prints the seed of its
// context, which gives the same one again as the first of a run, on every platform. On a GPU, a model with experts can fail without a
// defect: the two contexts split a batch differently, and rounding decides between two experts that are equally good (clover_moe-moe
// with seed 91018: their scores are 1e-5 apart). Then the logits of a single output differ, and the ones after it do not.
//
// usage: test-kv-compact-memory [<model>...]
//        test-kv-compact-memory --random <contexts> <first seed> <model>...

#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "llama-cpp.h"
#include "llama.h"
#include "src/llama-context.h"
#include "src/llama-ext.h"
#include "src/llama-kv-cache.h"
#include "src/llama-kv-compact-on-policy.h"
#include "src/llama-kv-compact-prefill-q.h"
#include "src/llama-kv-compact-self-study.h"
#include "src/llama-kv-compact-utils.h"
#include "src/llama-model.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <new>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// The memory of the host, in this thread. The libraries call these functions too, but the DLLs of Windows do not
struct new_failure {
    int    i     = 0; // this call fails, 0: none. The other fields say which calls count
    size_t n_min = 0; // bytes
    int    step  = 0; // of the compaction, 0: all

    enum { ALWAYS, WITH_CALLBACK, AFTER_CALLBACK } when = ALWAYS; // while the context has an eval callback, or when it is gone again

    bool rest = false; // all calls after it fail too
};

static thread_local new_failure           new_failing;
static thread_local const llama_context * new_ctx          = nullptr;
static thread_local int                   new_step         = 0;
static thread_local bool                  new_had_callback = false;
static thread_local int                   n_new            = 0; // calls that count, since the last fail_new()
static thread_local int                   n_new_failed     = 0;

static void fail_new(const new_failure & failure, const llama_context * ctx = nullptr) {
    new_failing      = failure;
    new_ctx          = ctx;
    new_step         = 0;
    new_had_callback = false;
    n_new            = 0;
    n_new_failed     = 0;
}

static bool counts_new(size_t size) {
    if (new_ctx && new_failing.when != new_failure::ALWAYS) {
        const bool has_callback = new_ctx->get_cparams().cb_eval != nullptr;
        new_had_callback = new_had_callback || has_callback;
        if (!new_had_callback || has_callback != (new_failing.when == new_failure::WITH_CALLBACK)) {
            return false;
        }
    }
    return size >= new_failing.n_min && (new_failing.step == 0 || new_failing.step == new_step);
}

void * operator new(size_t size) {
    if (counts_new(size) && (++n_new == new_failing.i || (n_new_failed > 0 && new_failing.rest))) {
        n_new_failed++;
        throw std::bad_alloc();
    }
    if (void * ptr = std::malloc(std::max<size_t>(size, 1))) {
        return ptr;
    }
    throw std::bad_alloc();
}

void * operator new(size_t size, const std::nothrow_t &) noexcept {
    try {
        return operator new(size);
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
}

// not inlined: GCC would see memory from operator new that goes to free(), and warn
LLAMA_ATTRIBUTE_NOINLINE static void free_memory(void * ptr) {
    std::free(ptr);
}

void operator delete(void * ptr) noexcept {
    free_memory(ptr);
}

void operator delete(void * ptr, size_t) noexcept {
    free_memory(ptr);
}

void operator delete(void * ptr, const std::nothrow_t &) noexcept {
    free_memory(ptr);
}

namespace {

using bytes  = std::vector<uint8_t>;
using logits = std::vector<float>;
using sizes  = std::map<ggml_backend_buffer_type_t, size_t>;

constexpr int n_ubatch  = 256;
constexpr int n_seq_max = 4;   // sequence 2 is for copies. Of 31 tokens, 4 sequences can only have 28, 3 have 30 and one has all
constexpr int n_prompt  = 600;
constexpr int n_other   = 300; // tokens of sequence 1
constexpr int n_live    = 8;
constexpr int n_target  = 200; // a compaction keeps this many tokens
constexpr int n_small   = 31;  // tokens of the largest ubatch that does not go to the device, for layers on the CPU
constexpr int n_copied  = 20;  // tokens of a sequence in a ubatch, for a copy of its K and V on the device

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

// the allocations of the test device: the next n_alloc_ok work, then n_alloc_failing fail, then all work again
int n_alloc_ok      = INT_MAX;
int n_alloc_failing = 0;
int n_alloc_failed  = 0; // since the last fail_alloc()

size_t n_bytes      = 0; // that are allocated on the test device
size_t n_bytes_peak = 0;

size_t max_buffer_size = SIZE_MAX; // of the contexts that are created, a larger compute buffer has several parts

// With weights on the CPU, the test device computes the matrix products with many rows, as Metal does, or any operation with many rows,
// as CUDA, SYCL and Vulkan do
bool takes_all_ops = false;

void fail_alloc(int n_ok, int n_failing) {
    n_alloc_ok      = n_ok;
    n_alloc_failing = n_failing;
    n_alloc_failed  = 0;
}

ggml_backend_buffer_t test_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    if (n_alloc_ok > 0) {
        n_alloc_ok--;
    } else if (n_alloc_failing > 0) {
        n_alloc_failing--;
        n_alloc_failed++;
        return nullptr;
    }
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    if (buf != nullptr) {
        static const auto free_buffer = buf->iface.free_buffer;
        buf->buft              = buft;
        buf->iface.free_buffer = [](ggml_backend_buffer_t buf) {
            n_bytes -= buf->size;
            free_buffer(buf);
        };
        n_bytes += buf->size;
        n_bytes_peak = std::max(n_bytes_peak, n_bytes);
    }
    return buf;
}

// The CPU as a GPU with memory of its own, which the other backends cannot read
ggml_backend_dev_t test_device() {
    static ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);

    static ggml_backend_buffer_type buft = *ggml_backend_cpu_buffer_type();
    static ggml_backend_reg         reg  = *ggml_backend_dev_backend_reg(cpu);
    static ggml_backend_device      dev  = *cpu;

    buft.device             = &dev;
    buft.iface.get_name     = [](ggml_backend_buffer_type_t) { return "TEST"; };
    buft.iface.alloc_buffer = test_alloc_buffer;
    buft.iface.get_max_size = [](ggml_backend_buffer_type_t) { return max_buffer_size; };
    buft.iface.is_host      = [](ggml_backend_buffer_type_t) { return false; };
    // as on Metal, flash attention copies the K and V of the cells of a sequence, if the ubatch has enough tokens of it
    buft.iface.get_alloc_size = [](ggml_backend_buffer_type_t, const ggml_tensor * t) {
        size_t size = ggml_nbytes(t);
        const ggml_tensor * rows = t->op == GGML_OP_FLASH_ATTN_EXT ? t->src[5] : nullptr;
        if (rows != nullptr && t->src[0]->ne[1] >= n_copied) {
            for (const ggml_tensor * kv : { t->src[1], t->src[2] }) {
                size += ggml_row_size(GGML_TYPE_F16, kv->ne[0])*kv->ne[2]*rows->ne[0]*rows->ne[1];
            }
        }
        return size;
    };

    // without the other kinds of memory that the CPU has for weights
    reg.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) {
        return std::string(name) == "ggml_backend_set_n_threads" ? ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu), name) : nullptr;
    };

    dev.reg                        = &reg;
    dev.iface.get_name             = [](ggml_backend_dev_t) { return "TEST0"; };
    dev.iface.get_type             = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    dev.iface.get_props            = [](ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
        cpu->iface.get_props(cpu, props);
        props->name = ggml_backend_dev_name(dev);
        props->type = GGML_BACKEND_DEVICE_TYPE_GPU;
        props->caps = {};
    };
    dev.iface.init_backend         = [](ggml_backend_dev_t dev, const char *) {
        ggml_backend_t backend = ggml_backend_dev_init(cpu, nullptr);
        backend->device = dev;
        return backend;
    };
    dev.iface.get_buffer_type      = [](ggml_backend_dev_t) { return &buft; };
    dev.iface.get_host_buffer_type = nullptr;
    dev.iface.buffer_from_host_ptr = nullptr;
    dev.iface.supports_buft        = [](ggml_backend_dev_t, ggml_backend_buffer_type_t other) { return other == &buft; };
    // of the layers on the CPU, it computes the large ubatches, as GPUs do
    dev.iface.offload_op           = [](ggml_backend_dev_t, const ggml_tensor * op) {
        switch (op->op) {
            case GGML_OP_MUL_MAT:    return op->ne[1] > n_small;
            case GGML_OP_MUL_MAT_ID: return op->ne[2] > n_small;
            case GGML_OP_ROPE:       return takes_all_ops && op->ne[2] > n_small;
            case GGML_OP_GET_ROWS:   return false;
            default:                 return takes_all_ops && ggml_nrows(op) > n_small;
        }
    };

    return &dev;
}

// a sampler for the backend. It needs 32 MiB in each of the next *n_large graphs with outputs of its sequence
llama_sampler_ptr make_sampler(int * n_large) {
    static llama_sampler_i iface = {
        /* .name              = */ [](const llama_sampler *) { return "large"; },
        /* .accept            = */ nullptr,
        /* .apply             = */ [](llama_sampler *, llama_token_data_array *) {},
        /* .reset             = */ nullptr,
        /* .clone             = */ nullptr,
        /* .free              = */ nullptr,
        /* .backend_init      = */ [](llama_sampler *, ggml_backend_buffer_type_t, uint32_t) { return true; },
        /* .backend_accept    = */ nullptr,
        /* .backend_apply     = */ [](llama_sampler * smpl, ggml_context * ctx, ggml_cgraph * gf, llama_sampler_data * data) {
            ggml_tensor * first = ggml_view_1d(ctx, data->logits, 1, 0);
            int * n_large = static_cast<int *>(smpl->ctx);
            ggml_build_forward_expand(gf, ggml_repeat_4d(ctx, first, *n_large > 0 ? 1 << 20 : 1, 8, 1, 1));
            *n_large -= *n_large > 0;
        },
        /* .backend_set_input = */ nullptr,
        /* .backend_reset     = */ nullptr,
        /* .copy_state        = */ nullptr,
    };
    llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(chain.get(), llama_sampler_init(&iface, n_large));
    return chain;
}

llama_sampler_ptr make_sampler(bool large) {
    static int n_large[] = { 0, INT_MAX };
    return make_sampler(&n_large[large]);
}

void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

struct setup {
    bool unified;
    bool flash;
    bool weights;
    bool reclaim;

    ggml_type type_k       = GGML_TYPE_F16;
    int       n_ubatch     = ::n_ubatch;
    int       n_seq_max    = ::n_seq_max;
    bool      parts        = false; // a compute buffer has several parts
    int       n_gpu_layers = -1;    // the last ones and the output, -1: all layers are on the device
    size_t    moe_cache    = 0;     // bytes
    int       n_more       = 0;     // cells of each stream
    bool      few_outputs  = false; // the graphs have room for one output of each sequence, as in the server
    bool      embeddings   = false; // the context is for embeddings, with this pooling

    enum llama_pooling_type pooling = LLAMA_POOLING_TYPE_UNSPECIFIED;

    std::string name() const {
        static const char * poolings[] = { "embeddings", "mean embeddings", "embeddings of the first token", "embeddings of the last token" };
        return std::string(unified ? "one stream" : "one stream per sequence") + (flash ? ", flash attention" : ", no flash attention") +
               (weights ? ", weights" : ", no weights") + (reclaim ? "" : ", no reclaim") + (parts ? ", buffers in parts" : "") +
               (n_gpu_layers < 0 ? "" : ", " + std::to_string(n_gpu_layers) + " of the layers on the device") +
               (n_ubatch == ::n_ubatch ? "" : ", ubatches of " + std::to_string(n_ubatch)) + (n_seq_max == ::n_seq_max ? "" : ", " + std::to_string(n_seq_max) + " sequences") +
               (few_outputs ? ", few outputs" : "") + (embeddings ? std::string(", ") + poolings[pooling] : "");
    }
};

struct context {
    llama_context_ptr ctx;

    context(llama_model * model, const setup & s) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = s.unified ? 2048 + s.n_more : s.n_seq_max*((s.n_seq_max == n_seq_max ? 2048 : 1024) + s.n_more);
        cparams.n_batch         = 2048;
        cparams.n_ubatch        = s.n_ubatch;
        cparams.n_seq_max       = s.n_seq_max;
        cparams.n_outputs_max   = s.few_outputs ? s.n_seq_max : 0;
        cparams.type_k          = s.type_k;
        cparams.moe_cache_size  = s.moe_cache;
        cparams.kv_unified      = s.unified;
        cparams.embeddings      = s.embeddings;
        cparams.pooling_type    = s.pooling;
        cparams.flash_attn_type = s.flash ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cparams.no_perf         = false;
        cparams.n_threads       = 2;
        cparams.n_threads_batch = 2;
        max_buffer_size = s.parts ? 4*1024*1024 : SIZE_MAX;
        ctx.reset(llama_init_from_model(model, cparams));
        max_buffer_size = SIZE_MAX;
        GGML_ASSERT(ctx != nullptr);
    }

    llama_memory_t   mem() const { return llama_get_memory(ctx.get()); }
    llama_kv_cache * kv () const { return llama_kv_compact_get_cache(ctx->get_memory()); }

    sizes compute(bool host = true) const {
        sizes res;
        for (const auto & [buft, data] : llama_get_memory_breakdown(ctx.get())) {
            if (host || !ggml_backend_buft_is_host(buft)) {
                res[buft] = data.compute;
            }
        }
        return res;
    }

    // of the cells and the compacted tokens, in the memory of the device or the host
    size_t cache_size() const {
        size_t res = 0;
        for (const auto & [buft, data] : llama_get_memory_breakdown(ctx.get())) {
            res += data.context;
        }
        return res;
    }

    // of the compacted tokens in the memory of the host
    size_t store_size() const { return kv()->get_compacted_prefix()->total_allocated_bytes(); }

    bytes save(llama_seq_id seq) const {
        bytes res(llama_state_seq_get_size(ctx.get(), seq));
        GGML_ASSERT(llama_state_seq_get_data(ctx.get(), res.data(), res.size(), seq) == res.size());
        return res;
    }

    bool load(llama_seq_id seq, const bytes & state) const {
        return llama_state_seq_set_data(ctx.get(), state.data(), state.size(), seq) == state.size();
    }
};

// Counts the graphs that do not fit into the plan that they are given, from here on
struct plan_counter {
    int n = 0;

    plan_counter(const context & c) {
        ggml_backend_sched_set_realloc_callback(c.ctx->get_sched(), [](ggml_backend_sched_t, ggml_cgraph *, bool, bool, void * data) {
            static_cast<plan_counter *>(data)->n++;
        }, this);
    }
    plan_counter(const plan_counter &) = delete;
};

struct part {
    llama_seq_id seq;
    llama_pos    pos;
    int          n;
    int          n_outputs = 1; // of the last tokens
};

llama_token make_token(llama_seq_id seq, llama_pos pos, int n_vocab) {
    return 5 + (pos*(7 + 2*seq) + 3*seq) % (n_vocab - 5);
}

// The parts in one batch. Returns the logits of the last token of each part with outputs, or its next token if the device samples it. A
// device without argmax (the virtual GPU of a hosted Mac) returns the candidates that the other samplers leave: then it is the best of them.
// Or returns the embeddings of each part, if the context computes these
int decode(const context & c, const std::vector<part> & parts, std::vector<logits> * res = nullptr) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(c.ctx.get())));
    const int n_embd  = llama_model_n_embd_out(llama_get_model(c.ctx.get()));
    common_batch batch(c.ctx.get());
    for (const part & p : parts) {
        for (int i = 0; i < p.n; ++i) {
            batch.add(make_token(p.seq, p.pos + i, n_vocab), p.pos + i, p.seq, i >= p.n - p.n_outputs);
        }
    }
    const int ret = llama_process(c.ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (ret == 0 && res != nullptr) {
        res->clear();
        int i_batch = -1;
        for (const part & p : parts) {
            i_batch += p.n;
            if (p.n_outputs == 0) {
                continue;
            }
            if (c.ctx->get_cparams().embeddings) {
                const float * embd = llama_pooling_type(c.ctx.get()) == LLAMA_POOLING_TYPE_NONE ?
                    llama_get_embeddings_ith(c.ctx.get(), i_batch) : llama_get_embeddings_seq(c.ctx.get(), p.seq);
                res->emplace_back(embd, embd + n_embd);
                continue;
            }
            llama_token t = llama_get_sampled_token_ith(c.ctx.get(), i_batch);
            if (const float * l = llama_get_sampled_logits_ith(c.ctx.get(), i_batch); l != nullptr && t == LLAMA_TOKEN_NULL) {
                const int i_best = std::max_element(l, l + llama_get_sampled_logits_count_ith(c.ctx.get(), i_batch)) - l;
                t = llama_get_sampled_candidates_ith(c.ctx.get(), i_batch)[i_best];
            }
            if (t != LLAMA_TOKEN_NULL) {
                res->push_back({ float(t) });
                continue;
            }
            const float * l = llama_get_logits_ith(c.ctx.get(), i_batch);
            res->emplace_back(l, l + n_vocab);
        }
    }
    return ret;
}

void fill(const context & c) {
    GGML_ASSERT(decode(c, { { 0, 0, n_prompt } }) == 0);
    GGML_ASSERT(decode(c, { { 1, 0, n_other  } }) == 0);
}

// Decodes more tokens of these sequences: nothing for that has to be allocated any more
void check_fits(const context & c, const std::vector<llama_seq_id> & seqs, const std::string & what) {
    fail_alloc(0, INT_MAX);
    bool ok = true;
    for (const llama_seq_id seq : seqs) {
        for (const int n : { 1, 7, n_small - 3, (int) c.ctx->n_ubatch(), 40, 1 }) {
            ok = ok && decode(c, { { seq, llama_memory_seq_pos_max(c.mem(), seq) + 1, n } }) == 0;
        }
    }
    check(ok && n_alloc_failed == 0, what + ": the decodes after it do not allocate");
    fail_alloc(INT_MAX, 0);
}

int32_t compact(const context & c, const setup & s, llama_seq_id seq = 0, int target = n_target) {
    llama_compact_params params = llama_compact_default_params();
    params.method             = s.weights ? LLAMA_COMPACT_METHOD_SOLVER : LLAMA_COMPACT_METHOD_SELECT;
    params.target_tokens      = target;
    params.live_suffix_tokens = n_live;
    params.reclaim            = s.reclaim;
    return llama_kv_cache_compact(c.ctx.get(), seq, params);
}

// Differences of the logits, relative to the largest one. Rounding adds up in the many steps of a random context:
// the cache and the table for GELU on the CPU round to half precision, and Metal also multiplies large matrices in it
constexpr float max_diff      = 1e-2f;
constexpr float max_diff_test = 3e-3f; // on the test device, which computes on the CPU
float largest_diff      = 0.0f;
float largest_diff_test = 0.0f;

// a can have the token of a greedy sampler instead of logits
bool same(const std::vector<logits> & a, const std::vector<logits> & b, float limit = max_diff_test, float * largest = nullptr) {
    if (a.empty() || a.size() != b.size()) {
        return false;
    }
    float diff = 0.0f, scale = 0.0f;
    for (size_t k = 0; k < a.size(); ++k) {
        if (a[k].size() == 1) {
            diff = std::max(diff, *std::max_element(b[k].begin(), b[k].end()) - b[k].at(size_t(a[k][0])));
        }
        for (size_t i = 0; i < b[k].size(); ++i) {
            scale = std::max(scale, std::fabs(b[k][i]));
        }
        for (size_t i = 0; i < a[k].size() && a[k].size() > 1; ++i) {
            if (!std::isfinite(a[k][i]) || !std::isfinite(b[k][i])) {
                return false;
            }
            diff = std::max(diff, std::fabs(a[k][i] - b[k][i]));
        }
    }
    if (largest != nullptr) {
        *largest = std::max(*largest, diff/scale);
    }
    return scale > 0.0f && diff <= limit*scale;
}

size_t total(const sizes & s) {
    size_t res = 0;
    for (const auto & [buft, size] : s) {
        res += size;
    }
    return res;
}

// Returns by how much a compaction makes the compute buffers larger.
// On the test device, every allocation after the compaction fails
size_t check_growth(llama_model * model, const setup & s) {
    const std::string what = s.name();

    context c(model, s);
    fill(c);

    const sizes  size_plain  = c.compute();
    const size_t cache_plain = c.cache_size();
    if (!check(compact(c, s) == n_target, what + ": the compaction works")) {
        return 0;
    }
    check(c.kv()->compacted_prefix_forces_non_flash() == s.weights, what + ": the weights are the ones that the method gives");

    // next to the cells: the K and V of each token, and a weight for each head. The buffers are rounded up to pages
    size_t size_device = 0;
    for (const auto & layout : c.kv()->get_compacted_prefix()->get_layouts()) {
        size_device += layout.n_head_kv*(ggml_row_size(layout.type_k, layout.n_embd_head_k) + ggml_row_size(layout.type_v, layout.n_embd_head_v));
        size_device += s.weights ? sizeof(float)*model->hparams.n_head(layout.layer_id) : 0;
    }
    size_device *= n_target;
    const size_t cache_more = c.cache_size() - cache_plain - c.store_size();
    check(cache_more >= size_device && cache_more <= size_device + 128*1024, what + ": the compacted tokens take " + std::to_string(cache_more) +
            " bytes on the device, and not " + std::to_string(size_device));

    fail_alloc(0, INT_MAX);

    const sizes size = c.compute();
    plan_counter plans(c);
    llama_pos pos0 = n_prompt, pos1 = n_other;

    // the sequence alone: the plan of the compaction is good for all of this
    bool ok = true;
    for (const int n : { 1, 5, n_ubatch, n_ubatch + 40, 1, 1 }) {
        ok = ok && decode(c, { { 0, pos0, n } }) == 0;
        pos0 += n;
    }
    check(ok, what + ": the compacted sequence decodes");
    check(c.compute() == size, what + ": the sequence alone does not make the buffers larger");
    check(plans.n == 0,      what + ": the sequence alone needs no other plan");

    // next to a sequence without compacted tokens
    for (const int n : { 1, n_ubatch/2, 20, n_small/2, 1 }) {
        ok = ok && decode(c, { { 1, pos1, n } }) == 0;
        pos1 += n;
        ok = ok && decode(c, { { 0, pos0, n }, { 1, pos1, n } }) == 0;
        pos0 += n;
        pos1 += n;
    }
    ok = ok && decode(c, { { 0, pos0, n_small - 11 }, { 1, pos1, 11 } }) == 0;
    pos0 += n_small - 11;
    pos1 += 11;
    // taking turns
    for (int n = 1; n <= 16; ++n) {
        ok = ok && decode(c, { { 0, pos0, n } }) == 0 && decode(c, { { 1, pos1, n } }) == 0;
        pos0 += n;
        pos1 += n;
    }
    check(ok, what + ": both sequences decode");
    check(c.compute() == size, what + ": another sequence does not make the buffers larger");
    check(plans.n == 0, what + ": another sequence needs no other plan");

    // with all sequences in one ubatch, and with 9 tokens for some and 5 for one, if it has 32
    static_assert(n_seq_max == 4);
    llama_pos pos2 = 0;
    for (const int n : { n_ubatch/4, 9, n_small/4, 1 }) {
        ok = ok && decode(c, { { 0, pos0, n }, { 1, pos1, n }, { 2, pos2, n }, { 3, pos2, n } }) == 0;
        pos0 += n;
        pos1 += n;
        pos2 += n;
    }
    check(ok, what + ": all sequences decode together");
    check(c.compute() == size, what + ": all sequences together do not make the buffers larger");
    check(plans.n == 0, what + ": all sequences together need no other plan");

    // without the compacted one. Flash attention gets the cells of each sequence, or of all together if one has fewer tokens
    for (const std::vector<part> & parts : std::vector<std::vector<part>> {
            { { 2, 0, n_ubatch/4 }, { 3, 0, n_ubatch/4 } }, { { 2, 0, n_ubatch/4, n_ubatch/4 }, { 3, 0, n_ubatch/4, n_ubatch/4 } }, { { 2, 0, 17 }, { 3, 0, 5 } },
            { { 1, pos1, n_small/3 }, { 2, 0, n_small/3 }, { 3, 0, n_small/3 } }, { { 2, 0, n_small/2 }, { 3, 0, n_small/2 } },
            { { 2, 0, n_small - 2 } }, { { 3, 0, n_small - 1 } }, { { 2, 0, n_small } } }) {
        llama_memory_seq_rm(c.mem(), 2, -1, -1);
        llama_memory_seq_rm(c.mem(), 3, -1, -1);
        ok = ok && decode(c, parts) == 0;
    }
    pos1 += n_small/3;
    check(ok, what + ": the sequences without compacted tokens decode together");
    check(c.compute() == size, what + ": the sequences without compacted tokens do not make the buffers larger");
    check(plans.n == 0, what + ": the sequences without compacted tokens need no other plan");
    llama_memory_seq_rm(c.mem(), 2, -1, -1);
    llama_memory_seq_rm(c.mem(), 3, -1, -1);

    // other positions: the K of the compacted tokens is rotated, and needs no more room
    if (llama_memory_can_shift(c.mem())) {
        llama_memory_seq_add(c.mem(), 0, -1, -1, 3);
        pos0 += 3;
        ok = ok && decode(c, { { 0, pos0++, 1 } }) == 0;
        check(ok, what + ": the sequence decodes after a K-shift");
        check(c.cache_size() == cache_plain + c.store_size() + cache_more, what + ": a K-shift needs no more memory");
    }

    // a copy
    llama_memory_seq_cp(c.mem(), 0, 2, -1, -1);
    ok = ok && decode(c, { { 2, pos0, 1 } }) == 0 && decode(c, { { 0, pos0, 1 } }) == 0;
    check(ok, what + ": the sequence and its copy decode");
    check(c.cache_size() == cache_plain + c.store_size() + cache_more, what + ": a copy shares the memory on the device");
    check(llama_memory_seq_rm(c.mem(), 0, -1, -1), what + ": the compacted sequence can be removed");
    ok = ok && decode(c, { { 2, pos0 + 1, 1 } }) == 0;
    check(ok, what + ": the copy decodes when the sequence is gone");
    check(c.cache_size() == cache_plain + c.store_size() + cache_more, what + ": the copy keeps the memory");

    // without the compacted tokens
    const int n_plans = plans.n; // the graph of the K-shift has a plan too
    check(llama_memory_seq_rm(c.mem(), 2, -1, -1), what + ": the copy can be removed");
    for (const int n : { 1, 20, n_ubatch/2, 1 }) {
        ok = ok && decode(c, { { 1, pos1, n } }) == 0;
        pos1 += n;
    }
    check(ok, what + ": the other sequence decodes when the compacted ones are gone");
    check(c.cache_size() == cache_plain, what + ": then the memory of the compacted tokens is free again");
    check(c.compute() == size,             what + ": the buffers stay as large as they are");
    check(plans.n == n_plans, what + ": the graphs without compacted tokens still have a plan");
    check(n_alloc_failed == 0,           what + ": nothing after the compaction allocates memory of the device");

    fail_alloc(INT_MAX, 0);

    return total(size) - total(size_plain);
}

// The graph joins the compacted tokens with all cells up to the last one in use, so it needs the most memory when the cache is full
void check_full(llama_model * model, const setup & s) {
    const std::string what = s.name() + ", until the cache is full";
    context c(model, s);
    fill(c);
    GGML_ASSERT(compact(c, s) == n_target);

    fail_alloc(0, INT_MAX);

    const sizes size = c.compute();
    plan_counter plans(c);
    std::vector<std::vector<int>> turns = { { n_small, n_small + 1 }, { 1 } };
    if (s.n_ubatch > n_small + 1) {
        turns.insert(turns.begin(), { s.n_ubatch, s.n_ubatch });
    }
    int ret = 0;
    for (const auto & ns : turns) {
        size_t i = 0;
        do {
            // every other ubatch computes all of its outputs, and not only the last one
            ret = decode(c, { { 0, llama_memory_seq_pos_max(c.mem(), 0) + 1, ns[i % ns.size()], i % 2 == 1 } });
            i++;
        } while (ret == 0);
        check(i > ns.size(), what + ": there is room for ubatches of " + std::to_string(ns[0]));
    }
    check(ret == 1,            what + ": the compacted sequence decodes");
    check(c.compute() == size, what + ": the buffers do not grow");
    check(plans.n == 0,        what + ": no other plan is needed");
    check(n_alloc_failed == 0, what + ": nothing allocates memory of the device");

    fail_alloc(INT_MAX, 0);
}

// With more sequences than n_small, no small ubatch has all of them. On the same cells, the reserved graphs of all of them also have too
// few tokens of each to copy its K and V, and a single one has enough, in a small ubatch and in a large one
void check_many(llama_model * model, const setup & s) {
    const std::string what = s.name();
    static_assert(n_small - 3 >= n_copied);
    GGML_ASSERT(s.n_seq_max > n_small && s.n_ubatch/s.n_seq_max < n_copied);
    context c(model, s);
    fill(c);
    check(compact(c, s) == n_target, what + ": the compaction works");

    const sizes size = c.compute();
    plan_counter plans(c);
    check_fits(c, { 0, 1 }, what);
    check(plans.n == 0, what + ": a sequence alone needs no other plan");

    // 2, n_small and all of them
    std::vector<part> parts;
    for (llama_seq_id seq = 1; seq < s.n_seq_max; ++seq) {
        parts.push_back({ seq, llama_memory_seq_pos_max(c.mem(), seq) + 1, 1 });
        if (parts.size() == 2 || parts.size() == n_small || seq == s.n_seq_max - 1) {
            check(decode(c, parts) == 0, what + ": " + std::to_string(parts.size()) + " sequences decode together");
            for (part & p : parts) {
                p.pos++;
            }
        }
    }
    check(plans.n == 0, what + ": the sequences together need no other plan");
    check(c.compute() == size, what + ": the buffers do not grow");
}

// Gemma 4 computes its last layers for the outputs only, and as many rows of each sequence as the one with the most outputs has. On a
// shared cache without flash attention it has no more rows than outputs. It computes all rows in a ubatch with compacted tokens, and if a
// draft model reads them. No decode needs another plan
void check_outputs(llama_model * model, int n_gpu_layers, bool flash) {
    const int il_shared = model->hparams.n_layer_kv_from_start;
    for (const bool unified : { true, false }) {
        for (const std::string option : { "", "samplers for 0 and 3", "reads an early layer", "reads a late layer", "reads the outputs", "reads all rows" }) {
            setup s = { unified, flash, /*.weights =*/ false, /*.reclaim =*/ true };
            s.n_ubatch     = n_copied*n_seq_max;
            s.n_gpu_layers = n_gpu_layers;
            const std::string what = s.name() + (takes_all_ops ? ", the device takes all operations" : "") + (option.empty() ? "" : ", " + option);

            std::map<llama_seq_id, llama_sampler_ptr> samplers; // a sequence with one has at most one output
            context c(model, s);
            if (option == "samplers for 0 and 3") {
                for (const llama_seq_id seq : { 0, 3 }) {
                    samplers[seq].reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                    llama_sampler_chain_add(samplers[seq].get(), llama_sampler_init_greedy());
                    check(llama_set_sampler(c.ctx.get(), seq, samplers[seq].get()), what + ": the device can sample");
                }
            } else if (option == "reads an early layer" || option == "reads a late layer") {
                c.ctx->set_embeddings_layer_inp(option == "reads a late layer" ? il_shared : il_shared - 1, true);
            } else if (!option.empty()) {
                c.ctx->set_embeddings_nextn(true, /*masked =*/ option == "reads the outputs");
            }
            fill(c);
            check(compact(c, s) > 0, what + ": the compaction works");

            const sizes size = c.compute();
            plan_counter plans(c);
            // with a stream for each sequence, only consecutive ones share a ubatch
            for (const std::vector<llama_seq_id> & seqs : std::vector<std::vector<llama_seq_id>> { { 2 }, { 3 }, { 2, 3 }, { 1, 2, 3 }, { 0, 1 }, { 0, 1, 2, 3 } }) {
                for (const int n : { 1, 8, 10, 11, 16, 27, 40 }) {
                    if (n*seqs.size() > size_t(s.n_ubatch)) {
                        continue;
                    }
                    for (const auto & [n_first, n_next] : std::vector<std::pair<int, int>> { { 1, 1 }, { n, 1 }, { n, n }, { 4, 1 }, { 10, 1 }, { 15, 1 } }) { // outputs
                        if (n_first > n) {
                            continue;
                        }
                        std::vector<part> parts;
                        std::string desc = what + ", " + std::to_string(n) + " tokens of each, outputs:";
                        for (const llama_seq_id seq : seqs) {
                            const int n_outputs = samplers.count(seq) ? 1 : parts.empty() ? n_first : n_next;
                            parts.push_back({ seq, llama_memory_seq_pos_max(c.mem(), seq) + 1, n, n_outputs });
                            desc += " " + std::to_string(n_outputs) + " of " + std::to_string(seq);
                        }
                        check(decode(c, parts) == 0,               desc + ": decodes");
                        check(plans.n == 0 && c.compute() == size, desc + ": needs no other plan");
                        plans.n = 0;
                        for (const part & p : parts) {
                            llama_memory_seq_rm(c.mem(), p.seq, p.pos, -1);
                        }
                    }
                }
            }
        }
    }
}

// In a context for embeddings every token is an output, and the graph of their mean needs the rows of all of them. So do the reserved
// graphs, also if their tokens are rounded up to as many of each sequence, and if a part of the model is on the CPU, where small ubatches
// have plans of their own
void check_embeddings(llama_model * model, bool on_test_device, int n_gpu_layers) {
    for (const auto pooling : { LLAMA_POOLING_TYPE_MEAN, LLAMA_POOLING_TYPE_NONE, LLAMA_POOLING_TYPE_CLS, LLAMA_POOLING_TYPE_LAST }) {
        for (int i = 0; i < (pooling == LLAMA_POOLING_TYPE_MEAN ? 10 : 2); ++i) {
            const int n_seqs = pooling == LLAMA_POOLING_TYPE_MEAN ? 1 + i/2 : 3; // 3 and 5 do not divide n_ubatch
            setup s = { /*.unified =*/ i % 2 == 0, /*.flash =*/ i % 4 < 2, /*.weights =*/ false, /*.reclaim =*/ true };
            s.n_seq_max    = n_seqs;
            s.n_gpu_layers = n_gpu_layers;
            s.embeddings   = true;
            s.pooling      = pooling;
            const std::string what = s.name();

            // the other one has the kept tokens in cells
            setup s_ref = s;
            s_ref.n_more = 256;
            context c(model, s), ref(model, s_ref);
            const auto next = [&](const std::vector<llama_seq_id> & seqs, int n) {
                std::vector<part> parts;
                for (const llama_seq_id seq : seqs) {
                    parts.push_back({ seq, llama_memory_seq_pos_max(c.mem(), seq) + 1, n });
                }
                std::vector<logits> res, res_ref;
                const bool ok = decode(c, parts, &res) == 0 && decode(ref, parts, &res_ref) == 0;
                check(ok && (on_test_device ? same(res, res_ref, max_diff_test, &largest_diff_test) : same(res, res_ref, max_diff, &largest_diff)),
                        what + ": " + std::to_string(n) + " tokens of each of " + std::to_string(seqs.size()) +
                        " sequences give the embeddings of a context with the tokens in cells");
            };
            next({ 0 }, n_prompt);
            if (n_seqs > 1) {
                next({ 1 }, n_other);
            }
            check(compact(c, s) == n_target, what + ": the compaction works");
            GGML_ASSERT(ref.kv()->seq_rm(0, n_target, n_prompt - n_live));

            const sizes size = c.compute();
            plan_counter plans(c);
            std::vector<llama_seq_id> all(n_seqs);
            std::iota(all.begin(), all.end(), 0);
            for (const int n : { 1, n_small/n_seqs, n_copied, n_ubatch/n_seqs, n_ubatch, 1 }) {
                next({ 0 }, n);
                if (n_seqs > 1) {
                    next(all, std::min(n, n_ubatch/n_seqs));
                    next({ n_seqs - 1 }, n);
                }
            }
            check(plans.n == 0,        what + ": no decode needs another plan");
            check(c.compute() == size, what + ": the buffers do not grow");
        }
    }
}

// Random ubatches after a compaction, in a random context: no decode needs another plan or more memory, and the logits are the ones of a
// context that has the kept tokens in cells and never uses a saved plan. Returns the number of new plans. There can be some where the
// device takes all operations: Q and K have a row for each head, so for a model that normalizes them, it already does so with few tokens
int check_random(llama_model * model, bool on_test_device, int n_gpu_layers, uint32_t seed) {
    std::mt19937 rng(seed);
    const auto range = [&](int first, int last) { return first + int(rng() % uint32_t(last - first + 1)); };
    const auto one_of = [&](const std::vector<int> & values) { return values[range(0, values.size() - 1)]; };

    setup s = { /*.unified =*/ range(0, 1) == 0, /*.flash =*/ range(0, 1) == 0, /*.weights =*/ range(0, 2) == 0, /*.reclaim =*/ true };
    s.n_ubatch     = one_of({ 8, 20, 31, 32, 33, 48, 64, 100, 128, 256, 512 });
    s.n_seq_max    = one_of({ 2, 3, 4, 5, 6, 8, 40 });
    s.few_outputs  = range(0, 2) == 0;
    s.n_gpu_layers = n_gpu_layers;

    // Some contexts are for embeddings, and take turns with logits as in the server. These numbers are from another generator, so the
    // other contexts do not depend on them
    std::mt19937 rng_embd(~seed);
    if (rng_embd() % 4 == 0) {
        s.embeddings  = true;
        s.pooling     = (enum llama_pooling_type) (rng_embd() % 4);
        s.few_outputs = false; // every token is one
    }

    // The one known exception: several sequences of a ubatch have n_copied tokens or more, and all of them together have fewer each. The
    // device copies the K and V of each, and the reserved graphs have the copies for one
    const auto is_known = [&](const std::vector<part> & parts) {
        if (!s.unified || !s.flash || s.n_ubatch/s.n_seq_max >= n_copied) {
            return false;
        }
        if (llama_model_is_hybrid(model)) { // here all sequences of a ubatch have as many tokens in it
            std::vector<int> n_left;
            for (const part & p : parts) {
                n_left.push_back(p.n);
            }
            while (n_left.size() > 1) {
                const int n = std::min<int>(s.n_ubatch/n_left.size(), *std::min_element(n_left.begin(), n_left.end()));
                if (n == 0 || n >= n_copied) {
                    return n > 0;
                }
                for (int & n_seq : n_left) {
                    n_seq -= n;
                }
                n_left.erase(std::remove(n_left.begin(), n_left.end(), 0), n_left.end());
            }
            return false;
        }
        std::vector<llama_seq_id> seqs;
        for (const part & p : parts) {
            seqs.insert(seqs.end(), p.n, p.seq);
        }
        for (size_t i = 0; i < seqs.size(); i += s.n_ubatch) {
            std::map<llama_seq_id, int> n;
            for (size_t j = i; j < std::min(seqs.size(), i + s.n_ubatch); ++j) {
                n[seqs[j]]++;
            }
            const int n_first = n.begin()->second;
            if (n.size() > 1 && n_first >= n_copied && std::all_of(n.begin(), n.end(), [&](const auto & e) { return e.second == n_first; })) {
                return true;
            }
        }
        return false;
    };

    // the sequences that the device samples: a ubatch can have one output of each
    std::vector<llama_sampler_ptr> samplers(s.n_seq_max);
    std::string names;
    if (range(0, 2) == 0 && !s.embeddings) {
        for (llama_seq_id seq = 0; seq < s.n_seq_max; ++seq) {
            if (range(0, 1) == 0) {
                samplers[seq].reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                llama_sampler_chain_add(samplers[seq].get(), llama_sampler_init_top_k(40));
                llama_sampler_chain_add(samplers[seq].get(), llama_sampler_init_greedy());
                names += (names.empty() ? ", samplers for " : " ") + std::to_string(seq);
            }
        }
    }

    context c(model, s);
    const std::string what = s.name() + names + ", seed " + std::to_string(seed);
    for (llama_seq_id seq = 0; seq < s.n_seq_max; ++seq) {
        if (samplers[seq]) {
            check(llama_set_sampler(c.ctx.get(), seq, samplers[seq].get()), what + ": the device can sample");
        }
    }
    if ((model->arch == LLM_ARCH_LLAMA || model->arch == LLM_ARCH_GEMMA4) && !s.embeddings) { // what a draft model reads
        const int kind = range(0, 3);
        if (kind == 0) {
            c.ctx->set_embeddings_layer_inp(range(0, llama_model_n_layer(model) - 1), true);
        } else if (kind == 1) {
            c.ctx->set_embeddings_nextn(true, /*masked =*/ range(0, 1) == 0);
        }
    }
    fill(c);
    const int n_keep = compact(c, s, 0, range(20, n_target));
    if (!check(n_keep > 0, what + ": the compaction works")) {
        return 0;
    }

    // This one has the kept tokens in cells, and needs more of them. A method with weights changes K and V, so there is none for it
    std::unique_ptr<context> ref;
    if (!s.weights) {
        setup s_ref = s;
        s_ref.n_more = 256;
        ref = std::make_unique<context>(model, s_ref);
        fill(*ref);
        GGML_ASSERT(ref->kv()->seq_rm(0, n_keep, n_prompt - n_live));
    }

    sizes size = c.compute();
    plan_counter plans(c);
    int  n_plans    = 0;
    bool embeddings = s.embeddings;
    bool is_new     = false; // the next decode reserves all graphs again
    for (int step = 0; step < 60; ++step) {
        if (s.embeddings && rng_embd() % 8 == 0) {
            embeddings = !embeddings;
            is_new     = true;
            llama_set_embeddings(c.ctx.get(), embeddings);
            if (ref) {
                llama_set_embeddings(ref->ctx.get(), embeddings);
            }
        }

        std::vector<llama_seq_id> seqs(s.n_seq_max);
        for (llama_seq_id seq = 0; seq < s.n_seq_max; ++seq) {
            seqs[seq] = seq;
            std::swap(seqs[seq], seqs[range(0, seq)]); // std::shuffle is not the same on all platforms
        }
        seqs.resize(range(1, range(0, 3) == 0 ? s.n_seq_max : std::min(s.n_seq_max, 4)));
        if (range(0, 1) == 0) { // as in the server. With a stream for each sequence, only consecutive ones share a ubatch
            std::sort(seqs.begin(), seqs.end());
        }

        const int  n_most = one_of({ 1, 2, n_small/2, n_copied + 5, n_small + 2, 2*s.n_ubatch });
        const int  n_each = range(1, n_most);
        const bool equal  = range(0, 2) > 0;
        const bool no_end = range(0, 7) == 0; // each sequence has more tokens to come, so there are no outputs
        std::vector<part> parts;
        std::string desc = ", step " + std::to_string(step) + (s.embeddings && !embeddings ? " (logits)" : "") + ":";
        int n_tokens = 0;
        for (const llama_seq_id seq : seqs) {
            const int n         = equal ? n_each : range(1, n_most);
            const int n_outputs = no_end ? 0 : samplers[seq] || s.few_outputs || range(0, 2) > 0 ? 1 : range(0, 1) == 0 ? n : range(1, n);
            parts.push_back({ seq, llama_memory_seq_pos_max(c.mem(), seq) + 1, n, n_outputs });
            n_tokens += n;
            desc     += " " + std::to_string(n) + (n_outputs != 1 ? " (" + std::to_string(n_outputs) + " outputs)" : "") + " of " + std::to_string(seq);
        }
        if (n_tokens > 2048) {
            continue;
        }

        std::vector<logits> res, res_ref;
        const int ret = decode(c, parts, &res);
        if (is_new) {
            size   = c.compute();
            is_new = false;
        }
        if (ret == 1) { // no room
            for (llama_seq_id seq = 1; seq < s.n_seq_max; ++seq) {
                llama_memory_seq_rm(c.mem(), seq, -1, -1);
                if (ref) {
                    llama_memory_seq_rm(ref->mem(), seq, -1, -1);
                }
            }
            continue;
        }
        check(ret == 0, what + desc + ": decodes");
        if (ref) {
            check(decode(*ref, parts, &res_ref) == 0 && (no_end ||
                    (on_test_device ? same(res, res_ref, max_diff_test, &largest_diff_test) : same(res, res_ref, max_diff, &largest_diff))),
                    what + desc + ": gives the logits of a graph without a saved plan");
        }
        if (!is_known(parts)) {
            // On a device that takes all operations, three models have some with yet other rows: one more for each sequence (ZAYA1), one for
            // each layer before (Zonos 3), and the states of the sequences that are not in the ubatch, copied back to the CPU (PLaMo 2)
            const bool other_rows = takes_all_ops && (model->arch == LLM_ARCH_ZAYA1 || model->arch == LLM_ARCH_ZONOS3 || model->arch == LLM_ARCH_PLAMO2);
            n_plans += plans.n;
            check(plans.n == 0 || other_rows, what + desc + ": needs no other plan");
            check(c.compute() == size,        what + desc + ": does not make the buffers larger");
        }
        plans.n = 0;
        size    = c.compute();
    }
    return n_plans;
}

// A ubatch with a single sequence can need the most memory (MiniMax-01, Kimi Linear), so the reserved graph is one of these. With one
// stream per sequence it has all streams, and each of them has as many tokens: for 3 streams there have to be more than n_ubatch
void check_three_streams(llama_model * model, bool flash) {
    setup s = { /*.unified =*/ false, flash, /*.weights =*/ false, /*.reclaim =*/ true };
    s.n_seq_max = 3;
    const std::string what = s.name();
    context c(model, s);

    const auto alone = [&](llama_seq_id seq, const std::string & when) {
        const sizes size = c.compute();
        plan_counter plans(c);
        bool ok = true;
        for (const int n : { n_ubatch, 1 }) {
            ok = ok && decode(c, { { seq, llama_memory_seq_pos_max(c.mem(), seq) + 1, n } }) == 0;
        }
        check(ok && plans.n == 0 && c.compute() == size, what + when + ": a sequence alone needs no other plan and no more memory");
    };
    alone(0, "");
    alone(1, "");
    if (!c.kv()->supports_compaction()) {
        return;
    }
    check(decode(c, { { 0, n_ubatch + 1, n_prompt - n_ubatch - 1 } }) == 0 && compact(c, s) == n_target, what + ": the compaction works");
    alone(0, ", after a compaction");
    alone(1, ", after a compaction of another one");
}

// Two compacted sequences, with different numbers of tokens or weights in different layers: the graphs of both have memory
void check_two(llama_model * model, const setup & s) {
    struct { int target[2]; bool weights[2]; } cases[] = {
        { { 100, 250 }, { false, false } },
        { { 250, 100 }, { false, false } },
        { { 100, 250 }, { true,  true  } },
        { { 200, 200 }, { true,  false } },
        { { 200, 200 }, { false, true  } },
    };
    for (const auto & t : cases) {
        const std::string what = s.name() + ", " + std::to_string(t.target[0]) + (t.weights[0] ? " (weights)" : "") + " and " +
                std::to_string(t.target[1]) + (t.weights[1] ? " (weights)" : "") + " compacted tokens";
        context c(model, s);
        fill(c);
        for (const llama_seq_id seq : { 0, 1 }) {
            setup s_seq = s;
            s_seq.weights = t.weights[seq];
            check(compact(c, s_seq, seq, t.target[seq]) == t.target[seq], what + ": the compactions work");
        }

        fail_alloc(0, INT_MAX);

        const sizes size = c.compute();
        plan_counter plans(c);
        llama_pos pos[2] = { n_prompt, n_other };
        bool ok = true;
        for (const int n : { 1, 2, 3, 5, 8, 13, n_ubatch, 40, 1 }) {
            for (const llama_seq_id seq : { 0, 1, 1, 0 }) {
                ok = ok && decode(c, { { seq, pos[seq], n } }) == 0;
                pos[seq] += n;
            }
            ok = ok && decode(c, { { 0, pos[0], 1 }, { 1, pos[1], 1 } }) == 0;
            pos[0]++;
            pos[1]++;
        }
        check(ok, what + ": both sequences decode");
        check(c.compute() == size, what + ": they do not make the buffers larger");
        check(plans.n == 0,        what + ": they need no other plan");
        check(n_alloc_failed == 0, what + ": nothing after the compactions allocates memory of the device");

        fail_alloc(INT_MAX, 0);
    }
}

// A setting that changes the graphs gives the context a new scheduler, which has plans and memory for compacted tokens from the start
void check_setting(llama_model * model, const setup & s) {
    struct { const char * name; bool sampler; enum llama_pooling_type pooling; } settings[] = {
        { "embeddings of compacted sequences",      false, LLAMA_POOLING_TYPE_UNSPECIFIED },
        { "mean embeddings of compacted sequences", false, LLAMA_POOLING_TYPE_MEAN },
        { "a sampler for a compacted sequence",     true,  LLAMA_POOLING_TYPE_UNSPECIFIED },
    };
    for (const auto & [name, sampler, pooling] : settings) {
        const std::string what = s.name() + ": " + name;
        llama_sampler_ptr smpl = make_sampler(/*large =*/ false); // more nodes, and no memory
        setup s_cur = s;
        s_cur.pooling = pooling;
        context c(model, s_cur);
        fill(c);
        for (const llama_seq_id seq : { 0, 1 }) {
            GGML_ASSERT(compact(c, s, seq) == n_target);
        }
        if (sampler) {
            GGML_ASSERT(llama_set_sampler(c.ctx.get(), 1, smpl.get()));
        } else {
            llama_set_embeddings(c.ctx.get(), true);
        }

        // the first decode reserves all graphs again
        plan_counter plans(c);
        check(decode(c, { { 1, llama_memory_seq_pos_max(c.mem(), 1) + 1, 1 } }) == 0, what + " work");
        check_fits(c, { 1 }, what);
        check(plans.n == 0, what + " need no other plan");
        if (!sampler) {
            check_fits(c, { 0 }, what);
            check(plans.n == 0, what + " need no other plan for the first one either");
        }
    }
}

// The state of a sequence replaces another one with other compacted tokens: they can take the memory of the old ones, if that fits
void check_replace(llama_model * model, const setup & s) {
    struct kind {
        int  target;
        bool weights;

        bytes               state = {};
        std::vector<logits> ref   = {};
    };
    std::vector<kind> kinds = { { 250, false }, { 200, false }, { 200, true } };
    const auto next = [](const context & c, std::vector<logits> * res) {
        return decode(c, { { 0, llama_memory_seq_pos_max(c.mem(), 0) + 1, 3 } }, res) == 0;
    };
    for (kind & k : kinds) {
        setup s_kind = s;
        s_kind.weights = k.weights;
        context c(model, s);
        fill(c);
        GGML_ASSERT(compact(c, s_kind, 0, k.target) == k.target);
        k.state = c.save(0);
        GGML_ASSERT(next(c, &k.ref));
    }
    for (const kind & from : kinds) {
        for (const kind & to : kinds) {
            const auto name = [](const kind & k) { return std::to_string(k.target) + " compacted tokens" + (k.weights ? " with weights" : ""); };
            const std::string what = s.name() + ": a state with " + name(to) + " after one with " + name(from);

            context c(model, s);
            std::vector<logits> res;
            check(c.load(0, from.state) && next(c, &res) && same(res, from.ref), what + ": the first one works");

            n_bytes_peak = n_bytes;
            const size_t n_bytes_before = n_bytes;
            check(c.load(0, to.state) && next(c, &res) && same(res, to.ref), what + " works");
            check(n_bytes_peak == n_bytes_before || to.target > from.target || to.weights > from.weights, what + " takes no more memory");
        }
    }
}

// A graph is used again as long as its compacted tokens are the same, and gives the logits of a new one
void check_reuse(llama_model * model, const setup & s) {
    const std::string what = s.name();

    const auto run = [&](bool reuse, std::vector<logits> & out) {
        set_env("LLAMA_GRAPH_REUSE_DISABLE", reuse ? "0" : "1");
        context c(model, s);
        set_env("LLAMA_GRAPH_REUSE_DISABLE", "0");
        fill(c);
        GGML_ASSERT(compact(c, s) == n_target);
        llama_memory_seq_cp(c.mem(), 0, 2, -1, -1);

        std::vector<logits> res;
        const auto next = [&](llama_seq_id seq) {
            GGML_ASSERT(decode(c, { { seq, llama_memory_seq_pos_max(c.mem(), seq) + 1, 1 } }, &res) == 0);
            out.push_back(res[0]);
        };
        llama_perf_context_reset(c.ctx.get());
        for (int i = 0; i < 6; ++i) {
            next(0);
        }
        const int n_reused = llama_perf_context(c.ctx.get()).n_reused;

        // the copy has other tokens after these, the third sequence has no compacted ones
        for (const llama_seq_id seq : { 2, 2, 0, 2, 0, 0, 1, 1, 0, 1, 2 }) {
            next(seq);
        }
        // other compacted tokens, as many as before
        if (llama_memory_can_shift(c.mem())) {
            llama_memory_seq_add(c.mem(), 0, -1, -1, 5);
            next(0);
            next(2);
            next(0);
        }
        return n_reused;
    };

    std::vector<logits> with, without;
    const int n_with    = run(true,  with);
    const int n_without = run(false, without);
    check(n_with >= 4 && n_without == 0, what + ": " + std::to_string(n_with) + " of 6 graphs were used again");
    check(same(with, without), what + ": a graph that is used again gives other logits");
}

std::string failures; // how many allocations each kind of operation has

// Runs op() in a new context for each of its allocations, which fails: only that one, or all from that one on. op() returns if it
// worked. after() checks what a failure has left. In the second case the memory is still missing then, and after() gives it back
void for_each_allocation(
        llama_model * model, const setup & s, const std::string & what,
        const std::function<void(const context &)> & before,
        const std::function<bool(const context &)> & op,
        const std::function<void(const context &, bool)> & after) {
    int n = 0;
    for (bool any = true; any && n < 100; ++n) {
        for (const bool all : { false, true }) {
            context c(model, s);
            before(c);

            fail_alloc(n, all ? INT_MAX : 1);
            const bool ok = op(c);
            any = n_alloc_failed > 0;
            if (!any) {
                check(ok, what + " works when no allocation fails");
            } else if (check(!ok, what + " fails without its allocation " + std::to_string(n))) {
                if (!all) {
                    fail_alloc(INT_MAX, 0);
                }
                after(c, all);
            }
            fail_alloc(INT_MAX, 0);
        }
    }
    check(n > 1 && n < 100, what + " allocates memory of the device");
    failures += " " + std::to_string(n - 1);
}

// the next tokens of a sequence
int next(const context & c, llama_seq_id seq, std::vector<logits> * res) {
    return decode(c, { { seq, llama_memory_seq_pos_max(c.mem(), seq) + 1, 3 } }, res);
}

// as long as there is not enough memory, that works or changes nothing
void decode_again(const context & c, llama_seq_id seq, const std::vector<logits> & ref, const std::string & name) {
    std::vector<logits> res;
    const llama_pos pos = llama_memory_seq_pos_max(c.mem(), seq);
    const int ret = next(c, seq, &res);
    fail_alloc(INT_MAX, 0);
    if (ret != 0) {
        check(ret < -1 && llama_memory_seq_pos_max(c.mem(), seq) == pos, name + ": a decode without memory returns an error and changes nothing");
        check(next(c, seq, &res) == 0, name + ": the decode works when there is memory");
    }
    check(same(res, ref), name + ": the decode gives the logits of the reference");
    check_fits(c, { 0, 1 }, name);
}

// a decode of sequence 0 that has to allocate
void check_decode(llama_model * model, const setup & s, const std::string & name, const std::function<void(const context &)> & before) {
    std::vector<logits> ref, res;
    {
        context c(model, s);
        before(c);
        GGML_ASSERT(next(c, 0, &ref) == 0);
    }
    llama_pos pos = -1;
    const auto op = [&](const context & c) {
        pos = llama_memory_seq_pos_max(c.mem(), 0);
        return next(c, 0, &res) == 0;
    };
    for_each_allocation(model, s, name, before, op, [&](const context & c, bool) {
        check(llama_memory_seq_pos_max(c.mem(), 0) == pos, name + " that fails changes nothing");
        decode_again(c, 0, ref, name + " that fails");
    });
}

void check_no_memory(llama_model * model, const setup & s) {
    const std::string what = s.name();

    const auto fill_and_compact = [&](const context & c) {
        fill(c);
        GGML_ASSERT(compact(c, s) == n_target);
    };
    constexpr llama_pos pos_cut = n_target/2; // behind it are compacted tokens and cells
    const auto cut = [&](const context & c) {
        fill_and_compact(c);
        return llama_memory_seq_rm(c.mem(), 0, pos_cut, -1);
    };

    // the references
    std::vector<logits> ref_plain, ref_other, ref_compacted;
    bytes state_0, state_1, compacted, compacted_all;
    bool can_cut = false;
    {
        context c(model, s);
        fill(c);
        state_0 = c.save(0);
        state_1 = c.save(1);
        GGML_ASSERT(next(c, 0, &ref_plain) == 0 && next(c, 1, &ref_other) == 0);
    }
    {
        context c(model, s);
        fill_and_compact(c);
        compacted = c.save(0);
        compacted_all.resize(llama_state_get_size(c.ctx.get()));
        GGML_ASSERT(llama_state_get_data(c.ctx.get(), compacted_all.data(), compacted_all.size()) == compacted_all.size());
        GGML_ASSERT(next(c, 0, &ref_compacted) == 0);
    }
    {
        context c(model, s);
        can_cut = cut(c); // a recurrent state cannot
    }

    {
        const std::string name = what + ": a compaction";
        for_each_allocation(model, s, name, fill, [&](const context & c) { return compact(c, s) == n_target; }, [&](const context & c, bool all) {
            check(!c.kv()->compacted_prefix_enabled(0), name + " that fails leaves no compacted tokens");
            if (all) {
                decode_again(c, 0, ref_plain, name + " that fails");
                return;
            }
            check_fits(c, { 2 }, name + " that fails");
            GGML_ASSERT(llama_memory_seq_rm(c.mem(), 2, -1, -1));
            check(c.save(0) == state_0 && c.save(1) == state_1, name + " that fails leaves the sequences as they were");
            check(compact(c, s) == n_target, name + " works after one that failed");
            decode_again(c, 0, ref_compacted, name + " after one that failed");
        });
    }
    {
        const std::string name = what + ": the load of a state";
        for_each_allocation(model, s, name, fill, [&](const context & c) { return c.load(0, compacted); }, [&](const context & c, bool all) {
            check(!c.kv()->compacted_prefix_enabled(0) && llama_memory_seq_pos_max(c.mem(), 0) == -1, name + " that fails leaves nothing of it");
            if (all) {
                decode_again(c, 1, ref_other, name + " that fails");
                return;
            }
            check(c.save(1) == state_1, name + " that fails leaves the other sequence as it was");
            check(c.load(0, compacted), name + " works after one that failed");
            decode_again(c, 0, ref_compacted, name + " after one that failed");
        });
    }
    {
        const std::string name = what + ": the load of a context";
        const auto load = [&](const context & c) {
            return llama_state_set_data(c.ctx.get(), compacted_all.data(), compacted_all.size()) == compacted_all.size();
        };
        for_each_allocation(model, s, name, fill, load, [&](const context & c, bool) {
            check(llama_memory_seq_pos_max(c.mem(), 0) == -1 && llama_memory_seq_pos_max(c.mem(), 1) == -1, name + " that fails leaves it empty");
            fail_alloc(INT_MAX, 0);
            check(load(c), name + " works after one that failed");
            decode_again(c, 0, ref_compacted, name + " after one that failed");
        });
    }

    // a decode that has to allocate: with larger graphs, and with other compacted tokens
    std::vector<llama_sampler_ptr> samplers; // each one works for a single context
    for (const bool compacted : { true, false }) {
        check_decode(model, s, what + (compacted ? "" : ", no compacted tokens") + ": a decode after a new sampler", [&](const context & c) {
            compacted ? fill_and_compact(c) : fill(c);
            samplers.push_back(make_sampler(/*large =*/ true));
            GGML_ASSERT(llama_set_sampler(c.ctx.get(), 2, samplers.back().get()));
        });
    }
    if (can_cut) {
        check_decode(model, s, what + ": a decode with fewer compacted tokens", [&](const context & c) { cut(c); });
    }
}

struct compaction {
    const char * name;
    bool         decodes; // it generates text or computes the prompt again, and brings the sequence back or removes it

    std::function<bool(const context &)> run;
};

// The methods, the way the server runs them
std::vector<compaction> compactions(const llama_model * model, bool reclaim) {
    // static: MSVC wants to capture other constants in the lambdas below
    static constexpr int         n_keep      = 24; // few, the solver takes long for many
    static constexpr llama_pos   pos1        = n_prompt - n_live;
    static constexpr llama_token first_token = 5;

    std::vector<llama_token> tokens;
    for (llama_pos pos = 0; pos < n_prompt; ++pos) {
        tokens.push_back(make_token(0, pos, llama_vocab_n_tokens(llama_model_get_vocab(model))));
    }

    const auto with_api = [=](llama_compact_method method) {
        return [=](const context & c) {
            llama_compact_params params = llama_compact_default_params();
            params.method             = method;
            params.target_tokens      = n_keep;
            params.live_suffix_tokens = n_live;
            params.reclaim            = reclaim;
            return llama_kv_cache_compact(c.ctx.get(), 0, params) > 0;
        };
    };
    const auto with_cache = [=](const std::function<bool(llama_context *, llama_kv_cache &)> & compact) {
        return [=](const context & c) {
            llama_context  * ctx = c.ctx.get();
            llama_kv_cache & kv  = *c.kv();
            if (!llama_kv_compact_settle_cache(ctx, &kv)) {
                return false;
            }
            new_step = 1;
            if (!compact(ctx, kv)) {
                kv.compacted_prefix_clear(0, true);
                return false;
            }
            new_step = 2;
            if (!llama_kv_compact_put_into_use(ctx, &kv, 0)) {
                return false;
            }
            new_step = 3;
            return !reclaim || kv.compacted_prefix_reclaim_live_kv(0);
        };
    };

    return {
        { "select",     false, with_api(LLAMA_COMPACT_METHOD_SELECT)     },
        { "solver",     false, with_api(LLAMA_COMPACT_METHOD_SOLVER)     },
        { "omp",        false, with_api(LLAMA_COMPACT_METHOD_OMP)        },
        { "nonuniform", false, with_api(LLAMA_COMPACT_METHOD_NONUNIFORM) },
        { "chunked",    false, with_api(LLAMA_COMPACT_METHOD_CHUNKED)    },
        { "self study", true,  with_cache([](llama_context * ctx, llama_kv_cache & kv) {
            llama_kv_compact_self_study_config config;
            config.n_generate  = n_keep/2; // with fewer queries than kept tokens it would be "select"
            config.n_rounds    = 2;
            config.first_token = first_token;
            return kv.compacted_prefix_self_study_from_live_kv(ctx, 0, n_keep, pos1, config);
        }) },
        { "on policy", true, with_cache([](llama_context * ctx, llama_kv_cache & kv) {
            llama_kv_compact_on_policy_config config;
            config.n_generate  = 3;
            config.first_token = first_token;
            return kv.compacted_prefix_iterative_on_policy_from_live_kv(ctx, 0, n_keep, pos1, nullptr, 0, config);
        }) },
        { "sequential on policy", true, with_cache([](llama_context * ctx, llama_kv_cache & kv) {
            llama_kv_compact_sequential_config config;
            config.n_generate_q = 2;
            config.first_token  = first_token;
            return kv.compacted_prefix_sequential_on_policy_from_live_kv(ctx, 0, n_keep, pos1, nullptr, 0, config);
        }) },
        { "context prefill", true, with_cache([tokens](llama_context * ctx, llama_kv_cache & kv) {
            return llama_kv_compact_prefill_q_from_live_kv(ctx, kv, 0, n_keep, pos1, tokens.data(), tokens.size(), {});
        }) },
        // the last one: more cells stay than go, so the reclaim writes some of them where others were
        { "select of the first tokens", false, with_cache([](llama_context *, llama_kv_cache & kv) {
            return kv.compacted_prefix_select_from_live_kv(0, n_keep, n_prompt/3);
        }) },
    };
}

// A compaction also needs memory of the host: for the compacted tokens of all layers, and for the queries that a method captures in all of
// them. In each run one call of operator new fails, or also all calls after it. Nothing above a compaction catches an exception, so it must
// not throw: it fails, and the sequences go on as they were. After the compacted tokens are in use, a reclaim without memory leaves the other
// cells where they are. A method that decodes can also have lost its sequence, or it keeps the result of a step before. The small calls of a
// decode, and of a state that is saved or loaded, end the process as they do for a request. So of its calls only the large ones fail, and a
// few small ones around the decodes: while the context has the callback of the method, and where the sequence is brought back
void check_no_host_memory(llama_model * model, const setup & s, const compaction & method, bool each_step) {
    const std::string name = s.name() + ", " + method.name + " without memory of the host";

    std::vector<logits> ref_other;
    bytes state_0, state_1;
    {
        context c(model, s);
        fill(c);
        state_0 = c.save(0);
        state_1 = c.save(1);
        GGML_ASSERT(next(c, 1, &ref_other) == 0);
    }

    // some of the calls that count: the first ones, the last ones, and others between them
    static int n_added = 0;
    bytes               ref_state;
    std::vector<logits> ref;
    std::vector<std::pair<new_failure, std::string>> failures;
    const auto add_failure = [&](new_failure failure, int i, const std::string & call, bool rest = false) {
        failure.i    = i;
        failure.rest = rest;
        failures.emplace_back(failure, "call " + std::to_string(i) + call + (rest ? " and the rest" : ""));
    };
    const auto add = [&](const new_failure & calls, int n_first, int n_between, int n_last) {
        context c(model, s);
        fill(c);
        fail_new(calls, c.ctx.get());
        const bool ok    = method.run(c);
        const int  n_all = n_new;
        fail_new({});
        ref_state = c.save(0);
        check(ok && next(c, 0, &ref) == 0, name + ": works when no allocation fails");

        const int n_rest = n_all - n_first - n_last;
        if (n_rest < n_between) {
            std::printf("%s: skipped, the library has an operator new of its own\n", name.c_str());
            return;
        }
        const std::string call = " of " + std::to_string(n_all) + (calls.step > 0 ? " of step " + std::to_string(calls.step) : "");
        for (int i = 1; i <= n_first; ++i) {
            add_failure(calls, i, call);
        }
        for (int i = 0; i < n_between; ++i) {
            add_failure(calls, 1 + n_first + (n_added*7 + i*n_rest)/n_between % n_rest, call, /*rest =*/ i % 2 == 1);
        }
        for (int i = n_all; i > n_all - n_last; --i) {
            add_failure(calls, i, call);
        }
        if (n_first > 0) {
            add_failure(calls, 1, call, /*rest =*/ true);
        }
        n_added++;
    };
    if (each_step) {
        for (int step = 1; step <= 3; ++step) {
            add({ 0, 0, step }, 2, 3, 3);
        }
    } else {
        add({ 0, method.decodes ? size_t(64*1024) : 0 }, 0, 4, 2);
    }
    if (method.decodes && !failures.empty()) {
        new_failure calls;
        calls.when = new_failure::WITH_CALLBACK;
        for (int i = 1; i <= 3; ++i) { // the batch of the first decode has three arrays
            add_failure(calls, i, " with the callback");
        }
        add_failure(calls, 1, " with the callback", /*rest =*/ true);

        if (const context c(model, s); c.kv() == c.mem()) { // other memories load a state there
            calls.when = new_failure::AFTER_CALLBACK;
            for (int i = 1; i <= 4; ++i) {
                add_failure(calls, i, " after the callback");
            }
            add_failure(calls, 1, " after the callback", /*rest =*/ true);
        }
    }

    for (const auto & [failure, call] : failures) {
        const std::string what = name + ", " + call;

        context c(model, s);
        fill(c);
        bool ok    = false;
        bool threw = false;
        fail_new(failure, c.ctx.get());
        try {
            ok = method.run(c);
        } catch (const std::exception &) {
            threw = true;
        }
        const int n_failing = n_new_failed;
        fail_new({});

        check(failure.rest ? n_failing > 0 : n_failing == 1, what + ": fails");
        check(!threw,         what + ": no exception leaves the compaction");
        check(c.ctx->get_cparams().cb_eval == nullptr, what + ": no callback stays in the context");

        check(c.save(1) == state_1, what + ": the other sequence is as it was");
        std::vector<logits> res;
        if (!ok) {
            check(!c.kv()->compacted_prefix_enabled(0), what + ": a compaction that fails leaves no compacted tokens");
            if (method.decodes && llama_memory_seq_pos_max(c.mem(), 0) == -1) {
                GGML_ASSERT(decode(c, { { 0, 0, n_prompt } }) == 0);
            } else {
                check(c.save(0) == state_0, what + ": a compaction that fails leaves the sequence as it was");
            }
            check(method.run(c), what + ": the next one works");
        }
        if (!method.decodes) {
            check(c.save(0) == ref_state, what + ": the cells and the compacted tokens are the ones of the reference");
        }
        check(next(c, 0, &res) == 0, what + ": a decode after it works");
        if (!ok || !method.decodes) {
            check(same(res, ref), what + ": the decode gives the logits of the reference");
        }
        check(next(c, 1, &res) == 0 && same(res, ref_other), what + ": a decode of the other sequence gives its logits");
    }
}

// "select" runs with each of the four caches, the other methods with one of them, and with another one for the next model
void check_no_host_memory(llama_model * model, const setup & s) {
    const std::vector<compaction> methods = compactions(model, s.reclaim);
    for (size_t i = 0; i + 1 < methods.size(); ++i) {
        if (i == 0 || (i + model->arch) % 4 == size_t(2*s.unified + s.flash)) {
            check_no_host_memory(model, s, methods[i], /*each_step =*/ false);
        }
    }
    if (!s.unified) {
        // the reclaim moves the cells. Those of V need more memory than those of K
        setup s_move = s;
        s_move.type_k = GGML_TYPE_Q8_0;
        check_no_host_memory(model, s_move, methods.back(), /*each_step =*/ true);
    }
}

// A decode that needs more memory than was reserved, and does not get it, leaves no compute buffer. The next graph gets one of its own
// size, and the plans that were saved are for a larger one.
// With a K-shift before the decode, the reservation after the shift needs the memory. If a second try works, so does the decode, and
// there is a buffer for everything that follows. The decode alone does not reserve that much: it can be a small one
void check_grow(llama_model * model, const setup & s) {
    struct failure {
        std::string what;
        bool        shift;   // a K-shift before the decode
        int         n_large; // graphs that need more memory
        int         n_fail;  // allocations that fail
        bool        ok;      // the decode works
    };
    const std::vector<failure> failures = {
        { "no failure",                                                       false, 0,       0,       true  },
        { "a decode fails once",                                              false, INT_MAX, 1,       false },
        { "a decode fails",                                                   false, INT_MAX, INT_MAX, false },
        { "a reservation after a K-shift fails",                              true,  INT_MAX, INT_MAX, false },
        { "a reservation after a K-shift fails once",                         true,  INT_MAX, 1,       true  },
        { "a reservation after a K-shift fails once, before a small decode",  true,  1,       1,       true  },
    };

    std::vector<std::vector<logits>> ref;
    for (const failure & cur : failures) {
        const std::string name = s.name() + ", more memory than was reserved, " + cur.what;

        int n_large = 0;
        llama_sampler_ptr smpl = make_sampler(&n_large);
        context c(model, s);
        if (cur.shift && !llama_memory_can_shift(c.mem())) {
            continue;
        }
        fill(c);
        GGML_ASSERT(compact(c, s) == n_target);
        GGML_ASSERT(llama_set_sampler(c.ctx.get(), 1, smpl.get()));
        GGML_ASSERT(next(c, 1, nullptr) == 0);

        if (cur.n_fail > 0) {
            const llama_pos pos = llama_memory_seq_pos_max(c.mem(), 0);
            if (cur.shift) {
                llama_memory_seq_add(c.mem(), 1, -1, -1, 7);
            }
            n_large = cur.n_large;
            fail_alloc(0, cur.n_fail);
            const int ret = decode(c, { { 1, llama_memory_seq_pos_max(c.mem(), 1) + 1, 1 } });
            check(n_alloc_failed > 0,                          name + ": an allocation fails");
            check(cur.ok ? ret == 0 : ret < -1,                name + ": the decode returns " + (cur.ok ? "0" : "an error"));
            check(llama_memory_seq_pos_max(c.mem(), 0) == pos, name + ": the other sequence is as it was");
            n_large = 0;
        }

        // after a decode that worked there is a buffer for all of them, else the next one makes it
        fail_alloc(cur.ok ? 0 : INT_MAX, cur.ok ? INT_MAX : 0);

        // the small graphs first, with and without compacted tokens
        std::vector<std::vector<logits>> all;
        bool ok = true;
        for (const int n : { 1, s.n_ubatch, 40, 1 }) {
            all.emplace_back();
            ok = ok && decode(c, { { 0, llama_memory_seq_pos_max(c.mem(), 0) + 1, n } }, &all.back()) == 0;
            // of sequence 2, which is empty: a recurrent state cannot go back after a decode that failed
            ok = ok && decode(c, { { 2, llama_memory_seq_pos_max(c.mem(), 2) + 1, n } }) == 0;
        }
        check(ok && n_alloc_failed == 0, name + ": the next decodes work" + (cur.ok ? ", and do not allocate" : ""));
        if (ref.empty()) {
            ref = all;
        }
        bool ok_logits = ok;
        for (size_t i = 0; ok_logits && i < all.size(); ++i) {
            ok_logits = same(all[i], ref[i]);
        }
        check(ok_logits, name + ": the next decodes give the logits of the reference");
        check_fits(c, { 0, 2 }, name);
    }
}

// The K-shift of quantized cells needs their K in full precision. If it fails, a decode must not go on with the old positions
void check_shift(llama_model * model, bool unified) {
    setup s = { unified, /*.flash =*/ true, /*.weights =*/ false, /*.reclaim =*/ true };
    s.type_k   = GGML_TYPE_Q8_0;
    s.n_ubatch = 16; // small graphs
    if (model->hparams.rope_type == LLAMA_ROPE_TYPE_NONE || !llama_memory_can_shift(context(model, s).mem())) {
        return; // the K do not depend on the position, or stay where they are
    }
    const std::string name = s.name() + ", quantized K: a decode after a K-shift";
    const auto shift = [&](const context & c) {
        fill(c);
        llama_memory_seq_add(c.mem(), 0, -1, -1, 7);
    };
    check_decode(model, s, name, shift);

    // without its cells, the shift is not tried again
    context c(model, s);
    shift(c);
    fail_alloc(0, 1);
    check(decode(c, { { 0, n_prompt + 7, 1 } }) != 0, name + " fails without memory");
    fail_alloc(INT_MAX, 0);
    llama_memory_clear(c.mem(), true);
    check(decode(c, { { 0, 0, 1 } }) == 0, name + " that fails, and a clear: a decode works");
    check_fits(c, { 0, 1 }, name + " that fails, and a clear");
}

// A model with large experts, which are on the CPU
llama_model_ptr make_moe_model(ggml_backend_dev_t * devices) {
    gguf_context_ptr meta(gguf_init_empty());
    const auto key = [](const char * name) { return std::string("qwen3moe.") + name; };
    const auto u32 = [&](const char * name, uint32_t value) { gguf_set_val_u32(meta.get(), key(name).c_str(), value); };
    gguf_set_val_str(meta.get(), "general.architecture", "qwen3moe");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");
    u32("vocab_size",                 128);
    u32("context_length",             4096);
    u32("embedding_length",           128);
    u32("feed_forward_length",        192);
    u32("block_count",                4);
    u32("attention.head_count",       8);
    u32("attention.head_count_kv",    8);
    u32("attention.key_length",       64);
    u32("attention.value_length",     64);
    u32("expert_feed_forward_length", 192);
    u32("expert_count",               64);
    u32("expert_used_count",          2);
    gguf_set_val_f32(meta.get(), key("attention.layer_norm_rms_epsilon").c_str(), 1e-5f);

    const auto set_data = [](ggml_tensor * t, void *) {
        std::mt19937 rng(std::hash<std::string>{}(t->name));
        std::normal_distribution<float> normal(0.0f, 0.1f);
        std::vector<float> data(ggml_nelements(t));
        for (float & x : data) {
            x = normal(rng);
        }
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    };
    const llama_model_tensor_buft_override overrides[] = { llm_ffn_exps_cpu_override(), { nullptr, nullptr } };
    llama_model_params mparams = llama_model_default_params();
    mparams.devices               = devices;
    mparams.tensor_buft_overrides = overrides;
    return llama_model_ptr(llama_model_init_from_user(meta.get(), set_data, nullptr, mparams));
}

int n_banks_moved = 0; // warnings of the MoE cache

// The MoE cache takes what the small ubatches leave of the compute buffer. The large ones need most of it for the experts that they
// copy to the device, so they do not need more with compacted tokens. The small ones do
void check_moe_cache(llama_model * model, const setup & s) {
    const std::string what = s.name() + ", MoE cache";
    n_banks_moved = 0;

    std::vector<logits> ref;
    for (const bool cache : { false, true }) {
        setup s_cache = s;
        s_cache.moe_cache = cache ? 6*1024*1024 : 0; // 20 experts
        context c(model, s_cache);
        const auto info = llama_test_get_moe_cache_borrow_info(c.ctx.get(), test_device());
        if (cache && !check(info.n_layers > 0 && info.n_tokens == n_small, what + " uses the compute buffer")) {
            return;
        }

        fill(c);
        std::vector<logits> all, res;
        const auto next = [&](std::vector<llama_seq_id> seqs, int n) {
            std::vector<part> parts;
            for (const llama_seq_id seq : seqs) {
                parts.push_back({ seq, llama_memory_seq_pos_max(c.mem(), seq) + 1, n });
            }
            if (decode(c, parts, &res) != 0) {
                return false;
            }
            all.insert(all.end(), res.begin(), res.end());
            return true;
        };
        bool ok = next({ 0 }, 1) && next({ 1 }, 3) && next({ 0 }, 2);
        ok = ok && compact(c, s) == n_target;

        fail_alloc(0, INT_MAX);
        for (const int n : { 1, 1, 2, n_small/2, n_small, 1, s.n_ubatch, 1, n_small, 1 }) {
            ok = ok && next({ 0 }, n) && next({ 1 }, n) && next({ 0 }, 1) && (n > n_small/2 || next({ 0, 1 }, n));
        }
        // the graph joins the compacted tokens with all cells up to the last one in use, so until the cache is full
        for (const int n : { s.n_ubatch, n_small, 1 }) {
            while (ok && next({ 0 }, n)) {}
        }
        check(ok && n_alloc_failed == 0, what + (cache ? "" : " off") + ": nothing after the compaction allocates memory of the device");
        fail_alloc(INT_MAX, 0);

        if (cache) {
            check(same(all, ref), what + " changes no logits");
            check(n_banks_moved == 0, what + ": the experts in the compute buffer moved, and no large ubatch or compaction was the reason");
        } else {
            ref = all;
        }
    }
}

// an encode that has to allocate
void check_encode(llama_model * model) {
    const setup s = { /*.unified =*/ true, /*.flash =*/ true, /*.weights =*/ false, /*.reclaim =*/ false };
    context c(model, s);

    const auto encode = [&](int n) {
        common_batch batch(c.ctx.get());
        for (int i = 0; i < n; ++i) {
            batch.add(5 + i, i, 0, true);
        }
        return llama_process(c.ctx.get(), LLAMA_PROCESS_TYPE_ENCODE, batch.get());
    };
    check(encode(8) == 0, "an encode works");

    llama_sampler_ptr sampler = make_sampler(/*large =*/ true);
    GGML_ASSERT(llama_set_sampler(c.ctx.get(), 0, sampler.get()));
    fail_alloc(0, INT_MAX);
    check(encode(8) < -1 && n_alloc_failed > 0, "an encode without memory returns an error");
    fail_alloc(INT_MAX, 0);
    check(encode(8) == 0, "the encode works when there is memory");
}

} // namespace

int main(int argc, char ** argv) {
    llama_backend_init();
    llama_log_set([](ggml_log_level, const char * text, void *) { // the failures log errors
        n_banks_moved += std::strstr(text, "the MoE cache banks moved") != nullptr; // without operator new
    }, nullptr);

    ggml_backend_dev_t test_devices[] = { test_device(), nullptr };

    // where a backend for BLAS takes the large ubatches of the layers on the CPU, they do not go to the device
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            dev->iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor *) { return false; };
        }
    }

    if (argc < 2) {
        llama_model_ptr model = make_moe_model(test_devices);
        GGML_ASSERT(model);
        for (const bool unified : { true, false }) {
            for (const bool flash : { true, false }) {
                for (const bool weights : { false, true }) {
                    check_moe_cache(model.get(), { unified, flash, weights, /*.reclaim =*/ true });
                }
            }
        }
        std::printf("  %d checks, %d failed\n", n_checks, n_failed);
    }

    const bool only_random = argc > 1 && std::string(argv[1]) == "--random";
    if (only_random && argc < 5) {
        std::fprintf(stderr, "usage: %s --random <contexts> <first seed> <model>...\n", argv[0]);
        return 1;
    }
    const int      n_random    = only_random ? std::atoi(argv[2]) : 20;
    const uint32_t seed_random = only_random ? std::atoi(argv[3]) : 1;

    for (int i = only_random ? 4 : 1; i < argc; ++i) {
        llama_model_params mparams = llama_model_default_params();
        llama_model_ptr model(llama_model_load_from_file(argv[i], mparams));
        mparams.devices = test_devices;
        llama_model_ptr model_test(llama_model_load_from_file(argv[i], mparams));
        // The devices take over large ubatches of the layers on the CPU, but not the outputs of the last layer if they are few
        llama_model_ptr models_part[3]; // by n_gpu_layers
        for (const int n : { 0, 1, 2 }) {
            mparams.n_gpu_layers = n;
            models_part[n].reset(llama_model_load_from_file(argv[i], mparams));
        }
        if (!model || !model_test || !models_part[0] || !models_part[1] || !models_part[2]) {
            std::fprintf(stderr, "failed to load %s\n", argv[i]);
            return 1;
        }
        std::printf("%s\n", argv[i]);
        n_checks = 0;
        largest_diff      = 0.0f;
        largest_diff_test = 0.0f;
        failures.clear();
        const int n_failed_before = n_failed;

        const auto check_random_contexts = [&]() {
            int n_plans[2] = { 0, 0 };
            for (int k = 0; k < n_random; ++k) {
                llama_model * const models_random[] = { models_part[0].get(), models_part[1].get(), models_part[2].get(), model.get(), model_test.get() };
                const uint32_t seed = seed_random + k;
                const int      i_m  = seed % 5;
                takes_all_ops = i_m < 3 && seed / 5 % 2 == 1;
                n_plans[takes_all_ops] += check_random(models_random[i_m], /*on_test_device =*/ i_m != 3, i_m < 3 ? i_m : -1, seed);
            }
            takes_all_ops = false;
            std::printf("  %d random contexts from seed %u on: %d new plans (%d where the device takes all operations), "
                    "logits off by up to %.1e of the largest one, %.1e on the test device\n",
                    n_random, seed_random, n_plans[0], n_plans[1], largest_diff, largest_diff_test);
        };
        if (only_random) {
            if (model->pos_embd != nullptr) {
                std::printf("  has embeddings for the first %d positions only\n", llama_model_n_ctx_train(model.get()));
            } else if (!llama_model_has_decoder(model.get()) || !context(model.get(), { true, true, false, true }).kv()) {
                std::printf("  no decoder with a KV cache\n");
            } else if (!context(model.get(), { true, true, false, true }).kv()->supports_compaction()) {
                std::printf("  cannot be compacted\n");
            } else {
                if (model->arch == LLM_ARCH_GEMMA4) {
                    for (const bool all_ops : { false, true }) {
                        takes_all_ops = all_ops;
                        for (const int n : { 0, 1, 2 }) {
                            check_outputs(models_part[n].get(), n, /*flash =*/ n != 2);
                        }
                    }
                    takes_all_ops = false;
                }
                check_random_contexts();
                std::printf("  %d checks, %d failed\n", n_checks, n_failed - n_failed_before);
            }
            continue;
        }

        if (!model->hparams.causal_attn) { // for encodes, it cannot be compacted
            check_encode(model_test.get());
            std::printf("  %d checks, %d failed\n", n_checks, n_failed - n_failed_before);
            continue;
        }
        for (const bool flash : { true, false }) {
            check_three_streams(model_test.get(), flash);
            check_three_streams(model.get(),      flash); // can have operations that the test device lacks, for Kimi Linear a fused one
        }
        if (!context(model.get(), { true, true, false, true }).kv()->supports_compaction()) {
            std::printf("  %d checks, %d failed, cannot be compacted\n", n_checks, n_failed - n_failed_before);
            continue;
        }

        for (const bool unified : { true, false }) {
            for (llama_model * m : { model.get(), model_test.get() }) {
                size_t growth[2][2];
                for (const bool flash : { true, false }) {
                    for (const bool weights : { false, true }) {
                        const setup s = { unified, flash, weights, /*.reclaim =*/ true };
                        growth[flash][weights] = check_growth(m, s);
                        check(growth[flash][weights] > 0, s.name() + ": the graphs with compacted tokens need more memory");
                        check_reuse(m, s);
                    }
                }
                // KQ has a row for each token and head, and the weights have one for each head
                const size_t size_kq = sizeof(float)*n_target*n_ubatch*m->hparams.n_head();
                std::printf("  %s, %s: %.2f MiB more after a compaction, %.2f MiB with weights, one row for each token would be %.2f MiB\n",
                        unified ? "one stream" : "one stream per sequence", m == model.get() ? "default device" : "test device",
                        growth[false][false]/1024.0/1024.0, growth[false][true]/1024.0/1024.0, size_kq/1024.0/1024.0);
                // a GPU that can add but not compute a softmax gets the logits only to add the weights, which takes more memory
                check(m == model.get() || growth[false][true] <= growth[false][false] + size_kq/4, "the weights take one row for each layer");

                // a ubatch without n_copied tokens for each sequence: the graph of all sequences has no copies, the one of a single one has
                static_assert((n_small + 1)/n_seq_max < n_copied && n_small + 1 >= n_copied);
                for (const bool weights : { false, true }) {
                    const setup s = { unified, /*.flash =*/ true, weights, /*.reclaim =*/ true, GGML_TYPE_F16, n_small + 1 };
                    check_growth(m, s);
                    check_full  (m, s);
                }
            }
            for (const bool flash : { true, false }) {
                setup s = { unified, flash, /*.weights =*/ false, /*.reclaim =*/ true };
                s.parts = flash == unified;
                check_two(model_test.get(), s);
                s.parts = true;
                for (const bool weights : { false, true }) {
                    s.weights = weights;
                    check_growth(model_test.get(), s);
                }
                s.parts = false;
                for (const bool weights : { false, true }) {
                    s.weights = weights;
                    check_setting(model_test.get(), s);
                    check_full   (model_test.get(), s);
                }
                check_replace(model_test.get(), s);
                check_grow   (model_test.get(), s);
                // half of the combinations: every pair of two settings is there
                for (const bool weights : { false, true }) {
                    s.weights      = weights;
                    s.n_gpu_layers = flash == weights ? 1 : 2;
                    for (const int n_ubatch : { ::n_ubatch, n_small + 1 }) {
                        s.n_ubatch = n_ubatch;
                        check_growth (models_part[s.n_gpu_layers].get(), s);
                        check_full   (models_part[s.n_gpu_layers].get(), s);
                        check_setting(models_part[s.n_gpu_layers].get(), s);
                    }
                }
                check_no_memory(model_test.get(), { unified, flash, /*.weights =*/ flash == unified, /*.reclaim =*/ flash });
                check_no_host_memory(model_test.get(), { unified, flash, /*.weights =*/ false, /*.reclaim =*/ true });
                setup s_many = { unified, flash, /*.weights =*/ flash, /*.reclaim =*/ true };
                s_many.n_gpu_layers = unified ? 2 : 1; // with 2, a layer with attention is on the device for all ubatches
                s_many.n_seq_max    = n_small + 9;
                check_many(models_part[s_many.n_gpu_layers].get(), s_many);
            }
            check_shift(model_test.get(), unified);
        }
        check_embeddings(models_part[1].get(), /*on_test_device =*/ true,   1);
        check_embeddings(model.get(),          /*on_test_device =*/ false, -1);
        check_random_contexts();
        std::printf("  allocations that failed, for each operation:%s\n", failures.c_str());
        std::printf("  %d checks, %d failed\n", n_checks, n_failed - n_failed_before);
    }

    llama_backend_free();

    std::printf("%s\n", n_failed == 0 ? "PASSED" : "FAILED");
    return n_failed == 0 ? 0 : 1;
}
