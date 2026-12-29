// The CPU backend has other kernels for weights in special buffer types: AMX, CPU_REPACK and others, depending on the processor.
// Multiplies one or several matrices in one tensor by such weights and compares the results with those of the same weights in a normal
// buffer. With AMX, the second matrix and all after it were written behind the end of the result, and read the weights behind their end,
// and with weights of a single block for each row the result was added to what the memory had before

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr float guard_value = 1234.5f;

std::vector<float> random_values(int64_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> res(n);
    for (float & x : res) {
        x = float(rng() % 20001)/10000.0f - 1.0f;
    }
    return res;
}

std::vector<float> get_values(const ggml_tensor * t) {
    std::vector<float> res(ggml_nelements(t));
    ggml_backend_tensor_get(t, res.data(), 0, ggml_nbytes(t));
    return res;
}

// returns 0: passed, 1: failed, -1: the buffer type has no kernel for this
int check(ggml_backend_t backend, ggml_backend_buffer_type_t buft, ggml_type type, int64_t n_in, int64_t n_rows, int64_t ne1, int64_t ne2) {
    ggml_init_params params = { /*.mem_size =*/ 16*ggml_tensor_overhead() + ggml_graph_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context_ptr ctx(ggml_init(params));

    // with room for as many matrices behind the weights, so that a kernel that reads there gets other values and does not stop the test
    ggml_tensor * w    = ggml_new_tensor_2d(ctx.get(), type, n_in, n_rows);
    const size_t  size = ggml_backend_buft_get_alloc_size(buft, w);
    ggml_backend_buffer_ptr buf_w(ggml_backend_buft_alloc_buffer(buft, size*(ne2 + 1)));
    GGML_ASSERT(buf_w);
    ggml_backend_buffer_clear(buf_w.get(), 0);
    ggml_backend_buffer_set_usage(buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    GGML_ASSERT(ggml_backend_tensor_alloc(buf_w.get(), w, ggml_backend_buffer_get_base(buf_w.get())) == GGML_STATUS_SUCCESS);

    ggml_tensor * w_ref   = ggml_new_tensor_2d(ctx.get(), type, n_in, n_rows);
    ggml_tensor * x       = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_in, ne1, ne2);
    ggml_tensor * res_ref = ggml_mul_mat(ctx.get(), w_ref, x);
    ggml_tensor * res     = ggml_mul_mat(ctx.get(), w,     x);
    ggml_tensor * guard   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4*ggml_nelements(res)); // lies behind the result
    if (!ggml_backend_supports_op(backend, res)) {
        return -1;
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);
    GGML_ASSERT((char *) guard->data >= (char *) res->data + ggml_nbytes(res));

    const std::vector<float> w_values = random_values(ggml_nelements(w), 1);
    const std::vector<float> x_values = random_values(ggml_nelements(x), 2);
    std::vector<uint8_t> w_data(ggml_nbytes(w));
    ggml_quantize_chunk(type, w_values.data(), w_data.data(), 0, n_rows, n_in, nullptr);
    ggml_backend_tensor_set(w,     w_data.data(),   0, w_data.size());
    ggml_backend_tensor_set(w_ref, w_data.data(),   0, w_data.size());
    ggml_backend_tensor_set(x,     x_values.data(), 0, ggml_nbytes(x));
    const std::vector<float> guard_values(ggml_nelements(guard), guard_value);
    ggml_backend_tensor_set(guard, guard_values.data(), 0, ggml_nbytes(guard));
    const std::vector<float> old_values(ggml_nelements(res), NAN); // must not matter
    ggml_backend_tensor_set(res, old_values.data(), 0, ggml_nbytes(res));

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, res_ref);
    ggml_build_forward_expand(gf, res);
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    const std::vector<float> values     = get_values(res);
    const std::vector<float> values_ref = get_values(res_ref);
    double diff = 0.0;
    double sum  = 0.0;
    for (size_t i = 0; i < values.size(); ++i) {
        diff += std::pow(values[i] - values_ref[i], 2);
        sum  += std::pow(values_ref[i], 2);
    }
    const bool is_same  = diff <= 1e-5*sum; // not for a NaN
    const bool in_place = get_values(guard) == guard_values;
    if (!is_same || !in_place) {
        std::printf("  FAIL: %s, %s weights of %lld x %lld, input of %lld x %lld x %lld: %s%s, squared error %.2e\n",
                ggml_backend_buft_name(buft), ggml_type_name(type), (long long) n_in, (long long) n_rows,
                (long long) n_in, (long long) ne1, (long long) ne2,
                is_same ? "right values" : "other values", in_place ? "" : ", and something behind the result has changed", diff/sum);
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    ggml_backend_load_all();

    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(dev);
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));

    auto * get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t * bufts = get_extra_bufts ? get_extra_bufts(dev) : nullptr;
    if (!bufts || !*bufts) {
        std::printf("no special buffer types\n");
        return 0;
    }

    int n_failed = 0;
    for (; *bufts; ++bufts) {
        int n_checks = 0;
        for (const ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS })
        for (const int64_t n_in : { 32, 64, 256, 512 }) // a single block for each row, and more
        for (const int64_t n_rows : { 32, 64, 160 })
        for (const int64_t ne1 : { 1, 3, 40, 60 })
        for (const int64_t ne2 : { 1, 2, 5 }) { // not a fourth dimension: CPU_REPACK stops at it
            if (n_in % ggml_blck_size(type) != 0) {
                continue;
            }
            const int res = check(backend.get(), *bufts, type, n_in, n_rows, ne1, ne2);
            n_checks += res >= 0;
            n_failed += res == 1;
        }
        std::printf("%s: %d checks\n", ggml_backend_buft_name(*bufts), n_checks);
    }
    std::printf("%d failed\n", n_failed);
    return n_failed > 0 ? 1 : 0;
}
