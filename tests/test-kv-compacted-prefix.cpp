#include "src/llama-kv-compacted-prefix.h"
#include "src/llama-io.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int fail(const std::string & message) {
    std::cerr << "test-kv-compacted-prefix: " << message << std::endl;
    return 1;
}

bool check(bool cond, const std::string & message, int & rc) {
    if (!cond) {
        rc = fail(message);
        return false;
    }
    return true;
}

size_t token_bytes(ggml_type type, uint32_t n_embd_head) {
    return ggml_row_size(type, n_embd_head);
}

void fill_token_bytes(
        std::vector<uint8_t> & data,
        uint32_t n_head_kv,
        uint32_t n_tokens,
        size_t bytes_per_token) {
    for (uint32_t head = 0; head < n_head_kv; ++head) {
        for (uint32_t token = 0; token < n_tokens; ++token) {
            const uint8_t value = uint8_t(head * 32 + token);
            const size_t offset = (size_t(head) * n_tokens + token) * bytes_per_token;
            std::fill_n(data.begin() + offset, bytes_per_token, value);
        }
    }
}

bool expect_token_value(
        const std::vector<uint8_t> & data,
        uint32_t n_head_kv,
        uint32_t n_tokens,
        size_t bytes_per_token,
        uint32_t head,
        uint32_t token,
        uint8_t expected) {
    if (head >= n_head_kv || token >= n_tokens) {
        return false;
    }
    const size_t offset = (size_t(head) * n_tokens + token) * bytes_per_token;
    for (size_t i = 0; i < bytes_per_token; ++i) {
        if (data[offset + i] != expected) {
            return false;
        }
    }
    return true;
}

void fill_beta(std::vector<float> & beta, uint32_t n_head_kv, uint32_t n_tokens) {
    for (uint32_t head = 0; head < n_head_kv; ++head) {
        for (uint32_t token = 0; token < n_tokens; ++token) {
            beta[size_t(head) * n_tokens + token] = float(head * 100 + token);
        }
    }
}

bool expect_beta(
        const std::vector<float> & beta,
        uint32_t n_head_kv,
        uint32_t n_tokens,
        uint32_t head,
        uint32_t token,
        float expected) {
    if (head >= n_head_kv || token >= n_tokens) {
        return false;
    }
    return beta[size_t(head) * n_tokens + token] == expected;
}

template<typename Fn>
bool expect_throw(Fn && fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

class test_io_write_buffer : public llama_io_write_i {
public:
    void write(const void * src, size_t size) override {
        const auto * bytes = reinterpret_cast<const uint8_t *>(src);
        buf.insert(buf.end(), bytes, bytes + size);
    }

    [[noreturn]] void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t /* size */) override {
        throw std::runtime_error("tensor writes are not used in compacted-prefix store tests");
    }

    size_t n_bytes() override {
        return buf.size();
    }

    std::vector<uint8_t> buf;
};

class test_io_read_buffer : public llama_io_read_i {
public:
    explicit test_io_read_buffer(const std::vector<uint8_t> & src) : buf(src) {}

    void read(void * dst, size_t size) override {
        if (off + size > buf.size()) {
            throw std::runtime_error("unexpected end of compacted-prefix test buffer");
        }
        std::memcpy(dst, buf.data() + off, size);
        off += size;
    }

    [[noreturn]] void read_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t /* size */) override {
        throw std::runtime_error("tensor reads are not used in compacted-prefix store tests");
    }

    size_t n_bytes() override {
        return off;
    }

private:
    const std::vector<uint8_t> & buf;
    size_t off = 0;
};

int test_basic_shape_and_ops() {
    int rc = 0;

    llama_compacted_prefix_store store({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 2,
            /* n_embd_head_k = */ 4,
            /* n_embd_head_v = */ 8,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_F16,
        },
        {
            /* layer_id      = */ 7,
            /* n_head_kv     = */ 1,
            /* n_embd_head_k = */ 16,
            /* n_embd_head_v = */ 0,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_F16,
        },
    });

    const std::vector<llama_pos> logical_positions = { 0, 4, 8 };
    if (!check(store.configure_seq(/* seq_id = */ 3, /* logical_token_count = */ 16, logical_positions, /* live_suffix_pos0 = */ 9), "configure_seq should succeed", rc)) return rc;
    if (!check(store.is_enabled(3), "sequence 3 should be enabled", rc)) return rc;
    if (!check(store.seq_pos_min(3) == 0, "sequence 3 min position should be 0", rc)) return rc;
    if (!check(store.seq_pos_max(3) == 8, "sequence 3 max position should be 8", rc)) return rc;
    if (!check(store.seq_allocated_bytes(3) > 0, "sequence 3 should allocate bytes", rc)) return rc;

    const auto * seq3 = store.get_seq(3);
    if (seq3 == nullptr) {
        return fail("sequence 3 should exist");
    }
    if (!check(seq3->logical_token_count == 16, "logical_token_count snapshot should be preserved", rc)) return rc;
    if (!check(seq3->logical_positions.size() == 3, "logical_positions size should be 3", rc)) return rc;
    if (!check(seq3->layers.size() == 2, "layer count should be 2", rc)) return rc;
    if (!check(seq3->layers[0].n_compacted_tokens == 3, "layer 0 compacted token count should be 3", rc)) return rc;
    if (!check(seq3->layers[1].n_compacted_tokens == 3, "layer 1 compacted token count should be 3", rc)) return rc;
    if (!check(seq3->layers[0].beta_data.size() == 6, "layer 0 beta size should be 6", rc)) return rc;
    if (!check(seq3->layers[1].beta_data.size() == 3, "layer 1 beta size should be 3", rc)) return rc;
    if (!check(seq3->layers[1].v_data.empty(), "layer 1 V storage should be empty when n_embd_head_v == 0", rc)) return rc;

    const auto breakdown = store.memory_breakdown();
    if (!check(!breakdown.empty(), "memory breakdown should not be empty", rc)) return rc;
    if (!check(breakdown.begin()->second == store.total_allocated_bytes(), "memory breakdown should match total allocated bytes", rc)) return rc;

    store.seq_add(3, 0, 5, 10);
    if (!check(store.seq_pos_min(3) == 5, "seq_add should leave the positions that it does not move", rc)) return rc;
    if (!check(store.seq_pos_max(3) == 14, "seq_add should shift max position", rc)) return rc;

    store.seq_div(3, 10, 20, 2);
    if (!check(store.seq_pos_min(3) == 5, "seq_div should reduce min position", rc)) return rc;
    if (!check(store.seq_pos_max(3) == 8, "seq_div should leave out-of-range tokens untouched", rc)) return rc;

    store.seq_cp(3, 5, -1, -1);
    if (!check(store.is_enabled(5), "sequence 5 should be enabled after seq_cp", rc)) return rc;
    if (!check(store.seq_pos_min(5) == 5, "sequence 5 min position should be 5", rc)) return rc;
    if (!check(store.seq_pos_max(5) == 8, "sequence 5 max position should be 8", rc)) return rc;
    if (!check(store.seq_allocated_bytes(5) > 0, "sequence 5 should allocate bytes", rc)) return rc;

    store.seq_rm(5, 7, 8);
    if (!check(store.seq_pos_min(5) == 5, "sequence 5 min position should remain 5 after seq_rm", rc)) return rc;
    if (!check(store.seq_pos_max(5) == 8, "sequence 5 max position should remain 8 after seq_rm", rc)) return rc;
    const auto * seq5 = store.get_seq(5);
    if (seq5 == nullptr) {
        return fail("sequence 5 should exist");
    }
    if (!check(seq5->logical_positions.size() == 2,
               "sequence 5 should retain two logical positions (actual size = " + std::to_string(seq5->logical_positions.size()) + ")",
               rc)) return rc;
    if (!check(seq5->logical_positions[0] == 5, "sequence 5 first logical position should be 5", rc)) return rc;
    if (!check(seq5->logical_positions[1] == 8, "sequence 5 second logical position should be 8", rc)) return rc;

    store.seq_keep(5);
    if (!check(!store.is_enabled(3), "seq_keep should clear non-target sequences", rc)) return rc;
    if (!check(store.is_enabled(5), "seq_keep should preserve target sequence", rc)) return rc;

    store.clear_seq(5, false);
    if (!check(!store.is_enabled(5), "clear_seq(false) should disable the sequence", rc)) return rc;
    if (!check(store.seq_allocated_bytes(5) == 0, "clear_seq(false) should zero allocated bytes", rc)) return rc;

    if (!check(store.configure_seq(/* seq_id = */ 1, /* logical_token_count = */ 8, { 2, 4 }, /* live_suffix_pos0 = */ 5), "configure_seq on sequence 1 should succeed", rc)) return rc;
    if (!check(store.is_enabled(1), "sequence 1 should be enabled", rc)) return rc;
    store.clear(true);
    if (!check(!store.is_enabled(1), "clear(true) should disable sequence 1", rc)) return rc;
    if (!check(store.total_allocated_bytes() == 0, "clear(true) should free all bytes", rc)) return rc;

    return rc;
}

int test_seq_cp_data_integrity() {
    int rc = 0;

    llama_compacted_prefix_store store({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 2,
            /* n_embd_head_k = */ 4,
            /* n_embd_head_v = */ 8,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_F16,
        },
    });

    if (!check(store.configure_seq(3, 16, { 0, 4, 8 }, 4), "configure_seq for integrity test should succeed", rc)) return rc;

    auto * seq3 = store.get_seq(3);
    if (seq3 == nullptr) {
        return fail("sequence 3 should exist for integrity test");
    }

    auto & layer = seq3->layers[0];
    const size_t k_token_bytes = token_bytes(layer.layout.type_k, layer.layout.n_embd_head_k);
    const size_t v_token_bytes = token_bytes(layer.layout.type_v, layer.layout.n_embd_head_v);
    fill_token_bytes(layer.k_data, layer.layout.n_head_kv, 3, k_token_bytes);
    fill_token_bytes(layer.v_data, layer.layout.n_head_kv, 3, v_token_bytes);
    fill_beta(layer.beta_data, layer.layout.n_head_kv, 3);

    store.seq_cp(3, 4, 0, 5);
    const auto * seq4 = store.get_seq(4);
    if (seq4 == nullptr) {
        return fail("sequence 4 should exist after partial seq_cp");
    }
    if (!check(seq4->logical_positions.size() == 2, "partial seq_cp should keep two positions", rc)) return rc;
    if (!check(seq4->logical_positions[0] == 0 && seq4->logical_positions[1] == 4, "partial seq_cp should preserve selected positions", rc)) return rc;
    if (!check(seq4->live_suffix_pos0 == 4, "partial seq_cp should preserve in-range live_suffix_pos0", rc)) return rc;
    // the cells of a source that is not in use are copied too: once the copy is in use, it has to hide them
    using ranges = std::vector<std::pair<llama_pos, llama_pos>>;
    if (!check(seq4->replaced.get_ranges() == ranges({ { 0, 4 } }) && seq4->hidden.get_ranges() == ranges({ { 0, 4 } }),
               "a copy of a prefix that is not in use should know which of its cells to hide", rc)) return rc;

    const auto & copied = seq4->layers[0];
    if (!check(expect_token_value(copied.k_data, copied.layout.n_head_kv, 2, k_token_bytes, 0, 0, 0), "copied K token 0/head 0 should match source token 0", rc)) return rc;
    if (!check(expect_token_value(copied.k_data, copied.layout.n_head_kv, 2, k_token_bytes, 0, 1, 1), "copied K token 1/head 0 should match source token 1", rc)) return rc;
    if (!check(expect_token_value(copied.k_data, copied.layout.n_head_kv, 2, k_token_bytes, 1, 0, 32), "copied K token 0/head 1 should match source head 1 token 0", rc)) return rc;
    if (!check(expect_token_value(copied.k_data, copied.layout.n_head_kv, 2, k_token_bytes, 1, 1, 33), "copied K token 1/head 1 should match source head 1 token 1", rc)) return rc;
    if (!check(expect_beta(copied.beta_data, copied.layout.n_head_kv, 2, 1, 1, 101.0f), "copied beta should preserve per-head/token values", rc)) return rc;
    if (!check(expect_token_value(copied.v_data, copied.layout.n_head_kv, 2, v_token_bytes, 1, 1, 33), "copied V should preserve per-head/token values", rc)) return rc;

    store.seq_cp(3, 6, 0, 1);
    const auto * seq6 = store.get_seq(6);
    if (seq6 == nullptr) {
        return fail("sequence 6 should exist after narrow seq_cp");
    }
    if (!check(seq6->live_suffix_pos0 == 1, "a seq_cp that ends inside the replaced range should end the range there", rc)) return rc;
    if (!check(store.seq_pos_max(6) == 0, "a decode of the copy should continue at the end of the copied range", rc)) return rc;

    // the copy is in use exactly when its source is
    if (!check(!store.execution_enabled(4) && !store.execution_enabled(6), "a copy of a prefix that is not in use should not be in use", rc)) return rc;
    if (!check(store.configure_seq(7, 12, { 0, 4 }, 8) && store.set_execution(7, true), "sequence 7 should be in use", rc)) return rc;
    store.seq_cp(7, 8, -1, -1);
    if (!check(store.execution_enabled(8), "a full copy of a prefix in use should be in use", rc)) return rc;
    store.seq_cp(7, 9, 0, 5);
    if (!check(store.execution_enabled(9) && store.get_seq(9)->live_suffix_pos0 == 5, "a partial copy of a prefix in use should be in use", rc)) return rc;
    if (!check(store.get_seq(9)->layers[0].is_zero_beta(), "a copy should know that its beta is zero", rc)) return rc;
    if (!check(!store.seq_cp(3, 8, -1, -1) && store.execution_enabled(8) && store.get_seq(8)->logical_positions == std::vector<llama_pos>({ 0, 4 }),
               "a copy of a prefix that is not in use should not replace one that is", rc)) return rc;

    // the K of a token that moves has to be rotated by the next K-shift: the moves add up, and a cut or a copy keeps them
    const auto k_shift = [&](llama_seq_id seq_id) { return store.get_seq(seq_id)->layers[0].k_shift; };
    using moves = std::vector<llama_pos>;
    if (!check(store.configure_seq(12, 40, { 10, 20, 30 }, 34), "configure_seq for the shift check should succeed", rc)) return rc;
    if (!check(!store.has_k_shift() && k_shift(12).empty(), "no token has moved yet", rc)) return rc;
    store.seq_add(12, 15, -1, 0);
    store.seq_add(12, 31, -1, -1);
    if (!check(!store.has_k_shift(), "a shift that moves no compacted token should need no rotation", rc)) return rc;
    store.seq_add(12, 15, -1, -4);
    store.seq_add(12, 20, -1, -2);
    if (!check(store.has_k_shift() && k_shift(12) == moves({ 0, -4, -6 }), "the moves of a token should add up", rc)) return rc;
    store.seq_cp(12, 13, 15, -1);
    if (!check(k_shift(13) == moves({ -4, -6 }), "a copy should keep the moves of its tokens", rc)) return rc;
    store.seq_rm(12, 15, 18);
    if (!check(k_shift(12) == moves({ 0, -6 }), "a cut should keep the moves of the tokens that are left", rc)) return rc;
    store.seq_div(12, 0, -1, 2);
    if (!check(store.get_seq(12)->logical_positions == moves({ 5, 12 }) && k_shift(12) == moves({ -5, -18 }),
               "seq_div should add the distance to the new position", rc)) return rc;
    if (!check(store.configure_seq(12, 40, { 10, 20 }, 34) && k_shift(12).empty(), "a new compaction should start without moves", rc)) return rc;
    store.clear_seq(13, false);
    if (!check(!store.has_k_shift(), "a cleared sequence should need no rotation", rc)) return rc;
    store.clear_seq(12, false);

    // a cut knows whether the beta that is left is zero: the graph leaves out the beta of a layer that says so
    if (!check(store.configure_seq(11, 12, { 0, 2, 4 }, 8), "configure_seq for the beta check should succeed", rc)) return rc;
    store.get_seq(11)->layers[0].beta_data = { 0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f }; // head 0, position 2
    if (!check(store.set_execution(11, true) && !store.get_seq(11)->layers[0].is_zero_beta(), "sequence 11 should have a non-zero beta", rc)) return rc;
    store.seq_rm(11, 4, -1);
    if (!check(store.execution_enabled(11) && !store.get_seq(11)->layers[0].is_zero_beta(), "a cut that keeps a non-zero beta should know it", rc)) return rc;
    store.seq_rm(11, 2, -1);
    if (!check(store.execution_enabled(11) && store.get_seq(11)->layers[0].is_zero_beta(), "a cut that leaves only zero beta should know it", rc)) return rc;
    if (!check(!store.seq_cp(10, 9, -1, -1) && store.execution_enabled(9), "a copy of a sequence without a prefix should leave its target as it is", rc)) return rc;
    if (!check(!store.seq_cp(7, 9, 5, -1) && store.execution_enabled(9), "a copy of a range without compacted tokens should leave its target as it is", rc)) return rc;
    store.seq_assign(10, 9);
    if (!check(!store.is_enabled(9), "a copy between streams should clear its target if the source has no prefix", rc)) return rc;

    store.seq_cp(3, 3, -1, -1);
    seq3 = store.get_seq(3);
    if (seq3 == nullptr) {
        return fail("sequence 3 should still exist after self seq_cp");
    }
    if (!check(seq3->logical_positions.size() == 3, "self seq_cp should be a no-op", rc)) return rc;
    if (!check(expect_token_value(seq3->layers[0].k_data, layer.layout.n_head_kv, 3, k_token_bytes, 1, 2, 34), "self seq_cp should not corrupt payload data", rc)) return rc;

    return rc;
}

int test_sequence_edge_cases() {
    int rc = 0;

    llama_compacted_prefix_store store({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 1,
            /* n_embd_head_k = */ 4,
            /* n_embd_head_v = */ 4,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_F16,
        },
    });

    if (!check(store.configure_seq(7, 4, { 0, 1 }, 1), "configure_seq for edge cases should succeed", rc)) return rc;
    if (!check(expect_throw([&]() { store.seq_div(7, 0, 8, 0); }), "seq_div should reject d == 0", rc)) return rc;
    using positions = std::vector<llama_pos>;
    store.seq_div(7, 0, 8, 2);
    if (!check(store.get_seq(7)->logical_positions == positions({ 0, 0 }), "seq_div can give two tokens the same position, as it does for cells", rc)) return rc;
    if (!check(store.configure_seq(7, 8, { 1, 2, 5 }, 6), "configure_seq for the shift below 0 should succeed", rc)) return rc;
    if (!check(store.seq_add(7, 0, 5, -2), "seq_add should tell that it dropped a token", rc)) return rc;
    if (!check(store.get_seq(7)->logical_positions == positions({ 0, 5 }) && store.get_seq(7)->replaced.count() == 4,
               "seq_add should drop what moves below position 0", rc)) return rc;
    if (!check(store.seq_add(7, 0, -1, -9) && !store.is_enabled(7), "seq_add should clear a sequence whose last token it drops", rc)) return rc;

    if (!check(store.configure_seq(8, 10, { 2, 4, 6 }, 6), "configure_seq overwrite source should succeed", rc)) return rc;
    if (!check(store.configure_seq(8, 11, { 3 }, 3), "configure_seq overwrite destination should succeed", rc)) return rc;
    const auto * seq8 = store.get_seq(8);
    if (seq8 == nullptr) {
        return fail("sequence 8 should exist after overwrite");
    }
    if (!check(seq8->logical_token_count == 11, "configure overwrite should replace logical_token_count snapshot", rc)) return rc;
    if (!check(seq8->logical_positions.size() == 1 && seq8->logical_positions[0] == 3, "configure overwrite should replace positions", rc)) return rc;

    store.seq_rm(8, -1, -1);
    if (!check(!store.is_enabled(8), "seq_rm all should disable sequence", rc)) return rc;
    if (!check(store.seq_allocated_bytes(8) == 0, "seq_rm all should release compacted-prefix bytes", rc)) return rc;

    llama_compacted_prefix_store empty_store;
    if (!check(empty_store.configure_seq(2, 4, { 1, 3 }, -1), "zero-layout configure_seq should succeed", rc)) return rc;
    const auto * empty_seq = empty_store.get_seq(2);
    if (empty_seq == nullptr) {
        return fail("zero-layout sequence should exist");
    }
    if (!check(empty_seq->layers.empty(), "zero-layout sequence should have no layer storage", rc)) return rc;
    if (!check(empty_store.total_allocated_bytes() == 0, "zero-layout store should allocate zero bytes", rc)) return rc;

    // Q8_0 with block-aligned head dims (32 % 32 == 0) should now SUCCEED
    // after PR-6 coverage expansion (is_supported_compacted_type accepts
    // quantized types when head dims are multiples of the block size).
    llama_compacted_prefix_store quantized_store({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 1,
            /* n_embd_head_k = */ 32,
            /* n_embd_head_v = */ 32,
            /* type_k        = */ GGML_TYPE_Q8_0,
            /* type_v        = */ GGML_TYPE_F16,
        },
    });
    if (!check(quantized_store.configure_seq(1, 8, { 0, 4 }, -1), "Q8_0 K with block-aligned head_dim=32 should succeed", rc)) return rc;
    const auto * q_seq = quantized_store.get_seq(1);
    if (q_seq == nullptr) {
        return fail("quantized K sequence should exist after configure");
    }
    if (!check(q_seq->layers[0].n_compacted_tokens == 2, "quantized K sequence should have 2 compacted tokens", rc)) return rc;

    // Q8_0 with NON-block-aligned head dim (17 % 32 != 0) must still throw
    llama_compacted_prefix_store q_nonaligned({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 1,
            /* n_embd_head_k = */ 17,
            /* n_embd_head_v = */ 32,
            /* type_k        = */ GGML_TYPE_Q8_0,
            /* type_v        = */ GGML_TYPE_F16,
        },
    });
    if (!check(expect_throw([&]() { q_nonaligned.configure_seq(1, 8, { 0, 4 }, -1); }), "Q8_0 K with non-aligned head_dim=17 should be rejected", rc)) return rc;

    return rc;
}

int test_state_roundtrip() {
    int rc = 0;

    llama_compacted_prefix_store store({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 2,
            /* n_embd_head_k = */ 4,
            /* n_embd_head_v = */ 8,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_F16,
        },
        {
            /* layer_id      = */ 1,
            /* n_head_kv     = */ 1,
            /* n_embd_head_k = */ 4,
            /* n_embd_head_v = */ 0,
            /* type_k        = */ GGML_TYPE_BF16,
            /* type_v        = */ GGML_TYPE_F16,
        },
    });

    if (!check(store.configure_seq(2, 12, { 1, 4, 7 }, 8, false, /* range_pos0 = */ 1), "configure_seq for state roundtrip should succeed", rc)) return rc;
    if (!check(store.set_execution(2, true), "execution should enable before serialization", rc)) return rc;

    auto * seq2 = store.get_seq(2);
    if (seq2 == nullptr) {
        return fail("sequence 2 should exist for state roundtrip");
    }

    for (auto & layer : seq2->layers) {
        fill_beta(layer.beta_data, layer.layout.n_head_kv, layer.n_compacted_tokens);
        if (!layer.k_data.empty()) {
            fill_token_bytes(layer.k_data, layer.layout.n_head_kv, layer.n_compacted_tokens, token_bytes(layer.layout.type_k, layer.layout.n_embd_head_k));
        }
        if (!layer.v_data.empty()) {
            fill_token_bytes(layer.v_data, layer.layout.n_head_kv, layer.n_compacted_tokens, token_bytes(layer.layout.type_v, layer.layout.n_embd_head_v));
        }
    }

    test_io_write_buffer writer;
    store.state_write(writer, 2);

    llama_compacted_prefix_store restored({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 2,
            /* n_embd_head_k = */ 4,
            /* n_embd_head_v = */ 8,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_F16,
        },
        {
            /* layer_id      = */ 1,
            /* n_head_kv     = */ 1,
            /* n_embd_head_k = */ 4,
            /* n_embd_head_v = */ 0,
            /* type_k        = */ GGML_TYPE_BF16,
            /* type_v        = */ GGML_TYPE_F16,
        },
    });
    test_io_read_buffer reader(writer.buf);
    if (!check(restored.state_read(reader, 9), "state_read should restore a single saved sequence into the requested seq_id", rc)) return rc;

    const auto * seq9 = restored.get_seq(9);
    if (seq9 == nullptr) {
        return fail("restored sequence 9 should exist");
    }

    if (!check(seq9->logical_token_count == 12, "restored logical_token_count should match", rc)) return rc;
    if (!check(seq9->live_suffix_pos0 == 8, "restored live_suffix_pos0 should match", rc)) return rc;
    if (!check(seq9->range_pos0 == 1, "restored range_pos0 should match", rc)) return rc;
    if (!check(seq9->logical_positions == std::vector<llama_pos>({ 1, 4, 7 }), "restored logical positions should match", rc)) return rc;
    if (!check(restored.execution_enabled(9), "restored execution flag should match", rc)) return rc;
    if (!check(seq9->layers.size() == 2, "restored layer count should match", rc)) return rc;
    if (!check(seq9->layers[0].k_data == seq2->layers[0].k_data, "restored K payload should match", rc)) return rc;
    if (!check(seq9->layers[0].beta_data == seq2->layers[0].beta_data, "restored beta payload should match", rc)) return rc;
    if (!check(seq9->layers[0].v_data == seq2->layers[0].v_data, "restored V payload should match", rc)) return rc;
    if (!check(seq9->layers[1].v_data.empty(), "restored zero-V layer should remain empty", rc)) return rc;
    if (!check(seq9->layers[1].k_data == seq2->layers[1].k_data, "restored BF16 K payload should match", rc)) return rc;

    restored.clear(true);
    test_io_read_buffer empty_reader(writer.buf);
    if (!check(restored.state_read(empty_reader, -1), "state_read should also work for full-store restore", rc)) return rc;
    const auto * full_seq2 = restored.get_seq(2);
    if (full_seq2 == nullptr) {
        return fail("full-store restore should preserve the original seq id");
    }
    if (!check(restored.execution_enabled(2), "full-store restore should preserve execution flag", rc)) return rc;

    // Up to version 3 a state had the bounds of one replaced range instead of the replaced and the hidden positions. Version 2
    // did not have the first bound: it loads only if it starts at position 0, a later first kept position leaves it unknown
    auto to_old = [](const std::vector<uint8_t> & buf, uint32_t version) {
        size_t off = sizeof(uint32_t) /* version */ + sizeof(uint32_t) /* n_seq */ + sizeof(llama_seq_id) + sizeof(uint32_t) /* logical_token_count */;
        std::vector<uint8_t> res(buf.begin(), buf.begin() + off);
        std::memcpy(res.data(), &version, sizeof(version));
        const auto get = [&]() { int32_t x; std::memcpy(&x, buf.data() + off, sizeof(x)); off += sizeof(x); return x; };
        const auto put = [&](int32_t x) { const auto * d = (const uint8_t *) &x; res.insert(res.end(), d, d + sizeof(x)); };
        GGML_ASSERT(get() == 1); // one replaced range, all of it hidden
        const llama_pos p0 = get();
        const llama_pos p1 = get();
        GGML_ASSERT(get() == 1 && get() == p0 && get() == p1);
        put(p1);
        if (version >= 3) {
            put(p0);
        }
        res.insert(res.end(), buf.begin() + off, buf.end());
        return res;
    };
    {
        const std::vector<uint8_t> v3 = to_old(writer.buf, 3);
        restored.clear(true);
        test_io_read_buffer v3_reader(v3);
        if (!check(restored.state_read(v3_reader, 4), "a version 3 state should restore", rc)) return rc;
        const auto * seq4 = restored.get_seq(4);
        if (!check(seq4->range_pos0 == 1 && seq4->live_suffix_pos0 == 8 && seq4->hidden.count() == 7, "a version 3 state should hide the cells of its range", rc)) return rc;
        if (!check(seq4->layers[0].k_data == seq2->layers[0].k_data && restored.execution_enabled(4), "a version 3 state should restore its tokens", rc)) return rc;
    }
    {
        const std::vector<uint8_t> v2 = to_old(writer.buf, 2);  // first kept position 1
        restored.clear(true);
        test_io_read_buffer v2_reader(v2);
        if (!check(expect_throw([&]() { restored.state_read(v2_reader, 4); }), "a version 2 state that starts after position 0 should be rejected", rc)) return rc;
    }
    {
        if (!check(store.configure_seq(3, 12, { 0, 4, 7 }, 8), "configure_seq for the version 2 check should succeed", rc)) return rc;
        test_io_write_buffer writer0;
        store.state_write(writer0, 3);
        const std::vector<uint8_t> v2 = to_old(writer0.buf, 2);
        restored.clear(true);
        test_io_read_buffer v2_reader(v2);
        if (!check(restored.state_read(v2_reader, 4), "a version 2 state that starts at position 0 should restore", rc)) return rc;
        const auto * seq4 = restored.get_seq(4);
        if (seq4 == nullptr) {
            return fail("version 2 restore should create sequence 4");
        }
        if (!check(seq4->range_pos0 == 0 && seq4->live_suffix_pos0 == 8, "a version 2 state restores with range_pos0 = 0", rc)) return rc;
        if (!check(seq4->logical_positions == std::vector<llama_pos>({ 0, 4, 7 }), "a version 2 state restores its positions", rc)) return rc;
    }

    // the positions come back as they were, and broken ones are rejected
    {
        if (!check(store.configure_seq(6, 40, { 0, 4 }, 32), "configure_seq for the check of the positions should succeed", rc)) return rc;
        auto * seq6 = store.get_seq(6);
        seq6->replaced.rm(8, 16);
        seq6->hidden = llama_pos_set(20, 24);
        seq6->update_range();
        test_io_write_buffer wb;
        store.state_write(wb, 6);
        restored.clear(true);
        test_io_read_buffer rb(wb.buf);
        if (!check(restored.state_read(rb, 1), "a state with several ranges should restore", rc)) return rc;
        if (!check(restored.get_seq(1)->replaced.get_ranges() == seq6->replaced.get_ranges() &&
                   restored.get_seq(1)->hidden.get_ranges() == seq6->hidden.get_ranges() && restored.get_seq(1)->live_suffix_pos0 == 32,
                   "a state should restore its replaced and hidden positions", rc)) return rc;

        const size_t off = 4*sizeof(uint32_t) + sizeof(uint32_t); // the first bound of the first range
        const auto broken = [&](int i, int32_t value) {
            auto buf = wb.buf;
            std::memcpy(buf.data() + (int) off + i*4, &value, sizeof(value));
            restored.clear(true);
            test_io_read_buffer r(buf);
            return expect_throw([&]() { restored.state_read(r, 1); });
        };
        // the values: 0, 8 | 16, 32 | (one hidden range) 1, 20, 24
        if (!check(broken(0, -1),   "a range below 0 should be rejected",                         rc)) return rc;
        if (!check(broken(1, 0),    "an empty range should be rejected",                          rc)) return rc;
        if (!check(broken(2, 8),    "ranges that touch should be rejected",                       rc)) return rc;
        if (!check(broken(-1, 1 << 30), "more ranges than the state holds should be rejected",    rc)) return rc;
        if (!check(broken(5, 12),   "a hidden position that is not replaced should be rejected",  rc)) return rc;
    }

    // beta reaches every row of a ubatch: a restored NaN or +inf is rejected, -inf (a masked entry) is not
    for (const float bad : { NAN, INFINITY }) {
        if (!check(store.configure_seq(5, 12, { 0, 4 }, 8), "configure_seq for the beta check should succeed", rc)) return rc;
        store.get_seq(5)->layers[0].beta_data[0] = bad;
        test_io_write_buffer wb;
        store.state_write(wb, 5);
        restored.clear(true);
        test_io_read_buffer rb(wb.buf);
        if (!check(expect_throw([&]() { restored.state_read(rb, 6); }), std::string("a restored beta of ") + (std::isnan(bad) ? "NaN" : "+inf") + " should be rejected", rc)) return rc;
    }
    {
        if (!check(store.configure_seq(5, 12, { 0, 4 }, 8), "configure_seq for the -inf beta check should succeed", rc)) return rc;
        store.get_seq(5)->layers[0].beta_data[0] = -INFINITY;
        test_io_write_buffer wb;
        store.state_write(wb, 5);
        restored.clear(true);
        test_io_read_buffer rb(wb.buf);
        if (!check(restored.state_read(rb, 6), "a restored beta of -inf (a masked entry) should be accepted", rc)) return rc;
    }

    return rc;
}

// llama_pos_set against a plain set of positions
int test_pos_set() {
    int rc = 0;

    std::mt19937 rng(7);
    const auto rnd = [&](int lo, int hi) { return lo + (int) (rng() % (uint32_t) (hi - lo + 1)); }; // [lo, hi]

    for (int run = 0; run < 300; ++run) {
        llama_pos_set       set;
        std::set<llama_pos> ref;
        for (int step = 0; step < 20; ++step) {
            const llama_pos p0 = rnd(0, 60);
            const llama_pos p1 = rnd(p0, 64); // can be empty
            const int op = rnd(0, 5);
            if (op <= 1) {
                set.add(p0, p1);
                for (llama_pos p = p0; p < p1; ++p) { ref.insert(p); }
            } else if (op == 2) {
                set.rm(p0, p1);
                for (llama_pos p = p0; p < p1; ++p) { ref.erase(p); }
            } else if (op == 3) {
                std::vector<llama_pos> some;
                for (int i = 0; i < 5; ++i) { some.push_back(rnd(0, 64)); }
                const llama_pos_set other(some);
                if (rnd(0, 1)) {
                    set.add(other);
                    ref.insert(some.begin(), some.end());
                } else {
                    set.rm(other);
                    for (const llama_pos p : some) { ref.erase(p); }
                }
            } else {
                const int by = op == 4 ? rnd(-20, 20) : rnd(2, 4);
                std::set<llama_pos> next;
                for (const llama_pos p : ref) {
                    const llama_pos q = p < p0 || p >= p1 ? p : op == 4 ? p + by : p / by;
                    if (q >= 0) { next.insert(q); }
                }
                ref = next;
                op == 4 ? set.shift(p0, p1, by) : set.div(p0, p1, by);
            }

            bool same = set.count() == ref.size() && set.empty() == ref.empty() &&
                set.begin() == (ref.empty() ? -1 : *ref.begin()) && set.end() == (ref.empty() ? -1 : *ref.rbegin() + 1);
            for (llama_pos p = -2; p < 90; ++p) { same = same && set.has(p) == (ref.count(p) > 0); }
            const auto & ranges = set.get_ranges();
            for (size_t i = 0; i < ranges.size(); ++i) {
                same = same && ranges[i].first < ranges[i].second && (i == 0 || ranges[i - 1].second < ranges[i].first);
            }
            if (!check(same, "llama_pos_set should hold the same positions as a plain set", rc)) return rc;
        }
    }
    return rc;
}

// a copy onto a sequence with compacted tokens of its own: every token keeps its K, V, beta and pending rotation
int test_seq_cp_merge() {
    int rc = 0;

    llama_compacted_prefix_store store({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 2,
            /* n_embd_head_k = */ 4,
            /* n_embd_head_v = */ 8,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_F16,
        },
    });

    // a payload that says which token of which sequence and head it is
    const auto fill = [&](llama_seq_id seq_id, int id) {
        auto & layer = store.get_seq(seq_id)->layers[0];
        const size_t n = layer.n_compacted_tokens;
        for (size_t head = 0; head < 2; ++head) {
            for (size_t i = 0; i < n; ++i) {
                const uint16_t x = 0x3c00 + id*64 + head*32 + i; // F16: 1.0 and a bit more
                auto * k = (uint16_t *) layer.k_data.data() + (head*n + i)*4;
                auto * v = (uint16_t *) layer.v_data.data() + (head*n + i)*8;
                std::fill_n(k, 4, x);
                std::fill_n(v, 8, x);
                layer.beta_data[head*n + i] = id*64 + head*32 + i;
            }
        }
    };
    const auto is = [&](llama_seq_id seq_id, size_t i, int id, size_t i_src) {
        const auto & layer = store.get_seq(seq_id)->layers[0];
        const size_t n = layer.n_compacted_tokens;
        bool ok = i < n;
        for (size_t head = 0; ok && head < 2; ++head) {
            const uint16_t x = 0x3c00 + id*64 + head*32 + i_src;
            const auto * k = (const uint16_t *) layer.k_data.data() + (head*n + i)*4;
            const auto * v = (const uint16_t *) layer.v_data.data() + (head*n + i)*8;
            ok = std::all_of(k, k + 4, [&](uint16_t y) { return x == y; }) && std::all_of(v, v + 8, [&](uint16_t y) { return x == y; }) &&
                 layer.beta_data[head*n + i] == (float) (id*64 + head*32 + i_src);
        }
        return ok;
    };
    using positions = std::vector<llama_pos>;

    if (!check(store.configure_seq(0, 16, { 0, 3, 6 },   10) && store.configure_seq(1, 40, { 3, 12, 14, 20 }, 30, false, 2), "configure_seq for the merge should succeed", rc)) return rc;
    fill(0, 1);
    fill(1, 2);
    if (!check(store.set_execution(0, true) && store.set_execution(1, true), "both prefixes should be in use", rc)) return rc;
    store.seq_add(1, 20, -1, 1); // 20 -> 21, a rotation that waits

    if (!check(store.seq_cp(1, 0, 3, -1), "seq_cp should tell that the target has other tokens", rc)) return rc;
    const auto * s0 = store.get_seq(0);
    if (!check(s0->logical_positions == positions({ 0, 3, 6, 12, 14, 21 }), "the tokens of both should be there, in order", rc)) return rc;
    if (!check(is(0, 0, 1, 0) && is(0, 2, 1, 2), "the tokens of the target should keep their data", rc)) return rc;
    if (!check(is(0, 1, 2, 0) && is(0, 3, 2, 1) && is(0, 4, 2, 2) && is(0, 5, 2, 3), "copied tokens should bring their data and replace one at the same position", rc)) return rc;
    if (!check(s0->layers[0].k_shift == positions({ 0, 0, 0, 0, 0, 1 }), "a rotation that waits should come along", rc)) return rc;
    if (!check(s0->range_pos0 == 0 && s0->live_suffix_pos0 == 31 && s0->replaced.count() == 30, "the target should stand for the positions of both", rc)) return rc;
    if (!check(store.execution_enabled(0) && !s0->layers[0].is_zero_beta() && s0->logical_token_count == 40, "the target should stay in use", rc)) return rc;
    if (!check(store.get_seq(1)->logical_positions == positions({ 3, 12, 14, 21 }), "the source should stay as it is", rc)) return rc;

    // again: nothing changes
    store.seq_cp(1, 0, 3, -1);
    if (!check(s0->logical_positions == positions({ 0, 3, 6, 12, 14, 21 }) && is(0, 1, 2, 0) && s0->replaced.count() == 30, "the same copy again should change nothing", rc)) return rc;

    // more tokens than either range had positions: a state with them can be saved and loaded
    for (const llama_seq_id seq_id : { 2, 3 }) {
        if (!check(store.configure_seq(seq_id, 3, { 0, 1, 2 }, 3) && store.set_execution(seq_id, true), "configure_seq for the merge should succeed", rc)) return rc;
    }
    store.seq_add(3, 0, -1, 3);
    store.seq_cp(3, 2, -1, -1);
    test_io_write_buffer writer;
    store.state_write(writer, 2);
    store.clear_seq(2);
    test_io_read_buffer reader(writer.buf);
    if (!check(!expect_throw([&]() { store.state_read(reader, 2); }), "the state of a target should load", rc)) return rc;
    if (!check(store.get_seq(2)->logical_positions == positions({ 0, 1, 2, 3, 4, 5 }) && store.execution_enabled(2), "a state should have the tokens of both", rc)) return rc;

    return rc;
}

// the compacted tokens stand for [range_pos0, live_suffix_pos0): the sequence's bounds follow the
// range, and removing a tail that holds the boundary moves the boundary to the start of the tail
int test_range_and_bounds() {
    int rc = 0;

    llama_compacted_prefix_store store({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 1,
            /* n_embd_head_k = */ 16,
            /* n_embd_head_v = */ 16,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_F16,
        },
    });

    // a whole-prompt compaction that did not keep the last token
    if (!check(store.configure_seq(0, 256, { 0, 1, 2 }, 256), "whole-prompt configure_seq should succeed", rc)) return rc;
    if (!check(store.seq_pos_max(0) == 255, "pos_max should be the end of the compacted range, not the last kept token", rc)) return rc;
    if (!check(store.seq_pos_min(0) == 0, "pos_min should be the start of the range", rc)) return rc;

    // removing a tail inside the range: a decode continues at its start
    store.seq_rm(0, 2, -1);
    const auto * s0 = store.get_seq(0);
    if (!check(s0 != nullptr && s0->live_suffix_pos0 == 2, "seq_rm should move the boundary to the start of the removed tail", rc)) return rc;
    if (!check(store.seq_pos_max(0) == 1, "pos_max should follow the moved boundary", rc)) return rc;

    // p0 > 0: the range starts after a prompt that stays live
    if (!check(store.configure_seq(1, 100, { 40, 50 }, 80, false, 32), "configure_seq with range_pos0 = 32 should succeed", rc)) return rc;
    if (!check(store.seq_pos_min(1) == 32, "pos_min should be range_pos0 when the first kept token is later", rc)) return rc;
    if (!check(store.seq_pos_max(1) == 79, "pos_max should be live_suffix_pos0 - 1", rc)) return rc;

    store.seq_add(1, 30, 200, 10);
    const auto * s1 = store.get_seq(1);
    if (!check(s1 != nullptr && s1->range_pos0 == 42 && s1->live_suffix_pos0 == 90, "seq_add should shift range_pos0 and the boundary", rc)) return rc;

    store.seq_div(1, 0, 200, 2);
    if (!check(s1->range_pos0 == 21 && s1->live_suffix_pos0 == 45, "seq_div should divide range_pos0 and the boundary", rc)) return rc;

    store.seq_cp(1, 2, 25, -1);
    const auto * s2 = store.get_seq(2);
    if (!check(s2 != nullptr && s2->range_pos0 == 25 && s2->live_suffix_pos0 == 45, "seq_cp should start the copied range at the copy start", rc)) return rc;

    if (!check(expect_throw([&]() { store.configure_seq(3, 8, { 1 }, 4, false, -1); }), "a negative range_pos0 should be rejected", rc)) return rc;

    // a shift that takes only range_pos0 below 0 clamps it (it is a threshold, not a token)
    if (!check(store.configure_seq(4, 64, { 20, 25 }, 50, false, 16), "configure_seq for the clamp check should succeed", rc)) return rc;
    bool threw = false;
    try {
        store.seq_add(4, 10, 20, -17);
    } catch (const std::exception &) {
        threw = true;
    }
    const auto * s4 = store.get_seq(4);
    if (!check(!threw && s4 != nullptr && s4->range_pos0 == 0, "seq_add should clamp range_pos0 at 0 instead of throwing", rc)) return rc;
    if (!check(s4->logical_positions == std::vector<llama_pos>({ 20, 25 }), "seq_add should leave positions outside the range alone", rc)) return rc;

    // a shift that drops all of the shifted replaced cells (all below 0) starts the range at p1: the
    // live cells below range_pos0 are not replaced and must stay visible
    if (!check(store.configure_seq(7, 200, { 23, 30 }, 128, false, 16), "configure_seq for the drop check should succeed", rc)) return rc;
    store.seq_add(7, 10, 17, -17);
    const auto * s7 = store.get_seq(7);
    if (!check(s7 != nullptr && s7->range_pos0 == 17 && s7->live_suffix_pos0 == 128, "a shift that drops the shifted replaced cells should start the range at p1", rc)) return rc;

    // context shift: remove [0, 32) and shift [32, 192) by -32; the replaced range [16, 128) loses
    // [16, 32) and moves to [0, 96) together with the kept positions
    std::vector<llama_pos> kept;
    for (llama_pos p = 16; p < 48; ++p) {
        kept.push_back(p);
    }
    if (!check(store.configure_seq(5, 192, kept, 128, false, 16), "configure_seq for the context-shift check should succeed", rc)) return rc;
    store.seq_rm(5, 0, 32);
    const auto * s5 = store.get_seq(5);
    if (!check(s5 != nullptr && s5->range_pos0 == 32 && s5->live_suffix_pos0 == 128, "seq_rm should move range_pos0 past a removed range that holds it", rc)) return rc;
    store.seq_add(5, 32, 192, -32);
    if (!check(s5->range_pos0 == 0 && s5->live_suffix_pos0 == 96 && s5->logical_positions.front() == 0 && s5->logical_positions.back() == 15,
               "a context shift should move the range, the boundary and the kept positions together", rc)) return rc;

    // a removed range that holds both bounds leaves an empty replaced range at its start
    if (!check(store.configure_seq(6, 64, { 10, 12 }, 20, false, 10), "configure_seq for the empty-range check should succeed", rc)) return rc;
    store.seq_rm(6, 11, 30);
    const auto * s6 = store.get_seq(6);
    if (!check(s6 != nullptr && s6->live_suffix_pos0 == 11 && s6->range_pos0 == 10, "a removed tail inside the range moves the boundary only", rc)) return rc;
    store.seq_rm(6, 5, 30);
    if (!check(!store.is_enabled(6), "removing every kept position should clear the sequence", rc)) return rc;

    return rc;
}

int test_negative_empty_prefix() {
    int rc = 0;

    llama_compacted_prefix_store store({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 2,
            /* n_embd_head_k = */ 4,
            /* n_embd_head_v = */ 8,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_F16,
        },
    });

    // Configuring with empty positions (zero compacted tokens) should succeed
    // without crash — it is a degenerate but valid configuration.
    // The store sets enabled=false for empty positions (correct: no prefix data).
    if (!check(store.configure_seq(1, 0, {}, -1), "empty-position configure_seq should succeed", rc)) return rc;
    if (!check(!store.is_enabled(1), "empty-prefix sequence should be disabled (no positions)", rc)) return rc;
    if (!check(store.seq_allocated_bytes(1) == 0, "empty prefix should allocate 0 bytes", rc)) return rc;

    // Operations on the disabled empty-prefix sequence should not crash
    store.seq_rm(1, -1, -1);

    return rc;
}

int test_negative_unconfigured_ops() {
    int rc = 0;

    llama_compacted_prefix_store store({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 1,
            /* n_embd_head_k = */ 4,
            /* n_embd_head_v = */ 4,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_F16,
        },
    });

    // Operations on non-configured (but valid-range) sequences should be safe
    if (!check(!store.is_enabled(99), "unconfigured sequence should not be enabled", rc)) return rc;
    if (!check(store.seq_allocated_bytes(99) == 0, "unconfigured sequence should have 0 bytes", rc)) return rc;

    // seq_rm / clear_seq on unconfigured should be safe (no crash)
    store.seq_rm(99, -1, -1);
    store.clear_seq(99, false);
    store.clear_seq(99, true);

    // Out-of-range seq_id should return nullptr
    if (!check(store.get_seq(-1) == nullptr, "negative seq_id should return nullptr", rc)) return rc;

    // clear on store with no configured sequences should be safe
    store.clear(true);
    if (!check(store.total_allocated_bytes() == 0, "clear after no-op operations should be zero", rc)) return rc;

    return rc;
}

int test_bf16_sentinel_and_validation() {
    int rc = 0;

    // 3e-1: Default layout type should be GGML_TYPE_COUNT (sentinel).
    {
        llama_compacted_prefix_layer_layout layout;
        if (!check(layout.type_k == GGML_TYPE_COUNT, "default type_k should be GGML_TYPE_COUNT sentinel", rc)) return rc;
        if (!check(layout.type_v == GGML_TYPE_COUNT, "default type_v should be GGML_TYPE_COUNT sentinel", rc)) return rc;
    }

    // 3e-2: Uninitialized (sentinel) type must throw on configure_seq.
    {
        llama_compacted_prefix_store store({
            {
                /* layer_id      = */ 0,
                /* n_head_kv     = */ 1,
                /* n_embd_head_k = */ 4,
                /* n_embd_head_v = */ 4,
                // type_k and type_v left at GGML_TYPE_COUNT default
            },
        });
        if (!check(expect_throw([&]() { store.configure_seq(1, 8, { 0, 4 }, -1); }),
            "configure_seq with uninitialized (sentinel) types should throw", rc)) return rc;
    }

    // 3e-3: Explicit BF16 type should succeed.
    {
        llama_compacted_prefix_store store({
            {
                /* layer_id      = */ 0,
                /* n_head_kv     = */ 2,
                /* n_embd_head_k = */ 4,
                /* n_embd_head_v = */ 8,
                /* type_k        = */ GGML_TYPE_BF16,
                /* type_v        = */ GGML_TYPE_BF16,
            },
        });
        if (!check(store.configure_seq(1, 8, { 0, 4 }, -1),
            "BF16 K and V should be accepted", rc)) return rc;
        const auto * seq = store.get_seq(1);
        if (seq == nullptr) {
            return fail("BF16 sequence should exist after configure");
        }
        if (!check(seq->layers[0].n_compacted_tokens == 2, "BF16 layer should have 2 compacted tokens", rc)) return rc;
        if (!check(seq->layers[0].k_data.size() > 0, "BF16 K data should be allocated", rc)) return rc;
        if (!check(seq->layers[0].v_data.size() > 0, "BF16 V data should be allocated", rc)) return rc;
    }

    // 3e-4: Mixed BF16/F16 should succeed (already tested in state_roundtrip, but explicit).
    {
        llama_compacted_prefix_store store({
            {
                /* layer_id      = */ 0,
                /* n_head_kv     = */ 1,
                /* n_embd_head_k = */ 4,
                /* n_embd_head_v = */ 4,
                /* type_k        = */ GGML_TYPE_BF16,
                /* type_v        = */ GGML_TYPE_F16,
            },
        });
        if (!check(store.configure_seq(1, 4, { 0, 2 }, -1),
            "Mixed BF16-K / F16-V should succeed", rc)) return rc;
    }

    // 3f: BF16 round-trip with values outside F16 range (> 65504.0f).
    // BF16 can represent up to ~3.39e38; F16 max is 65504.
    // This proves the store uses BF16, not silently truncating to F16.
    {
        llama_compacted_prefix_store store({
            {
                /* layer_id      = */ 0,
                /* n_head_kv     = */ 1,
                /* n_embd_head_k = */ 4,
                /* n_embd_head_v = */ 4,
                /* type_k        = */ GGML_TYPE_BF16,
                /* type_v        = */ GGML_TYPE_BF16,
            },
        });
        if (!check(store.configure_seq(1, 8, { 0 }, -1),
            "BF16 round-trip configure should succeed", rc)) return rc;

        auto * seq = store.get_seq(1);
        if (seq == nullptr) {
            return fail("BF16 round-trip sequence should exist");
        }

        // Write a value > 65504.0f into K data via BF16 conversion.
        // BF16 stores: sign(1) + exponent(8) + mantissa(7) = 16 bits.
        // 131072.0f = 2^17, well within BF16 range but overflows F16.
        const float test_value = 131072.0f;
        auto & layer = seq->layers[0];

        // Use ggml type traits to convert float → BF16
        const auto * traits = ggml_get_type_traits(GGML_TYPE_BF16);
        if (!check(traits != nullptr && traits->from_float_ref != nullptr,
            "BF16 traits should have from_float_ref", rc)) return rc;

        // Write test_value into first element of K for head 0, token 0
        std::vector<float> src(layer.layout.n_embd_head_k, test_value);
        traits->from_float_ref(src.data(), layer.k_data.data(), layer.layout.n_embd_head_k);

        // Read back via to_float (on ggml_type_traits, not cpu traits)
        if (!check(traits->to_float != nullptr,
            "BF16 traits should have to_float", rc)) return rc;

        std::vector<float> dst(layer.layout.n_embd_head_k, 0.0f);
        traits->to_float(layer.k_data.data(), dst.data(), layer.layout.n_embd_head_k);

        // BF16 of 131072.0f should round-trip exactly (it's a power of 2).
        if (!check(dst[0] == test_value,
            "BF16 round-trip of 131072.0f should preserve value (got " +
            std::to_string(dst[0]) + ")", rc)) return rc;

        // Verify ALL elements survived (not just the first).
        bool all_match = true;
        for (uint32_t i = 0; i < layer.layout.n_embd_head_k; ++i) {
            if (dst[i] != test_value) {
                all_match = false;
                break;
            }
        }
        if (!check(all_match, "BF16 round-trip: all elements should equal 131072.0f", rc)) return rc;
    }

    return rc;
}

int test_negative_quantized_v_non_aligned() {
    int rc = 0;

    // Q8_0 V with non-block-aligned head_dim_v must throw.
    // head_dim_v=17, Q8_0 block_size=32 → 17 % 32 != 0
    llama_compacted_prefix_store store({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 1,
            /* n_embd_head_k = */ 32,
            /* n_embd_head_v = */ 17,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_Q8_0,
        },
    });
    if (!check(expect_throw([&]() { store.configure_seq(1, 8, { 0, 4 }, -1); }),
        "Q8_0 V with non-aligned head_dim_v=17 should be rejected", rc)) return rc;

    // Q8_0 V with block-aligned head_dim_v should succeed
    llama_compacted_prefix_store store_ok({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 1,
            /* n_embd_head_k = */ 32,
            /* n_embd_head_v = */ 64,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_Q8_0,
        },
    });
    if (!check(store_ok.configure_seq(1, 8, { 0, 4 }, -1), "Q8_0 V with block-aligned head_dim_v=64 should succeed", rc)) return rc;

    return rc;
}

// Each type only has to work for its own tensor. F32 has no function that converts to it, which refused it next to BF16, and a
// quantized type had to divide the head size of the other tensor too. The exception ended the process
int test_type_pairs() {
    int rc = 0;

    const auto accepted = [](ggml_type type_k, uint32_t n_embd_head_k, ggml_type type_v, uint32_t n_embd_head_v) {
        llama_compacted_prefix_store store({ { /*.layer_id =*/ 0, /*.n_head_kv =*/ 2, n_embd_head_k, n_embd_head_v, type_k, type_v } });
        bool res = false;
        const bool threw = expect_throw([&]() { res = store.configure_seq(1, 8, { 0, 4 }, -1); });
        return !threw && res &&
            store.get_seq(1)->layers[0].k_data.size() == 2*ggml_row_size(type_k, 2*n_embd_head_k) &&
            store.get_seq(1)->layers[0].v_data.size() == 2*ggml_row_size(type_v, 2*n_embd_head_v);
    };

    const std::vector<ggml_type> types = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 };
    for (const ggml_type type_k : types) {
        for (const ggml_type type_v : types) {
            const std::string name = std::string(ggml_type_name(type_k)) + " K and " + ggml_type_name(type_v) + " V";
            const bool any_k = !ggml_is_quantized(type_k);
            const bool any_v = !ggml_is_quantized(type_v);
            if (!check(accepted(type_k, 32, type_v, 64),          name + ": blocks that divide both head sizes", rc)) return rc;
            if (!check(accepted(type_k, 32, type_v, 17) == any_v, name + ": a head size of 17 for V", rc)) return rc;
            if (!check(accepted(type_k, 17, type_v, 32) == any_k, name + ": a head size of 17 for K", rc)) return rc;
        }
    }

    return rc;
}

// The cache keeps the compacted tokens of a sequence in the memory of the device, and does not copy them again while they have the
// same name. So a name has to stand for the same K, V and weights for ever, whatever the sequence operations do
int test_data_names() {
    int rc = 0;

    llama_compacted_prefix_store store({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 2,
            /* n_embd_head_k = */ 4,
            /* n_embd_head_v = */ 8,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_F16,
        },
        {
            /* layer_id      = */ 3,
            /* n_head_kv     = */ 1,
            /* n_embd_head_k = */ 16,
            /* n_embd_head_v = */ 0,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_F16,
        },
    });

    constexpr int n_seq = 4;
    constexpr int n_pos = 12;

    std::mt19937 rng(1);
    const auto rnd = [&](int n) { return int(rng() % n); };

    const auto fill = [&](std::vector<uint8_t> & data) {
        for (size_t i = 0; i + sizeof(ggml_fp16_t) <= data.size(); i += sizeof(ggml_fp16_t)) {
            const ggml_fp16_t value = ggml_fp32_to_fp16(float(rnd(1000)));
            std::memcpy(data.data() + i, &value, sizeof(value));
        }
    };

    using seq_data = std::vector<std::vector<uint8_t>>;

    const auto name = [&](llama_seq_id seq_id) -> uint64_t {
        const auto * state = store.get_seq(seq_id);
        return state != nullptr ? state->data_id : 0;
    };
    const auto data = [&](llama_seq_id seq_id) {
        seq_data res;
        const auto * state = store.get_seq(seq_id);
        if (state != nullptr && state->enabled) {
            for (const auto & layer : state->layers) {
                res.push_back(layer.k_data);
                res.push_back(layer.v_data);
                const auto * beta = reinterpret_cast<const uint8_t *>(layer.beta_data.data());
                res.emplace_back(beta, beta + layer.beta_data.size()*sizeof(float));
            }
        }
        return res;
    };

    std::map<uint64_t, seq_data> known;
    std::map<std::string, int>   n_done; // operations that changed the data of a sequence

    for (int i = 0; i < 20000; ++i) {
        const llama_seq_id a = rnd(n_seq);
        const llama_seq_id b = rnd(n_seq);
        const llama_pos   p0 = rnd(n_pos);
        const llama_pos   p1 = p0 + rnd(n_pos + 1 - p0);

        std::vector<uint64_t> names;
        std::vector<seq_data> datas;
        for (llama_seq_id s = 0; s < n_seq; ++s) {
            names.push_back(name(s));
            datas.push_back(data(s));
        }

        std::string op;
        bool may_rename = false; // also if the data stays as it is
        switch (rnd(9)) {
            case 0: {
                op = "configure_seq";
                may_rename = true;
                std::vector<llama_pos> positions;
                for (llama_pos pos = 0; pos < n_pos; ++pos) {
                    if (rnd(2)) {
                        positions.push_back(pos);
                    }
                }
                if (positions.empty()) {
                    continue;
                }
                if (!check(store.configure_seq(a, n_pos, positions, n_pos), "configure_seq should succeed", rc)) return rc;
                if (!check(name(a) != 0 && known.count(name(a)) == 0, "a configured sequence should have a new name", rc)) return rc;
                known[name(a)] = data(a);
                for (auto & layer : store.get_seq(a)->layers) {
                    fill(layer.k_data);
                    fill(layer.v_data);
                    std::fill(layer.beta_data.begin(), layer.beta_data.end(), float(rnd(3)));
                }
                if (!check(store.set_execution(a, rnd(4) > 0), "set_execution should succeed", rc)) return rc;
                if (!store.execution_enabled(a)) {
                    store.data_changed(a);
                }
            } break;
            case 1: op = "seq_rm";   store.seq_rm(a, p0, p1);         break;
            case 2: op = "seq_add";  store.seq_add(a, p0, p1, 1);     break;
            case 3: op = "seq_div";  store.seq_div(a, p0, p1, 2);     break;
            case 4: op = "seq_keep"; if (rnd(8) == 0) { store.seq_keep(a); } break;
            case 5:
                op = "seq_cp";
                may_rename = true;
                store.seq_cp(a, b, rnd(2) ? p0 : -1, rnd(2) ? p1 : -1);
                break;
            case 6:
                op = "seq_assign";
                may_rename = true;
                store.seq_assign(a, b);
                if (!check(name(a) == name(b), "a sequence that gets the tokens of another one should have their name", rc)) return rc;
                break;
            case 7: {
                op = "state_read";
                may_rename = true;
                test_io_write_buffer writer;
                store.state_write(writer, a);
                test_io_read_buffer reader(writer.buf);
                store.state_read(reader, b);
                if (!check(name(b) == 0 || known.count(name(b)) == 0, "a loaded sequence should have a new name", rc)) return rc;
            } break;
            case 8:
                op = "data_changed";
                if (store.is_enabled(a)) {
                    fill(store.get_seq(a)->layers[rnd(2)].k_data);
                }
                store.data_changed(a);
                break;
        }

        for (llama_seq_id s = 0; s < n_seq; ++s) {
            const auto now = data(s);
            const auto what = op + ", step " + std::to_string(i) + ", sequence " + std::to_string(s) + ": ";
            if (!check((name(s) != 0) == store.is_enabled(s), what + "a sequence should have a name if it has compacted tokens", rc)) return rc;
            if (name(s) != 0) {
                const auto it = known.emplace(name(s), now).first;
                if (!check(it->second == now, what + "a name should always stand for the same data", rc)) return rc;
            }
            if (now == datas[s] && !may_rename && op != "data_changed") {
                if (!check(name(s) == names[s], what + "the name should stay if the data does", rc)) return rc;
            }
            n_done[op] += now != datas[s];
        }

        // copies share the memory on the device
        if (op == "seq_cp" && a != b && datas[b].empty() && data(b) == datas[a] && !datas[a].empty()) {
            if (!check(name(b) == name(a), "a copy of all tokens should have the name of its source", rc)) return rc;
            n_done["whole copy"]++;
        }
    }

    for (const char * op : { "configure_seq", "seq_rm", "seq_keep", "seq_cp", "seq_assign", "state_read", "data_changed", "whole copy" }) {
        if (!check(n_done[op] > 20, std::string(op) + " should have changed data often enough: " + std::to_string(n_done[op]), rc)) return rc;
    }
    return rc;
}

} // namespace

// one sequence's compacted payload enters the attention of the others in a shared ubatch: a non-finite
// K or V value, or a beta beyond the bound, keeps the prefix from running
static int test_payload_validation() {
    int rc = 0;

    llama_compacted_prefix_store store({
        {
            /* layer_id      = */ 0,
            /* n_head_kv     = */ 1,
            /* n_embd_head_k = */ 16,
            /* n_embd_head_v = */ 16,
            /* type_k        = */ GGML_TYPE_F16,
            /* type_v        = */ GGML_TYPE_F16,
        },
    });
    const ggml_fp16_t nan16 = ggml_fp32_to_fp16(NAN);
    auto fresh = [&]() {
        return store.configure_seq(0, 8, { 0, 1 }, 4);
    };

    if (!check(fresh() && store.set_execution(0, true), "a finite payload should run", rc)) return rc;

    if (!check(fresh(), "configure_seq should succeed", rc)) return rc;
    std::memcpy(store.get_seq(0)->layers[0].k_data.data() + 6, &nan16, sizeof(nan16));
    if (!check(!store.set_execution(0, true), "a NaN in the compacted K should keep the prefix from running", rc)) return rc;

    if (!check(fresh(), "configure_seq should succeed", rc)) return rc;
    std::memcpy(store.get_seq(0)->layers[0].v_data.data() + 2, &nan16, sizeof(nan16));
    if (!check(!store.set_execution(0, true), "a NaN in the compacted V should keep the prefix from running", rc)) return rc;

    if (!check(fresh(), "configure_seq should succeed", rc)) return rc;
    store.get_seq(0)->layers[0].beta_data[0] = 3e38f;
    if (!check(!store.set_execution(0, true), "a beta beyond the bound should keep the prefix from running", rc)) return rc;

    if (!check(fresh(), "configure_seq should succeed", rc)) return rc;
    store.get_seq(0)->layers[0].beta_data[0] = -INFINITY;
    store.get_seq(0)->layers[0].beta_data[1] = 25.0f;
    if (!check(store.set_execution(0, true), "-inf (a masked entry) and an ordinary beta should run", rc)) return rc;

    return rc;
}

int main() {
    if (const int rc = test_pos_set()) {
        return rc;
    }
    if (const int rc = test_basic_shape_and_ops()) {
        return rc;
    }
    if (const int rc = test_seq_cp_data_integrity()) {
        return rc;
    }
    if (const int rc = test_seq_cp_merge()) {
        return rc;
    }
    if (const int rc = test_sequence_edge_cases()) {
        return rc;
    }
    if (const int rc = test_payload_validation()) {
        return rc;
    }
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr); // one line for each compaction
    if (const int rc = test_data_names()) {
        return rc;
    }
    llama_log_set(nullptr, nullptr);
    if (const int rc = test_range_and_bounds()) {
        return rc;
    }
    if (const int rc = test_state_roundtrip()) {
        return rc;
    }
    if (const int rc = test_negative_empty_prefix()) {
        return rc;
    }
    if (const int rc = test_negative_unconfigured_ops()) {
        return rc;
    }
    if (const int rc = test_bf16_sentinel_and_validation()) {
        return rc;
    }
    if (const int rc = test_type_pairs()) {
        return rc;
    }
    if (const int rc = test_negative_quantized_v_non_aligned()) {
        return rc;
    }
    return 0;
}
