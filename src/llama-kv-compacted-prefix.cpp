#include "llama-kv-compacted-prefix.h"

#include "ggml.h"
#include "llama-io.h"
#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>

namespace {
// 4: the replaced and the hidden positions instead of the bounds of one range
// 3: range_pos0 after live_suffix_pos0 (a version 2 state loads only if it starts at position 0)
constexpr uint32_t LLAMA_COMPACTED_PREFIX_STATE_VERSION = 4;

bool is_supported_compacted_type(ggml_type type, uint32_t head_dim_k, uint32_t head_dim_v) {
    // Scalar types always work.
    if (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_F32) {
        return true;
    }
    // Quantized types work when head_dim is a multiple of the block size
    // so that per-head data aligns on block boundaries.
    const int64_t blk = ggml_blck_size(type);
    if (blk <= 0) {
        return false;
    }
    // Check both K and V head dims (V may be 0 for V-less architectures).
    if (head_dim_k > 0 && (head_dim_k % blk) != 0) {
        return false;
    }
    if (head_dim_v > 0 && (head_dim_v % blk) != 0) {
        return false;
    }
    return true;
}

size_t compacted_tensor_bytes(ggml_type type, size_t n_elem_per_head, uint32_t n_head_kv) {
    return size_t(n_head_kv) * ggml_row_size(type, n_elem_per_head);
}

size_t compacted_token_bytes(ggml_type type, uint32_t n_embd_head) {
    return ggml_row_size(type, n_embd_head);
}

template<typename T>
void io_write_pod(llama_io_write_i & io, const T & value) {
    io.write(&value, sizeof(value));
}

template<typename T>
void io_read_pod(llama_io_read_i & io, T & value) {
    io.read(&value, sizeof(value));
}

void io_write_bytes(llama_io_write_i & io, const std::vector<uint8_t> & data) {
    const uint64_t n_bytes = data.size();
    io_write_pod(io, n_bytes);
    if (n_bytes > 0) {
        io.write(data.data(), n_bytes);
    }
}

void io_read_bytes(llama_io_read_i & io, std::vector<uint8_t> & data) {
    uint64_t n_bytes = 0;
    io_read_pod(io, n_bytes);
    // F-C-06: Practical max payload guard (2 GB) — the size_t::max check is tautological on 64-bit.
    constexpr uint64_t max_payload = uint64_t(2) * 1024 * 1024 * 1024;
    if (n_bytes > max_payload) {
        throw std::runtime_error("compacted-prefix byte payload too large (" + std::to_string(n_bytes) + " bytes)");
    }
    data.resize((size_t) n_bytes);
    if (n_bytes > 0) {
        io.read(data.data(), (size_t) n_bytes);
    }
}

void io_write_floats(llama_io_write_i & io, const std::vector<float> & data) {
    const uint64_t n_elem = data.size();
    io_write_pod(io, n_elem);
    if (n_elem > 0) {
        io.write(data.data(), n_elem * sizeof(float));
    }
}

void io_read_floats(llama_io_read_i & io, std::vector<float> & data) {
    uint64_t n_elem = 0;
    io_read_pod(io, n_elem);
    if (n_elem > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("compacted-prefix float payload too large");
    }
    data.resize((size_t) n_elem);
    if (n_elem > 0) {
        io.read(data.data(), (size_t) n_elem * sizeof(float));
    }
}

void io_write_pos_set(llama_io_write_i & io, const llama_pos_set & positions) {
    const uint32_t n_ranges = positions.get_ranges().size();
    io_write_pod(io, n_ranges);
    for (const auto & [p0, p1] : positions.get_ranges()) {
        io_write_pod(io, p0);
        io_write_pod(io, p1);
    }
}

void io_read_pos_set(llama_io_read_i & io, llama_pos_set & positions) {
    positions.clear();
    uint32_t n_ranges = 0;
    io_read_pod(io, n_ranges);
    for (uint32_t i = 0; i < n_ranges; ++i) {
        llama_pos p0 = -1;
        llama_pos p1 = -1;
        io_read_pod(io, p0);
        io_read_pod(io, p1);
        if (p0 < 0 || p1 <= p0 || (i > 0 && p0 <= positions.end())) {
            throw std::runtime_error("compacted-prefix restore: invalid range of positions");
        }
        positions.add(p0, p1);
    }
}

// a beta is -inf (a masked entry) or a finite logit offset; real fits stay far below the bound, which
// keeps beta finite when it is divided by the scale of the softmax (llm_graph_context::build_attn_mha)
constexpr float compacted_beta_max = 1e4f;

bool beta_valid(float b) {
    return b == -INFINITY || (std::isfinite(b) && std::fabs(b) <= compacted_beta_max);
}

// every element of rows of n_elem values of the given type is finite once converted to float
bool payload_finite(const std::vector<uint8_t> & data, ggml_type type, uint32_t n_elem) {
    if (data.empty() || n_elem == 0) {
        return true;
    }
    const size_t row_size = ggml_row_size(type, n_elem);
    if (row_size == 0 || data.size() % row_size != 0) {
        return false;
    }
    const auto * traits = ggml_get_type_traits(type);
    std::vector<float> row(n_elem);
    for (size_t off = 0; off < data.size(); off += row_size) {
        if (type == GGML_TYPE_F32) {
            std::memcpy(row.data(), data.data() + off, size_t(n_elem) * sizeof(float));
        } else if (traits != nullptr && traits->to_float != nullptr) {
            traits->to_float(data.data() + off, row.data(), n_elem);
        } else {
            return false;
        }
        for (const float x : row) {
            if (!std::isfinite(x)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

llama_pos_set::llama_pos_set(std::vector<llama_pos> positions) {
    std::sort(positions.begin(), positions.end());
    for (const llama_pos pos : positions) {
        add(pos, pos + 1);
    }
}

bool llama_pos_set::has(llama_pos pos) const {
    // the first range that starts after pos: only the one before it can hold pos
    const auto it = std::upper_bound(ranges.begin(), ranges.end(), pos, [](llama_pos p, const auto & r) { return p < r.first; });
    return it != ranges.begin() && pos < std::prev(it)->second;
}

uint32_t llama_pos_set::count() const {
    uint32_t res = 0;
    for (const auto & [p0, p1] : ranges) {
        res += p1 - p0;
    }
    return res;
}

void llama_pos_set::add(llama_pos p0, llama_pos p1) {
    if (p0 >= p1) {
        return;
    }
    if (ranges.empty() || p0 > ranges.back().second) {
        ranges.emplace_back(p0, p1);
        return;
    }
    // join the ranges that overlap or touch the new one
    const auto first = std::find_if(ranges.begin(), ranges.end(), [&](const auto & r) { return r.second >= p0; });
    auto last = first;
    for (; last != ranges.end() && last->first <= p1; ++last) {
        p0 = std::min(p0, last->first);
        p1 = std::max(p1, last->second);
    }
    ranges.insert(ranges.erase(first, last), { p0, p1 });
}

void llama_pos_set::rm(llama_pos p0, llama_pos p1) {
    if (p0 >= p1) {
        return;
    }
    std::vector<std::pair<llama_pos, llama_pos>> res;
    res.reserve(ranges.size() + 1);
    for (const auto & [r0, r1] : ranges) {
        if (r0 < std::min(r1, p0)) {
            res.emplace_back(r0, std::min(r1, p0));
        }
        if (std::max(r0, p1) < r1) {
            res.emplace_back(std::max(r0, p1), r1);
        }
    }
    ranges = std::move(res);
}

void llama_pos_set::add(const llama_pos_set & other) {
    for (const auto & [p0, p1] : other.ranges) {
        add(p0, p1);
    }
}

void llama_pos_set::rm(const llama_pos_set & other) {
    for (const auto & [p0, p1] : other.ranges) {
        rm(p0, p1);
    }
}

void llama_pos_set::shift(llama_pos p0, llama_pos p1, llama_pos delta) {
    // a position stays within [0, max]
    const auto to_pos = [&](int64_t pos) {
        return (llama_pos) std::clamp<int64_t>(pos + delta, 0, std::numeric_limits<llama_pos>::max());
    };
    llama_pos_set moved;
    for (const auto & [r0, r1] : ranges) {
        if (std::max(r0, p0) < std::min(r1, p1)) {
            moved.add(to_pos(std::max(r0, p0)), to_pos(std::min(r1, p1)));
        }
    }
    rm(p0, p1);
    add(moved);
}

void llama_pos_set::div(llama_pos p0, llama_pos p1, int d) {
    llama_pos_set moved;
    for (const auto & [r0, r1] : ranges) {
        if (std::max(r0, p0) < std::min(r1, p1)) {
            moved.add(std::max(r0, p0) / d, (std::min(r1, p1) - 1) / d + 1);
        }
    }
    rm(p0, p1);
    add(moved);
}

void llama_compacted_prefix_store::layer_storage::configure(uint32_t n_tokens) {
    // Sentinel check: types must be explicitly initialized before use.
    if (layout.type_k >= GGML_TYPE_COUNT || layout.type_v >= GGML_TYPE_COUNT) {
        throw std::runtime_error("compacted-prefix layout has uninitialized type");
    }

    if (!is_supported_compacted_type(layout.type_k, layout.n_embd_head_k, layout.n_embd_head_v) ||
        !is_supported_compacted_type(layout.type_v, layout.n_embd_head_k, layout.n_embd_head_v)) {
        throw std::runtime_error(k_quantized_cache_error);
    }

    // BF16 trait validation: ensure conversion functions are available.
    if (layout.type_k == GGML_TYPE_BF16 || layout.type_v == GGML_TYPE_BF16) {
        const auto * traits_k = ggml_get_type_traits(layout.type_k);
        const auto * traits_v = ggml_get_type_traits(layout.type_v);
        if (traits_k->from_float_ref == nullptr || traits_v->from_float_ref == nullptr) {
            throw std::runtime_error("compacted-prefix BF16 layout missing from_float_ref conversion");
        }
    }

    n_compacted_tokens = n_tokens;

    const size_t k_elems = size_t(layout.n_embd_head_k) * n_tokens;
    const size_t v_elems = size_t(layout.n_embd_head_v) * n_tokens;

    k_data.resize(compacted_tensor_bytes(layout.type_k, k_elems, layout.n_head_kv));
    beta_data.resize(size_t(layout.n_head_kv) * n_tokens);
    v_data.resize(compacted_tensor_bytes(layout.type_v, v_elems, layout.n_head_kv));
}

void llama_compacted_prefix_store::layer_storage::clear(bool data) {
    n_compacted_tokens = 0;
    k_data.clear();
    beta_data.clear();
    v_data.clear();
    k_shift.clear();
    zero_beta_cached = true;
    if (data) {
        k_data.shrink_to_fit();
        beta_data.shrink_to_fit();
        v_data.shrink_to_fit();
    }
}

void llama_compacted_prefix_store::layer_storage::update_zero_beta_cache() {
    zero_beta_cached = true;
    for (float b : beta_data) {
        if (b != 0.0f) {
            zero_beta_cached = false;
            return;
        }
    }
}

size_t llama_compacted_prefix_store::layer_storage::allocated_bytes() const {
    return k_data.size() + beta_data.size() * sizeof(float) + v_data.size();
}

void llama_compacted_prefix_store::sequence_state::clear(bool data) {
    enabled = false;
    execution_enabled = false;
    is_imrope = false;
    logical_token_count = 0;
    replaced.clear();
    hidden.clear();
    live_suffix_pos0 = -1;
    range_pos0 = 0;
    logical_positions.clear();
    data_id = 0;

    for (auto & layer : layers) {
        layer.clear(true);
    }

    if (data) {
        layers.clear();
        layers.shrink_to_fit();
    }
}

uint32_t llama_compacted_prefix_store::sequence_state::compacted_token_count() const {
    return static_cast<uint32_t>(std::min(logical_positions.size(),
                                          size_t(std::numeric_limits<uint32_t>::max())));  // m-09: fix narrowing warning
}

// the replaced positions bound the sequence even where the first or the last token of the range was not kept
llama_pos llama_compacted_prefix_store::sequence_state::pos_min() const {
    if (!enabled || logical_positions.empty()) {
        return -1;
    }

    const llama_pos min_kept = *std::min_element(logical_positions.begin(), logical_positions.end());
    return replaced.empty() ? min_kept : std::min(min_kept, replaced.begin());
}

llama_pos llama_compacted_prefix_store::sequence_state::pos_max() const {
    if (!enabled || logical_positions.empty()) {
        return -1;
    }

    const llama_pos max_kept = *std::max_element(logical_positions.begin(), logical_positions.end());
    return replaced.empty() ? max_kept : std::max(max_kept, replaced.end() - 1);
}

bool llama_compacted_prefix_store::sequence_state::has_token(llama_pos pos) const {
    return std::find(logical_positions.begin(), logical_positions.end(), pos) != logical_positions.end();
}

bool llama_compacted_prefix_store::sequence_state::has_token_in(llama_pos p0, llama_pos p1) const {
    return std::any_of(logical_positions.begin(), logical_positions.end(), [&](llama_pos pos) { return pos_in(pos, p0, p1); });
}

bool llama_compacted_prefix_store::sequence_state::has_only(const llama_pos_set & positions) const {
    return std::all_of(logical_positions.begin(), logical_positions.end(), [&](llama_pos pos) { return positions.has(pos); });
}

void llama_compacted_prefix_store::sequence_state::update_range() {
    range_pos0       = std::max(0, replaced.begin());
    live_suffix_pos0 = replaced.end();
}

size_t llama_compacted_prefix_store::sequence_state::allocated_bytes() const {
    size_t total = 0;
    for (const auto & layer : layers) {
        total += layer.allocated_bytes();
    }
    return total;
}

void llama_compacted_prefix_store::sequence_state::add_k_shift(const std::vector<llama_pos> & moves) {
    if (std::all_of(moves.begin(), moves.end(), [](llama_pos d) { return d == 0; })) {
        return;
    }
    for (auto & layer : layers) {
        layer.k_shift.resize(moves.size(), 0);
        for (size_t i = 0; i < moves.size(); ++i) {
            layer.k_shift[i] += moves[i];
        }
    }
}

bool llama_compacted_prefix_store::sequence_state::set_execution_enabled(bool enabled_) {
    if (!enabled_) {
        execution_enabled = false;
        return true;
    }

    if (!enabled || logical_positions.empty() || layers.empty()) {
        return false;
    }

    const uint32_t n_tokens = logical_positions.size();
    int32_t n_zero_beta = 0;
    for (auto & layer : layers) {
        if (layer.n_compacted_tokens != n_tokens) {
            return false;
        }
        // a compaction and a restored state both pass here. In a ubatch shared with other sequences the
        // compacted K and V enter their attention and beta is added to their rows (masked with -inf), so
        // a non-finite value, or a beta that overflows once the ALiBi slope is divided out, would reach
        // their logits: refuse to run such a prefix
        bool beta_ok = true;
        for (const float b : layer.beta_data) {
            beta_ok = beta_ok && beta_valid(b);
        }
        if (!beta_ok ||
            !payload_finite(layer.k_data, layer.layout.type_k, layer.layout.n_embd_head_k) ||
            !payload_finite(layer.v_data, layer.layout.type_v, layer.layout.n_embd_head_v)) {
            LLAMA_LOG_WARN("%s: compacted prefix of layer %u holds a non-finite value or a beta beyond +/-%g; not enabled\n",
                           __func__, layer.layout.layer_id, (double) compacted_beta_max);
            return false;
        }
        // Update per-layer zero-beta cache before execution begins.
        layer.update_zero_beta_cache();
        if (layer.is_zero_beta()) {
            n_zero_beta++;
        }
    }

    LLAMA_LOG_DEBUG("%s: compacted prefix enabled — %d/%zu layers zero-beta (flash-eligible)\n",
                    __func__, n_zero_beta, layers.size());

    execution_enabled = true;
    return true;
}

bool llama_compacted_prefix_store::sequence_state::is_execution_enabled() const {
    return execution_enabled;
}

bool llama_compacted_prefix_store::sequence_state::is_zero_beta() const {
    for (const auto & layer : layers) {
        if (!layer.is_zero_beta()) {
            return false;
        }
    }
    return true;
}

llama_compacted_prefix_store::llama_compacted_prefix_store(std::vector<llama_compacted_prefix_layer_layout> layouts)
    : layouts(std::move(layouts)), seq_states(LLAMA_MAX_SEQ) {
}

bool llama_compacted_prefix_store::configure_seq(
        llama_seq_id seq_id,
        uint32_t logical_token_count,
        const std::vector<llama_pos> & logical_positions,
        llama_pos live_suffix_pos0,
        bool is_imrope,
        llama_pos range_pos0) {
    if (seq_id < 0 || size_t(seq_id) >= seq_states.size()) {
        return false;
    }
    if (range_pos0 < 0) {
        throw std::runtime_error("compacted-prefix range_pos0 must be >= 0");
    }
    for (llama_pos pos : logical_positions) {
        if (pos < 0) {
            throw std::runtime_error("compacted-prefix logical positions must be >= 0");
        }
    }
    if (live_suffix_pos0 < -1) {
        throw std::runtime_error("compacted-prefix live_suffix_pos0 must be >= -1");
    }
    if (logical_positions.size() > logical_token_count) {
        throw std::runtime_error("compacted-prefix logical_positions.size() must not exceed logical_token_count");
    }

    auto & state = seq(seq_id);
    state.clear(false);
    state.enabled = !logical_positions.empty();
    state.is_imrope = is_imrope;
    state.logical_token_count = logical_token_count;
    // without the end of the range (-1) the tokens stand for their own positions only
    state.replaced.add(range_pos0, live_suffix_pos0);
    state.hidden = state.replaced;
    state.update_range();
    state.logical_positions = logical_positions;
    state.layers.resize(layouts.size());

    for (size_t i = 0; i < layouts.size(); ++i) {
        state.layers[i].layout = layouts[i];
        state.layers[i].configure(logical_positions.size());
    }
    state.data_id = ++last_data_id;

    return true;
}

void llama_compacted_prefix_store::clear(bool data) {
    for (size_t i = 0; i < seq_states.size(); ++i) {
        clear_seq((llama_seq_id) i, data);
    }
}

void llama_compacted_prefix_store::clear_seq(llama_seq_id seq_id, bool data) {
    if (seq_id < 0 || size_t(seq_id) >= seq_states.size()) {
        return;
    }

    auto & state = seq(seq_id);
    state.clear(data);

    if (!data) {
        state.layers.resize(layouts.size());
        for (size_t i = 0; i < layouts.size(); ++i) {
            state.layers[i].layout = layouts[i];
        }
    }
}

void llama_compacted_prefix_store::set_tokens(sequence_state & state, const std::vector<token_ref> & tokens) const {
    const uint32_t n_tokens = tokens.size();

    // the tokens can be those of the state itself: replace them at the end
    std::vector<llama_pos>     positions(n_tokens);
    std::vector<layer_storage> layers(layouts.size());

    for (uint32_t i = 0; i < n_tokens; ++i) {
        positions[i] = tokens[i].first->logical_positions.at(tokens[i].second);
    }

    for (size_t il = 0; il < layouts.size(); ++il) {
        auto & dst = layers[il];
        dst.layout = layouts[il];
        dst.configure(n_tokens);

        const size_t size_k = compacted_token_bytes(dst.layout.type_k, dst.layout.n_embd_head_k);
        const size_t size_v = compacted_token_bytes(dst.layout.type_v, dst.layout.n_embd_head_v);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const auto & src   = tokens[i].first->layers.at(il);
            const size_t i_src = tokens[i].second;
            const size_t n_src = src.n_compacted_tokens;

            GGML_ASSERT(i_src < n_src);
            GGML_ASSERT(src.k_data.size()    >= n_src * src.layout.n_head_kv * size_k);
            GGML_ASSERT(src.v_data.size()    >= n_src * src.layout.n_head_kv * size_v);
            GGML_ASSERT(src.beta_data.size() >= n_src * src.layout.n_head_kv);

            for (size_t head = 0; head < dst.layout.n_head_kv; ++head) {
                const size_t j_src = head * n_src    + i_src;
                const size_t j_dst = head * n_tokens + i;

                std::copy_n(src.k_data.data() + j_src * size_k, size_k, dst.k_data.data() + j_dst * size_k);
                std::copy_n(src.v_data.data() + j_src * size_v, size_v, dst.v_data.data() + j_dst * size_v);
                dst.beta_data[j_dst] = src.beta_data[j_src];
            }

            if (!src.k_shift.empty()) {
                dst.k_shift.resize(n_tokens, 0);
                dst.k_shift[i] = src.k_shift.at(i_src);
            }
        }
        // the graph leaves out the beta of a layer where all of it is zero
        dst.update_zero_beta_cache();
    }

    state.logical_positions = std::move(positions);
    state.layers            = std::move(layers);
}

bool llama_compacted_prefix_store::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    normalize_range(p0, p1);

    if (seq_id >= 0) {
        return seq_rm(seq_id, llama_pos_set(p0, p1));
    }

    bool removed = false;
    for (size_t i = 0; i < seq_states.size(); ++i) {
        removed |= seq_rm((llama_seq_id) i, llama_pos_set(p0, p1));
    }

    return removed;
}

bool llama_compacted_prefix_store::seq_rm(llama_seq_id seq_id, const llama_pos_set & positions) {
    auto & state = seq(seq_id);
    if (!state.enabled || positions.empty()) {
        return false;
    }

    state.replaced.rm(positions);
    state.hidden  .rm(positions);
    state.update_range();

    std::vector<token_ref> tokens;
    for (uint32_t i = 0; i < state.logical_positions.size(); ++i) {
        if (!positions.has(state.logical_positions[i])) {
            tokens.emplace_back(&state, i);
        }
    }

    if (tokens.size() == state.logical_positions.size()) {
        return false;
    }

    if (tokens.empty()) {
        clear_seq(seq_id, false);
    } else {
        set_tokens(state, tokens);
        state.data_id = ++last_data_id;
    }
    return true;
}

bool llama_compacted_prefix_store::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    normalize_range(p0, p1);

    if (seq_id_src < 0 || seq_id_dst < 0 || seq_id_src == seq_id_dst) {
        return false;
    }

    const auto & src = seq(seq_id_src);
    auto & dst = seq(seq_id_dst);

    const bool src_in_use = src.enabled && src.is_execution_enabled();
    const bool dst_in_use = dst.enabled && dst.is_execution_enabled();

    if (!src.enabled || !src.has_token_in(p0, p1) || (dst_in_use && !src_in_use)) {
        return false;
    }

    std::vector<token_ref> tokens;
    llama_pos_set copied;
    for (uint32_t i = 0; i < src.logical_positions.size(); ++i) {
        const llama_pos pos = src.logical_positions[i];
        if (pos_in(pos, p0, p1)) {
            tokens.emplace_back(&src, i);
            copied.add(pos, pos + 1);
        }
    }

    if (dst_in_use) {
        for (uint32_t i = 0; i < dst.logical_positions.size(); ++i) {
            if (!copied.has(dst.logical_positions[i])) {
                tokens.emplace_back(&dst, i);
            }
        }
        std::stable_sort(tokens.begin(), tokens.end(), [](const token_ref & a, const token_ref & b) {
            return a.first->logical_positions[a.second] < b.first->logical_positions[b.second];
        });
    } else {
        dst.clear(false);
    }

    const auto in_range = [&](llama_pos_set positions) {
        positions.rm(0, p0);
        positions.rm(p1, std::numeric_limits<llama_pos>::max());
        return positions;
    };

    // with none of its own, the target has exactly the tokens of the source if that is their number
    const bool is_whole = !dst_in_use && tokens.size() == src.logical_positions.size();

    set_tokens(dst, tokens);

    dst.data_id             = is_whole ? src.data_id : ++last_data_id;
    dst.enabled             = true;
    dst.execution_enabled   = src_in_use; // the source has passed the checks of set_execution_enabled()
    dst.is_imrope           = src.is_imrope;
    // both can have tokens that the other one does not have
    dst.logical_token_count = std::max({ dst.logical_token_count, src.logical_token_count, dst.compacted_token_count() });
    dst.replaced.add(in_range(src.replaced));
    if (!src_in_use) {
        // the cells of the source were copied, too
        dst.hidden = in_range(src.hidden);
    }
    dst.update_range();

    return true;
}

void llama_compacted_prefix_store::seq_assign(llama_seq_id seq_id_src, llama_seq_id seq_id_dst) {
    if (seq_id_src != seq_id_dst) {
        seq(seq_id_dst) = seq(seq_id_src);
    }
}

void llama_compacted_prefix_store::seq_keep(llama_seq_id seq_id) {
    for (size_t i = 0; i < seq_states.size(); ++i) {
        if ((llama_seq_id) i == seq_id) {
            continue;
        }
        clear_seq((llama_seq_id) i, true);
    }
}

bool llama_compacted_prefix_store::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (shift == 0 || seq_id < 0) {
        return false;
    }

    normalize_range(p0, p1);

    auto & state = seq(seq_id);
    if (!state.enabled) {
        return false;
    }

    // a token that would move below position 0 is dropped, as a cell is
    const bool removed = shift < 0 && seq_rm(seq_id, llama_pos_set(p0, (llama_pos) std::min<int64_t>(p1, -(int64_t) shift)));
    if (!state.enabled) {
        return removed;
    }

    std::vector<llama_pos> moves(state.logical_positions.size(), 0);
    for (size_t i = 0; i < moves.size(); ++i) {
        if (pos_in(state.logical_positions[i], p0, p1)) {
            state.logical_positions[i] += shift;
            moves[i] = shift;
        }
    }
    state.add_k_shift(moves);

    state.replaced.shift(p0, p1, shift);
    state.hidden  .shift(p0, p1, shift);
    state.update_range();

    return removed;
}

void llama_compacted_prefix_store::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (seq_id < 0) {
        return;
    }
    if (d == 0) {
        throw std::runtime_error("compacted-prefix seq_div does not support d == 0");
    }
    if (d == 1) {
        return;
    }

    normalize_range(p0, p1);

    auto & state = seq(seq_id);
    if (!state.enabled) {
        return;
    }

    std::vector<llama_pos> moves(state.logical_positions.size(), 0);
    for (size_t i = 0; i < moves.size(); ++i) {
        llama_pos & pos = state.logical_positions[i];
        if (pos_in(pos, p0, p1)) {
            moves[i] = pos / d - pos;
            pos /= d;
        }
    }
    state.add_k_shift(moves);

    state.replaced.div(p0, p1, d);
    state.hidden  .div(p0, p1, d);
    state.update_range();
}

llama_pos llama_compacted_prefix_store::seq_pos_min(llama_seq_id seq_id) const {
    if (seq_id < 0 || size_t(seq_id) >= seq_states.size()) {
        return -1;
    }
    return seq(seq_id).pos_min();
}

llama_pos llama_compacted_prefix_store::seq_pos_max(llama_seq_id seq_id) const {
    if (seq_id < 0 || size_t(seq_id) >= seq_states.size()) {
        return -1;
    }
    return seq(seq_id).pos_max();
}

bool llama_compacted_prefix_store::has_k_shift() const {
    // asked before every decode: the sequences without a prefix cost one check
    for (const auto & state : seq_states) {
        if (!state.enabled) {
            continue;
        }
        for (const auto & layer : state.layers) {
            if (!layer.k_shift.empty()) {
                return true;
            }
        }
    }
    return false;
}

bool llama_compacted_prefix_store::is_enabled(llama_seq_id seq_id) const {
    if (seq_id < 0 || size_t(seq_id) >= seq_states.size()) {
        return false;
    }
    return seq(seq_id).enabled;
}

bool llama_compacted_prefix_store::set_execution(llama_seq_id seq_id, bool enabled) {
    if (seq_id < 0 || size_t(seq_id) >= seq_states.size()) {
        return false;
    }

    // a compaction writes the K, V and weights before this
    if (enabled) {
        data_changed(seq_id);
    }

    return seq(seq_id).set_execution_enabled(enabled);
}

void llama_compacted_prefix_store::data_changed(llama_seq_id seq_id) {
    auto & state = seq(seq_id);
    if (state.enabled) {
        state.data_id = ++last_data_id;
    }
}

bool llama_compacted_prefix_store::execution_enabled(llama_seq_id seq_id) const {
    if (seq_id < 0 || size_t(seq_id) >= seq_states.size()) {
        return false;
    }

    const auto & state = seq(seq_id);
    return state.enabled && state.is_execution_enabled();
}

void llama_compacted_prefix_store::state_write(llama_io_write_i & io, llama_seq_id seq_id) const {
    io_write_pod(io, LLAMA_COMPACTED_PREFIX_STATE_VERSION);

    std::vector<llama_seq_id> saved_seq_ids;
    if (seq_id >= 0) {
        if (size_t(seq_id) >= seq_states.size()) {
            throw std::runtime_error("compacted-prefix state_write seq_id out of range");
        }
        if (is_enabled(seq_id)) {
            saved_seq_ids.push_back(seq_id);
        }
    } else {
        for (llama_seq_id cur = 0; cur < (llama_seq_id) seq_states.size(); ++cur) {
            if (is_enabled(cur)) {
                saved_seq_ids.push_back(cur);
            }
        }
    }

    const uint32_t n_seq = saved_seq_ids.size();
    io_write_pod(io, n_seq);

    for (llama_seq_id saved_seq_id : saved_seq_ids) {
        const auto & state = seq(saved_seq_id);

        io_write_pod(io, saved_seq_id);
        io_write_pod(io, state.logical_token_count);
        io_write_pos_set(io, state.replaced);
        io_write_pos_set(io, state.hidden);

        const uint8_t execution = state.is_execution_enabled() ? 1 : 0;
        io_write_pod(io, execution);

        const uint8_t imrope_flag = state.is_imrope ? 1 : 0;
        io_write_pod(io, imrope_flag);

        const uint32_t n_positions = state.logical_positions.size();
        io_write_pod(io, n_positions);
        if (n_positions > 0) {
            io.write(state.logical_positions.data(), size_t(n_positions) * sizeof(llama_pos));
        }

        const uint32_t n_layers = state.layers.size();
        io_write_pod(io, n_layers);

        for (const auto & layer : state.layers) {
            io_write_pod(io, layer.layout.layer_id);
            io_write_pod(io, layer.layout.n_head_kv);
            io_write_pod(io, layer.layout.n_embd_head_k);
            io_write_pod(io, layer.layout.n_embd_head_v);

            const int32_t type_k = (int32_t) layer.layout.type_k;
            const int32_t type_v = (int32_t) layer.layout.type_v;
            io_write_pod(io, type_k);
            io_write_pod(io, type_v);

            io_write_pod(io, layer.n_compacted_tokens);
            io_write_bytes(io, layer.k_data);
            io_write_floats(io, layer.beta_data);
            io_write_bytes(io, layer.v_data);
        }
    }
}

void llama_compacted_prefix_store::state_write_layout(llama_io_write_i & io) const {
    io_write_pod(io, LLAMA_COMPACTED_PREFIX_STATE_VERSION);
}

bool llama_compacted_prefix_store::state_read(llama_io_read_i & io, llama_seq_id seq_id) {
    // F-C-21: Clear existing state for full restore (seq_id == -1) to avoid stale data.
    if (seq_id < 0) {
        clear(false);
    }

    uint32_t version = 0;
    io_read_pod(io, version);
    if (version < 2 || version > LLAMA_COMPACTED_PREFIX_STATE_VERSION) {
        throw std::runtime_error("compacted-prefix state version mismatch");
    }

    uint32_t n_seq = 0;
    io_read_pod(io, n_seq);
    if (seq_id >= 0 && n_seq > 1) {
        throw std::runtime_error("per-sequence compacted-prefix state contains multiple sequences");
    }

    std::set<llama_seq_id> restored_seq_ids;

    for (uint32_t i = 0; i < n_seq; ++i) {
        llama_seq_id stored_seq_id = -1;
        uint32_t logical_token_count = 0;
        llama_pos live_suffix_pos0 = -1;
        uint8_t execution = 0;
        uint32_t n_positions = 0;
        uint32_t n_layers = 0;

        io_read_pod(io, stored_seq_id);
        io_read_pod(io, logical_token_count);
        llama_pos range_pos0 = -1;
        llama_pos_set replaced;
        llama_pos_set hidden;
        if (version >= 4) {
            io_read_pos_set(io, replaced);
            io_read_pos_set(io, hidden);
            llama_pos_set rest = hidden;
            rest.rm(replaced);
            if (!rest.empty()) {
                throw std::runtime_error("compacted-prefix restore: hidden positions that are not replaced");
            }
            range_pos0 = 0;
        } else {
            io_read_pod(io, live_suffix_pos0);
            if (version == 3) {
                io_read_pod(io, range_pos0);
            }
        }
        io_read_pod(io, execution);

        uint8_t imrope_flag = 0;
        io_read_pod(io, imrope_flag);

        io_read_pod(io, n_positions);

        std::vector<llama_pos> logical_positions(n_positions);
        if (n_positions > 0) {
            io.read(logical_positions.data(), size_t(n_positions) * sizeof(llama_pos));
        }

        io_read_pod(io, n_layers);
        if (n_layers != layouts.size()) {
            throw std::runtime_error("compacted-prefix layer count mismatch");
        }

        const llama_seq_id dst_seq_id = seq_id >= 0 ? seq_id : stored_seq_id;
        if (dst_seq_id < 0 || size_t(dst_seq_id) >= seq_states.size()) {
            throw std::runtime_error("compacted-prefix restore seq_id out of range");
        }
        if (!restored_seq_ids.insert(dst_seq_id).second) {
            throw std::runtime_error("duplicate compacted-prefix sequence restore entry");
        }

        if (range_pos0 < 0) {
            // version 2 did not store where the replaced range starts. A first kept position of 0 means
            // it started at 0 (every compaction before p0 > 0 was supported); a later one fits both a
            // later start (select keeps the earliest positions) and a scoring method that skipped the
            // first tokens, and the two need different cells hidden, so such a state is rejected
            const llama_pos first_kept = logical_positions.empty() ? 0 : *std::min_element(logical_positions.begin(), logical_positions.end());
            if (first_kept != 0) {
                throw std::runtime_error("compacted-prefix version 2 state does not start at position 0: "
                                         "its replaced range is unknown; compact the sequence again");
            }
            range_pos0 = 0;
        }
        if (!configure_seq(dst_seq_id, logical_token_count, logical_positions, live_suffix_pos0, imrope_flag != 0, range_pos0)) {
            throw std::runtime_error("failed to configure compacted-prefix sequence during restore");
        }

        auto & state = seq(dst_seq_id);
        if (version >= 4) {
            state.replaced = std::move(replaced);
            state.hidden   = std::move(hidden);
            state.update_range();
        }
        for (uint32_t layer_idx = 0; layer_idx < n_layers; ++layer_idx) {
            uint32_t layer_id = 0;
            uint32_t n_head_kv = 0;
            uint32_t n_embd_head_k = 0;
            uint32_t n_embd_head_v = 0;
            int32_t type_k_i = 0;
            int32_t type_v_i = 0;
            uint32_t n_compacted_tokens = 0;

            io_read_pod(io, layer_id);
            io_read_pod(io, n_head_kv);
            io_read_pod(io, n_embd_head_k);
            io_read_pod(io, n_embd_head_v);
            io_read_pod(io, type_k_i);
            io_read_pod(io, type_v_i);
            io_read_pod(io, n_compacted_tokens);

            const auto & expected = layouts.at(layer_idx);
            if (layer_id != expected.layer_id ||
                n_head_kv != expected.n_head_kv ||
                n_embd_head_k != expected.n_embd_head_k ||
                n_embd_head_v != expected.n_embd_head_v ||
                type_k_i != (int32_t) expected.type_k ||
                type_v_i != (int32_t) expected.type_v) {
                throw std::runtime_error("compacted-prefix layer layout mismatch during restore");
            }

            auto & layer = state.layers.at(layer_idx);
            if (n_compacted_tokens != layer.n_compacted_tokens) {
                throw std::runtime_error("compacted-prefix token count mismatch during restore");
            }

            // F-C-07: Validate expected sizes BEFORE reading payloads to avoid allocating garbage sizes.
            const size_t expected_k_size = compacted_tensor_bytes(layer.layout.type_k, layer.layout.n_embd_head_k * n_compacted_tokens, layer.layout.n_head_kv);
            const size_t expected_beta_size = size_t(layer.layout.n_head_kv) * n_compacted_tokens;
            const size_t expected_v_size = compacted_tensor_bytes(layer.layout.type_v, layer.layout.n_embd_head_v * n_compacted_tokens, layer.layout.n_head_kv);

            io_read_bytes(io, layer.k_data);
            io_read_floats(io, layer.beta_data);
            io_read_bytes(io, layer.v_data);

            if (layer.k_data.size() != expected_k_size ||
                layer.beta_data.size() != expected_beta_size ||
                layer.v_data.size() != expected_v_size) {
                throw std::runtime_error("compacted-prefix payload size mismatch during restore");
            }
            // beta is added to every row of a ubatch, also to the rows of other sequences (masked with
            // -inf there): a NaN, +inf or overflowing beta would reach their logits. -inf masks an entry.
            for (const float b : layer.beta_data) {
                if (!beta_valid(b)) {
                    throw std::runtime_error("compacted-prefix restore: beta is NaN, +inf or beyond the allowed range");
                }
            }
        }

        if (execution != 0 && !set_execution(dst_seq_id, true)) {
            throw std::runtime_error("failed to restore compacted-prefix execution state");
        }
    }

    if (seq_id >= 0 && restored_seq_ids.empty()) {
        clear_seq(seq_id, true);
    }

    return true;
}

size_t llama_compacted_prefix_store::seq_allocated_bytes(llama_seq_id seq_id) const {
    if (seq_id < 0 || size_t(seq_id) >= seq_states.size()) {
        return 0;
    }
    return seq(seq_id).allocated_bytes();
}

size_t llama_compacted_prefix_store::total_allocated_bytes() const {
    size_t total = 0;
    for (const auto & state : seq_states) {
        total += state.allocated_bytes();
    }
    return total;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_compacted_prefix_store::memory_breakdown() const {
    const size_t total = total_allocated_bytes();
    if (total == 0) {
        return {};
    }

    return {
        { ggml_backend_cpu_buffer_type(), total }
    };
}

llama_compacted_prefix_store::sequence_state * llama_compacted_prefix_store::get_seq(llama_seq_id seq_id) {
    if (seq_id < 0 || size_t(seq_id) >= seq_states.size()) {
        return nullptr;
    }
    return &seq(seq_id);
}

const llama_compacted_prefix_store::sequence_state * llama_compacted_prefix_store::get_seq(llama_seq_id seq_id) const {
    if (seq_id < 0 || size_t(seq_id) >= seq_states.size()) {
        return nullptr;
    }
    return &seq(seq_id);
}

const std::vector<llama_compacted_prefix_layer_layout> & llama_compacted_prefix_store::get_layouts() const {
    return layouts;
}

void llama_compacted_prefix_store::normalize_range(llama_pos & p0, llama_pos & p1) {
    if (p0 < 0) {
        p0 = 0;
    }
    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }
}

bool llama_compacted_prefix_store::pos_in(llama_pos pos, llama_pos p0, llama_pos p1) {
    return pos >= p0 && pos < p1;
}

llama_compacted_prefix_store::sequence_state & llama_compacted_prefix_store::seq(llama_seq_id seq_id) {
    return seq_states.at(seq_id);
}

const llama_compacted_prefix_store::sequence_state & llama_compacted_prefix_store::seq(llama_seq_id seq_id) const {
    return seq_states.at(seq_id);
}
