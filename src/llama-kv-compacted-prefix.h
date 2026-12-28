#pragma once

#include "llama-cparams.h"
#include "llama.h"

#include <cstdint>
#include <map>
#include <utility>
#include <vector>

class llama_io_write_i;
class llama_io_read_i;

// a set of positions: sorted ranges [first, second) that do not touch each other
class llama_pos_set {
public:
    llama_pos_set() = default;
    llama_pos_set(llama_pos p0, llama_pos p1) { add(p0, p1); }

    explicit llama_pos_set(std::vector<llama_pos> positions);

    bool empty() const { return ranges.empty(); }
    bool has(llama_pos pos) const;

    uint32_t count() const;

    // the first position, and the one after the last (-1: empty)
    llama_pos begin() const { return ranges.empty() ? -1 : ranges.front().first; }
    llama_pos end()   const { return ranges.empty() ? -1 : ranges.back().second; }

    void add(llama_pos p0, llama_pos p1);
    void rm (llama_pos p0, llama_pos p1);

    void add(const llama_pos_set & other);
    void rm (const llama_pos_set & other);

    void clear() { ranges.clear(); }

    // moves the positions in [p0, p1) like seq_add() and seq_div() move tokens: a position below 0 is removed
    void shift(llama_pos p0, llama_pos p1, llama_pos delta);
    void div  (llama_pos p0, llama_pos p1, int d);

    const std::vector<std::pair<llama_pos, llama_pos>> & get_ranges() const { return ranges; }

private:
    std::vector<std::pair<llama_pos, llama_pos>> ranges;
};

struct llama_compacted_prefix_layer_layout {
    uint32_t layer_id = 0;
    uint32_t n_head_kv = 0;
    uint32_t n_embd_head_k = 0;
    uint32_t n_embd_head_v = 0;
    ggml_type type_k = GGML_TYPE_COUNT;
    ggml_type type_v = GGML_TYPE_COUNT;
};

class llama_compacted_prefix_store {
public:
    static constexpr const char * k_quantized_cache_error =
        "compacted-prefix store requires cache types where head_dim is a multiple of the quantization block size";

    struct layer_storage {
        llama_compacted_prefix_layer_layout layout;
        uint32_t n_compacted_tokens = 0;

        std::vector<uint8_t> k_data;
        std::vector<float>   beta_data;
        std::vector<uint8_t> v_data;

        // positions that each token has moved (seq_add, seq_div) since its K was rotated for its position, like
        // the shift of a live cell: the next K-shift rotates k_data and clears this. Empty: no token has moved
        std::vector<llama_pos> k_shift;

        void configure(uint32_t n_tokens);
        void clear(bool data);

        size_t allocated_bytes() const;

        // Per-layer zero-beta cache for flash attention eligibility.
        // Updated when beta values are written or cleared.
        void update_zero_beta_cache();
        bool is_zero_beta() const { return zero_beta_cached; }

    private:
        bool zero_beta_cached = true;
    };

    struct sequence_state {
        bool enabled = false;

        // V4-J: IMROPE model flag. When true, is_pos_2d() batches are allowed
        // in execution. K/V data already has IMROPE rotations applied; causal
        // masking uses scalar positions only.
        bool is_imrope = false;

        // Snapshot of the logical prefix length represented at configure time.
        // Sequence operations mutate compacted token positions but do not infer a
        // new original logical-prefix length.
        uint32_t logical_token_count = 0;

        // The positions the compacted tokens stand for. A compaction of [p0, p1) replaces all of them, also those of the
        // tokens it drops: the sequence ends after the last one even if it has no live cell, and a decode continues there.
        llama_pos_set replaced;

        // The replaced positions whose cells are still in the cache. They are not attended while the prefix is in use, and a
        // reclaim or a sequence operation frees them. A sequence has no other cell at a replaced position: a cell that is
        // copied to one takes that position out of the replaced ones.
        llama_pos_set hidden;

        // The first replaced position, and the end of the last one (-1: the caller of configure_seq() did not give it).
        llama_pos range_pos0       = 0;
        llama_pos live_suffix_pos0 = -1;

        std::vector<llama_pos> logical_positions;
        std::vector<layer_storage> layers;

        // Names the K, V and weights of the tokens: the store gives them a new name after every change, and never uses one twice.
        // A copy of all the tokens has the name of its source. 0: there are none.
        // The cache keeps the tokens in the memory of the device too, and knows by the name if it has the current ones.
        uint64_t data_id = 0;

        void clear(bool data);

        uint32_t compacted_token_count() const;
        llama_pos pos_min() const;
        llama_pos pos_max() const;

        size_t allocated_bytes() const;

        // adds the moves of the tokens (one per logical position) to the pending rotation of every layer
        void add_k_shift(const std::vector<llama_pos> & moves);

        bool set_execution_enabled(bool enabled);
        bool is_execution_enabled() const;

        // Returns true when all beta values across all layers are zero.
        // This enables the flash-attention path since kq_b is unnecessary.
        bool is_zero_beta() const;

        bool hides_cells() const { return enabled && execution_enabled && !hidden.empty(); }

        bool has_token(llama_pos pos) const;
        bool has_token_in(llama_pos p0, llama_pos p1) const;

        // true if every compacted token is at one of these positions
        bool has_only(const llama_pos_set & positions) const;

        // call it after a change of the replaced positions
        void update_range();

    private:
        friend class llama_compacted_prefix_store;

        bool execution_enabled = false;
    };

    explicit llama_compacted_prefix_store(std::vector<llama_compacted_prefix_layer_layout> layouts = {});

    bool configure_seq(
            llama_seq_id seq_id,
            uint32_t logical_token_count,
            const std::vector<llama_pos> & logical_positions,
            llama_pos live_suffix_pos0 = -1,
            bool is_imrope = false,
            llama_pos range_pos0 = 0);

    void clear(bool data);
    void clear_seq(llama_seq_id seq_id, bool data = true);

    // The sequence operations of llama_memory_seq_*() on the compacted tokens. The cache applies them to the cells, and first
    // frees the hidden cells that an operation would show again.
    // They return true if a sequence has other compacted tokens than before, apart from their positions.
    bool seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1);
    bool seq_rm(llama_seq_id seq_id, const llama_pos_set & positions);

    // Adds the compacted tokens of the source in [p0, p1) to those of the target, where a copied token replaces the one at
    // its position. The target stays as it is if there is none to copy, or if only the target's are in use.
    bool seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1);

    // the target gets what the source has, and loses what it had: a copy between streams
    void seq_assign(llama_seq_id seq_id_src, llama_seq_id seq_id_dst);

    void seq_keep(llama_seq_id seq_id);

    // positions can repeat after these, as those of cells can
    bool seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift);
    void seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d);

    llama_pos seq_pos_min(llama_seq_id seq_id) const;
    llama_pos seq_pos_max(llama_seq_id seq_id) const;

    // true if the K of a sequence still has to be rotated for its new positions
    bool has_k_shift() const;

    bool is_enabled(llama_seq_id seq_id) const;
    bool set_execution(llama_seq_id seq_id, bool enabled);
    bool execution_enabled(llama_seq_id seq_id) const;

    // call it after a direct change of the K, V or weights of a sequence that is in use
    void data_changed(llama_seq_id seq_id);

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1) const;
    // the format of state_write(), without the state: part of llama_state_seq_compat_id()
    void state_write_layout(llama_io_write_i & io) const;
    bool state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1);

    size_t seq_allocated_bytes(llama_seq_id seq_id) const;
    size_t total_allocated_bytes() const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    sequence_state * get_seq(llama_seq_id seq_id);
    const sequence_state * get_seq(llama_seq_id seq_id) const;
    const std::vector<llama_compacted_prefix_layer_layout> & get_layouts() const;

private:
    static void normalize_range(llama_pos & p0, llama_pos & p1);
    static bool pos_in(llama_pos pos, llama_pos p0, llama_pos p1);

    // a compacted token: its sequence and its index there
    using token_ref = std::pair<const sequence_state *, uint32_t>;

    // gives a sequence these tokens, which can be its own ones or those of others
    void set_tokens(sequence_state & state, const std::vector<token_ref> & tokens) const;

    sequence_state & seq(llama_seq_id seq_id);
    const sequence_state & seq(llama_seq_id seq_id) const;

    std::vector<llama_compacted_prefix_layer_layout> layouts;
    std::vector<sequence_state> seq_states;

    uint64_t last_data_id = 0;
};
