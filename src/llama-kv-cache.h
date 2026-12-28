#pragma once

#include "llama-batch.h"
#ifdef LLAMA_KV_COMPACTION
#include "llama-kv-compacted-prefix-exec.h"
#include "llama-kv-compacted-prefix.h"
#endif
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include <cstdlib>
#include <memory>
#include <set>
#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

#ifdef LLAMA_KV_COMPACTION
struct llama_kv_compact_pipeline_stats;
struct llama_kv_compact_self_study_config;
struct llama_kv_compact_self_study_stats;

#include "llama-kv-compact-on-policy.h"
#endif

//
// llama_kv_cache
//

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
        // lightning indexer keys are rotated with the indexer RoPE parameters
                       bool   is_indexer = false,
        // keep the K/V of the filtered layers (all if filter_mmap is null) in a file in this dir, mapped to host memory
                 const char *   mmap_dir = nullptr,
        const layer_filter_cb & filter_mmap = nullptr
#ifdef LLAMA_KV_COMPACTION
        // fork (modelai): keep this flag last, upstream passes the parameters above by position
        ,                bool   enable_compacted_prefix = true
#endif
        );

    ~llama_kv_cache() = default;

    // the K/V of layer il are in the file-backed host buffer
    bool layer_in_file(int32_t il) const { return kv_file_layers.count(il) > 0; }

    // t (or the tensor it views) is in a --kv-offload-dir file, also in a no-alloc load
    static bool tensor_in_file(const ggml_tensor * t);

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    uint32_t n_layers_in_file() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;

    bool get_has_shift() const;

    // fork (modelai): a K-shift or a copy between streams waits for the next memory update
    bool has_pending_update() const { return get_has_shift() || !sc_info.empty(); }

#ifdef LLAMA_KV_COMPACTION
    //
    // compacted-prefix internal API
    //

    // the compacted tokens replace the sequence's cells in [range_pos0, live_suffix_pos0)
    bool compacted_prefix_configure(
            llama_seq_id seq_id,
            uint32_t logical_token_count,
            const std::vector<llama_pos> & logical_positions,
            llama_pos live_suffix_pos0 = -1,
            llama_pos range_pos0 = 0);

    void compacted_prefix_clear(llama_seq_id seq_id = -1, bool data = true);

    bool compacted_prefix_enabled(llama_seq_id seq_id) const;
    bool compacted_prefix_set_execution(llama_seq_id seq_id, bool enabled);
    bool compacted_prefix_execution_enabled(llama_seq_id seq_id) const;

    size_t compacted_prefix_bytes(llama_seq_id seq_id = -1) const;
    uint32_t compacted_prefix_active_n_kv(llama_seq_id seq_id) const;
    // the cells that hold seq_id: the rows that it occupies in the cache, also those that its compacted prefix hides until a
    // reclaim. The compacted tokens themselves use no cells
    uint32_t seq_n_cells(llama_seq_id seq_id) const;
    // does seq_id_other hold a cell of seq_id at position p0 or later? seq_add() and seq_div() move such a cell for both
    bool seq_shares_cells(llama_seq_id seq_id, llama_seq_id seq_id_other, llama_pos p0) const;
    // frees the cells of seq_id that its compacted prefix replaces and moves the remaining cells of the
    // stream, of every sequence, to its front; the caller synchronizes the context first
    bool compacted_prefix_reclaim_live_kv(llama_seq_id seq_id);
    // a ubatch that runs a compacted prefix holds a single sequence: split the batch by sequence
    // when it has tokens of a sequence that runs one
    bool compacted_prefix_needs_seq_split(const llama_batch_allocr & balloc) const;
    // masks the cells of seq_id that its compacted prefix replaces and that are still in the cache
    // (no reclaim yet, or reclaim = false), so that the prefix is not attended twice
    void compacted_prefix_hide_replaced_cells(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, llama_seq_id seq_id) const;
    bool compacted_prefix_fit_from_live_kv(
            llama_seq_id seq_id,
            uint32_t target_tokens,
            llama_pos live_suffix_pos0,
            llama_kv_compact_pipeline_stats * stats = nullptr,
            llama_pos p0 = 0,
            uint32_t max_queries = 256,
            int nnls_iters = 2,
            float lambda = 1e-6f);
    bool compacted_prefix_select_from_live_kv(
            llama_seq_id seq_id,
            uint32_t target_tokens,
            llama_pos live_suffix_pos0,
            llama_kv_compact_pipeline_stats * stats = nullptr,
            llama_pos p0 = 0);
    bool compacted_prefix_omp_from_live_kv(
            llama_seq_id seq_id,
            uint32_t target_tokens,
            llama_pos live_suffix_pos0,
            llama_kv_compact_pipeline_stats * stats = nullptr,
            llama_pos p0 = 0,
            uint32_t max_queries = 256,
            int nnls_iters = 2,
            float lambda = 1e-6f);
    bool compacted_prefix_self_study_from_live_kv(
            struct llama_context * ctx,
            llama_seq_id seq_id,
            uint32_t target_tokens,
            llama_pos live_suffix_pos0,
            const llama_kv_compact_self_study_config & config,
            llama_kv_compact_self_study_stats * stats = nullptr,
            llama_pos p0 = 0);
    bool compacted_prefix_chunked_self_study_from_live_kv(
            struct llama_context * ctx,
            llama_seq_id seq_id,
            uint32_t target_tokens,
            llama_pos live_suffix_pos0,
            const llama_kv_compact_self_study_config & config,
            llama_kv_compact_self_study_stats * stats = nullptr,
            llama_pos p0 = 0,
            uint32_t chunk_size = 8192);
    bool compacted_prefix_nonuniform_from_live_kv(
            llama_seq_id seq_id,
            uint32_t target_tokens,
            llama_pos live_suffix_pos0,
            llama_kv_compact_pipeline_stats * stats = nullptr,
            llama_pos p0 = 0,
            uint32_t max_queries = 256,
            int nnls_iters = 2,
            float lambda = 1e-6f,
            uint32_t min_per_head = 4);
    bool compacted_prefix_chunked_from_live_kv(
            llama_seq_id seq_id,
            uint32_t target_tokens,
            llama_pos live_suffix_pos0,
            llama_kv_compact_pipeline_stats * stats = nullptr,
            llama_pos p0 = 0,
            uint32_t max_queries = 256,
            int nnls_iters = 2,
            float lambda = 1e-6f,
            uint32_t chunk_size = 8192);
    bool compacted_prefix_on_policy_from_live_kv(
            struct llama_context * ctx,
            llama_seq_id seq_id,
            uint32_t target_tokens,
            llama_pos live_suffix_pos0,
            llama_kv_compact_pipeline_stats * stats = nullptr,
            llama_pos p0 = 0,
            uint32_t max_queries = 256,
            int nnls_iters = 2,
            float lambda = 1e-6f,
            uint32_t n_generate_q = 128);
    bool compacted_prefix_iterative_on_policy_from_live_kv(
            struct llama_context * ctx,
            llama_seq_id seq_id,
            uint32_t target_tokens,
            llama_pos live_suffix_pos0,
            llama_kv_compact_pipeline_stats * stats = nullptr,
            llama_pos p0 = 0,
            const llama_kv_compact_on_policy_config & config = {});
    bool compacted_prefix_sequential_on_policy_from_live_kv(
            struct llama_context * ctx,
            llama_seq_id seq_id,
            uint32_t target_tokens,
            llama_pos live_suffix_pos0,
            llama_kv_compact_pipeline_stats * stats = nullptr,
            llama_pos p0 = 0,
            const llama_kv_compact_sequential_config & config = {});

    bool compacted_prefix_layer_layout_for_solver(int32_t il, llama_compacted_prefix_layer_layout & out) const;
    bool compacted_prefix_seq_positions(llama_seq_id seq_id, llama_pos p0, llama_pos p1, std::vector<llama_pos> & out) const;
    bool compacted_prefix_copy_k_head_f32(int32_t il, llama_seq_id seq_id, uint32_t head_kv, const std::vector<llama_pos> & positions, std::vector<float> & out) const;
    bool compacted_prefix_copy_v_head_f32(int32_t il, llama_seq_id seq_id, uint32_t head_kv, const std::vector<llama_pos> & positions, std::vector<float> & out) const;

    const llama_compacted_prefix_store * get_compacted_prefix() const;
          llama_compacted_prefix_store * get_compacted_prefix();

    // Compaction capability and state queries (6b-18, 6b-19)
    bool supports_compaction() const;
    std::string compaction_unsupported_reason() const;
    // for a memory that keeps something else per cell of this cache, which a compaction would leave behind
    void compacted_prefix_refuse(const char * reason) { compacted_prefix_refused = reason; }
    bool has_compacted_prefix() const;
    const std::string & compacted_prefix_method() const;
    bool compacted_prefix_forces_non_flash() const;

    // Per-layer zero-beta query for flash attention eligibility (Phase 7).
    // Returns true if the specified layer has all-zero betas (flash-eligible).
    bool compacted_prefix_layer_zero_beta(llama_seq_id seq_id, int32_t il) const;
#endif // LLAMA_KV_COMPACTION

    ggml_type type_k() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
            slot_info_vec_t * sinfos_out,
      const slot_info_vec_t * sinfos_in);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id, llama_state_seq_flags flags = 0);

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // attention over the cells of each sequence of the ubatch instead of the whole cache (see ggml_flash_attn_ext_rows)
    // the ubatch splits into n_slices groups of tokens with one sequence each
    // if it cannot (f.ex. interleaved or coupled sequences), it is a single slice over the cells of all its sequences
    // TODO: allow slices with coupled sequences
    static uint32_t get_n_kv_slices(const llama_ubatch & ubatch);

    // padded length of the longest cell list of the slices; 0 if kv_rows are not used (multiple streams)
    uint32_t get_n_kv_rows(const llama_ubatch & ubatch) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    // fork (modelai): the cells outside of a slot that apply_ubatch() takes from their sequences
    std::vector<uint32_t> get_purged_cells(uint32_t strm, const std::vector<uint32_t> & idxs) const;

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

#ifdef LLAMA_KV_COMPACTION
    bool resolve_compacted_prefix_exec(
            const llama_ubatch & ubatch,
            llama_compacted_prefix_exec_candidate & out) const;

    void set_input_compacted_prefix_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn, llama_seq_id seq_id) const;
    void set_input_compacted_prefix_k   (ggml_tensor * dst, int32_t il, llama_seq_id seq_id) const;
    void set_input_compacted_prefix_v   (ggml_tensor * dst, int32_t il, llama_seq_id seq_id) const;
    void set_input_compacted_prefix_kq_b(ggml_tensor * dst, int32_t il, llama_seq_id seq_id) const;

    uint64_t compacted_prefix_state_version() const { return compacted_prefix_version_counter; }

    // Phase 8: Invalidate tensor cache after single-layer refit modifies layer
    // data in place.  Forces re-materialization of cached K/V/beta tensors on
    // the next decode.
    void compacted_prefix_bump_version() { ++compacted_prefix_version_counter; cp_cache.invalidate(); }
#endif // LLAMA_KV_COMPACTION

    // pools of kpool consecutive tokens of a sequence, in the order of their positions, for a pooled indexer (hy_v4_flash)
    // the pools are rebuilt from the cells for every ubatch, so no sequence edit can leave them stale
    //   pool_idxs [kpool, n_pool]          I32: member cells of each complete pool, cell 0 for an unused one
    //   pool_pos  [n_pool*n_pos_per_embd]  I32: position of the first member, where the pooled key is rotated
    //   pool_mask [n_pool, n_tokens]       F16: 0 for a pool of the token's sequence that ends before the token's own pool, else -inf
    //   tail_idxs [kpool, n_tokens]        I32: cells of the token's own pool, the token's cell for the members it does not have yet
    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

    // collect cell indices in [0, n_kv) for seq_id with position in [p0, p1)
    void get_cells_in_pos_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const;

private:
#ifdef LLAMA_KV_COMPACTION
    std::string compacted_prefix_last_method = "none";
    const char * compacted_prefix_refused = nullptr; // the reason, see compacted_prefix_refuse()

    // Version counter for tensor caching — bumped when the K, V or beta of a compacted prefix change: configure, clear,
    // state_read, seq_cp, seq_rm that removes compacted tokens, K-shift.
    uint64_t compacted_prefix_version_counter = 0;

    // Tensor cache: stores materialized K/V/beta bytes per layer to avoid
    // repeated strided copies during decode. Mask is NOT cached (depends on
    // ubatch.pos which changes every decode). Invalidated by version bump.
    //
    // Zero-copy optimization: cache buffers are 64-byte aligned so that
    // dst->data can point directly at the cached memory, eliminating the
    // per-decode memcpy for K/V/beta tensors.
    struct aligned_byte_buffer {
        void * ptr = nullptr;
        size_t len = 0;

        aligned_byte_buffer() = default;
        ~aligned_byte_buffer() { clear(); }

        // Non-copyable, movable.
        aligned_byte_buffer(const aligned_byte_buffer &) = delete;
        aligned_byte_buffer & operator=(const aligned_byte_buffer &) = delete;
        aligned_byte_buffer(aligned_byte_buffer && o) noexcept : ptr(o.ptr), len(o.len) {
            o.ptr = nullptr;
            o.len = 0;
        }
        aligned_byte_buffer & operator=(aligned_byte_buffer && o) noexcept {
            if (this != &o) {
                clear();
                ptr = o.ptr;
                len = o.len;
                o.ptr = nullptr;
                o.len = 0;
            }
            return *this;
        }

        void resize(size_t n) {
            if (n == len && ptr) {
                return;
            }
            clear();
            if (n > 0) {
#ifdef _WIN32
                ptr = _aligned_malloc(n, 64);
                GGML_ASSERT(ptr && "aligned_byte_buffer: allocation failed");
#else
                int ret = posix_memalign(&ptr, 64, n);
                GGML_ASSERT(ret == 0 && ptr && "aligned_byte_buffer: allocation failed");
#endif
                len = n;
            }
        }
        void clear() {
            if (ptr) {
#ifdef _WIN32
                _aligned_free(ptr);
#else
                free(ptr);
#endif
                ptr = nullptr;
            }
            len = 0;
        }
        uint8_t *       data()       { return (uint8_t *)ptr; }
        const uint8_t * data() const { return (const uint8_t *)ptr; }
        size_t          size() const { return len; }
        bool           empty() const { return len == 0; }
    };

    struct cp_tensor_cache_t {
        uint64_t    version = 0;
        llama_seq_id seq_id = -1;

        // Per-layer cached bytes (indexed by KV layer id, not model layer id).
        // Aligned to 64 bytes for zero-copy pointer swap into ggml tensors.
        std::vector<aligned_byte_buffer> k_bytes;
        std::vector<aligned_byte_buffer> v_bytes;
        std::vector<aligned_byte_buffer> beta_bytes;
        std::vector<uint32_t> beta_n_tps; // per layer: the tokens of the ubatch that beta_bytes is for

        bool valid(llama_seq_id sid, uint64_t ver) const {
            return seq_id == sid && version == ver && version > 0;
        }
        void invalidate() { version = 0; }
    };
    mutable cp_tensor_cache_t cp_cache;

    bool compacted_prefix_runtime_supported() const;
    // true if any layer stores K or V in a scaled type (FP8); K-only (MLA) layers have no V tensor
    bool compacted_prefix_has_scaled_kv() const;
    // true if any layer has no V tensor (MLA): the K-only attention path has no compacted-prefix input
    bool compacted_prefix_has_k_only_layers() const;
    // true if the heads of K and V are spread over several devices (split mode tensor): the compacted tokens are
    // graph inputs, which every device gets as a whole
    bool compacted_prefix_has_split_kv() const;
    void compacted_prefix_pack_stream_tensors(uint32_t strm, const std::vector<uint32_t> & live_cell_idxs);
    // the part of a K-shift for the compacted tokens: rotates their K for the positions that they moved to
    bool compacted_prefix_apply_k_shift(llama_context * lctx);
    // takes a sequence out of the cells that its compacted tokens replace. A cell of other sequences stays for them
    void compacted_prefix_free_hidden_cells(llama_seq_id seq_id);
    // the same for every sequence of a stream whose compacted tokens are in use
    void compacted_prefix_free_hidden_cells_in_stream(uint32_t strm);
    // after seq_add() and seq_div(): the cells that have moved to a replaced position take it out of the replaced ones
    void compacted_prefix_cells_moved(uint32_t strm);
    // the parts of seq_rm() and seq_cp() (in one stream, before the cells are copied) for the compacted tokens
    void compacted_prefix_seq_rm(llama_seq_id seq_id, const llama_pos_set & positions);
    void compacted_prefix_seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1);
    // false if a token of the ubatch attends to compacted tokens that the ubatch cannot run
    bool compacted_prefix_can_run(const llama_ubatch & ubatch) const;
#endif // LLAMA_KV_COMPACTION

    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        ggml_tensor * k_scale;
        ggml_tensor * v_scale;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;
    };

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // SWA
    const uint32_t n_swa = 0;

    const bool is_indexer = false;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    void init_rotation(const char * name_tag);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // K/V of the sparse attention layers in a file mapped to host memory (--kv-offload-dir)
    struct kv_file_map {
        void * addr = nullptr;
        size_t size = 0;
        int    fd   = -1;
        ~kv_file_map();
    };
    std::unique_ptr<kv_file_map> kv_file;
    std::set<int32_t>            kv_file_layers;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

#ifdef LLAMA_KV_COMPACTION
    llama_compacted_prefix_store compacted_prefix;
#endif

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * k,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;
    uint32_t get_n_kv_rows() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    ggml_tensor * get_k_scale(int32_t il) const;
    ggml_tensor * get_v_scale(int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_attn_mask (const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

#ifdef LLAMA_KV_COMPACTION
    bool compacted_prefix_active() const;
    llama_seq_id compacted_prefix_seq_id() const;
    uint32_t compacted_prefix_n_tokens() const;
    bool compacted_prefix_zero_beta() const;
    bool compacted_prefix_layer_zero_beta(int32_t il) const;

    void set_input_compacted_prefix_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_compacted_prefix_k   (ggml_tensor * dst, int32_t il) const;
    void set_input_compacted_prefix_v   (ggml_tensor * dst, int32_t il) const;
    void set_input_compacted_prefix_kq_b(ggml_tensor * dst, int32_t il) const;
#endif // LLAMA_KV_COMPACTION

    void set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            const llama_ubatch * ubatch, uint32_t kpool) const;
    void set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv;
    llama_context * lctx;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;

#ifdef LLAMA_KV_COMPACTION
    llama_compacted_prefix_exec_candidate compacted_exec;
#endif
    // see llama_kv_cache::get_n_kv_rows
    uint32_t n_kv_rows = 0;
};
