#pragma once

#include "server-common.h"
#include "server-task.h"

#include <filesystem>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

// fork (modelai): names a conversation, to know whether a request goes on with it: what was sent to the model with one request
struct server_prompt_chat {
    // the messages, 0 if the request had none (a plain prompt)
    uint32_t                   n_messages = 0;
    server_tokens::prompt_hash messages   = {}; // see hash_chat_messages()

    // the whole text, 0 if nothing is known. Its last tokens can be other ones when the text goes on ("in the tre" and "in the
    // trees"), so they are compared by their characters
    static constexpr size_t N_TAIL = 8;

    uint32_t                        n_tokens = 0;
    server_tokens::prompt_hash      head     = {}; // of the tokens before the tail
    std::array<llama_token, N_TAIL> tail     = {}; // the last min(n_tokens, N_TAIL) tokens, then zeros

    // that of the model, without it the last tokens have to be the same ones. Not saved
    const llama_vocab * vocab = nullptr;

    server_prompt_chat() = default;
    server_prompt_chat(const llama_vocab * vocab, const server_tokens & tokens, const server_message_hashes & message_hashes = {});

    bool empty() const { return n_tokens == 0; }

    // the request has all of the messages, or all of the text, and goes on from there: with a next turn, with another answer to the
    // last message, or not at all
    bool is_continued_by(const server_tokens & tokens, const server_message_hashes & message_hashes) const;
};

// fork (modelai): the compacted tokens of a saved or live state. They are a lossy copy of the tokens at [p0, p1), so only the
// conversation that was compacted reads them. Any other prompt with the same start would lose text that nobody asked to drop
struct server_prompt_compaction {
    // names the compacted tokens as long as the server runs, 0 if the state comes from a file
    uint64_t id = 0;

    llama_pos p0 = -1;
    llama_pos p1 = -1;

    // as it was when it was compacted, what comes later can change
    server_prompt_chat chat;

    bool active() const { return p1 > p0; }

    // the same compacted tokens, or none in both
    bool is_same(const server_prompt_compaction & other) const {
        return active() == other.active() && (!active() || (id != 0 && id == other.id && p0 == other.p0 && p1 == other.p1));
    }

    // the form in files: always N_BYTES. Without the id, which means nothing to another server
    static constexpr size_t N_BYTES = 2*sizeof(llama_pos) + 2*sizeof(uint32_t) + 2*sizeof(server_tokens::prompt_hash) + server_prompt_chat::N_TAIL*sizeof(llama_token);

    std::vector<char> serialize() const;
    static server_prompt_compaction deserialize(const std::vector<char> & data, const llama_vocab * vocab); // throws if the data is not valid
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back, and to files
    std::vector<common_adapter_lora_info> lora;

    // fork (modelai): the first token that was processed with the aLoRA of lora, -1 if there is none. The tokens before it were processed
    // without an adapter, every request with an aLoRA can use them if its own one does not start earlier
    int32_t alora_start = -1;

    // tokens before the first user message (the system prompt), -1 if not known
    // the disk cache keeps a checkpoint there, other prompts with the same system prompt can use it
    int32_t n_system = -1;
    int32_t last_user_pos = -1;
    int32_t last_user_end = -1;

    // fork (modelai): of the last request that was processed
    server_prompt_chat chat;

    // fork (modelai): the live state has the last word, see server_slot::update_compaction()
    server_prompt_compaction compaction;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        alora_start = -1;
        n_system = -1;
        last_user_pos = -1;
        last_user_end = -1;
        chat = {};
        compaction = {};
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            alora_start,
            n_system,
            last_user_pos,
            last_user_end,
            chat,
            compaction,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;

    int32_t get_shareable_prefix(const server_tokens & input, bool exact) const;

    // fork (modelai): the tokens before the compacted ones, every prompt can go on from them
    int32_t get_n_complete() const;

    // fork (modelai): the request may read the whole state: it is not compacted, or the request goes on with its conversation
    bool is_continued_by(const server_tokens & input, const server_message_hashes & message_hashes) const;

    // fork (modelai): the common prefix, without the tokens that were processed with an aLoRA. No request continues from them: an aLoRA
    // starts at its last invocation, which is a later one in the next turn
    int32_t get_common_prefix(const server_tokens & input) const;

    // fork (modelai): the tokens that the request can take from here: the common prefix, for another conversation at most n_complete
    int32_t get_usable_prefix(const server_tokens & input, const server_message_hashes & message_hashes) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

// prompt cache on disk, one file per prompt in a flat directory: {compat}-{prompt hash}.cache
// file: header | tokens | state | draft state | checkpoints
// the directory can be shared by many servers, every operation holds a lock on it

struct server_prompt_cache_disk_entry {
    std::string name;

    size_t size = 0; // in bytes
    std::filesystem::file_time_type t_used;

    // empty for unreadable files and other compat ids, these still count towards the size limit
    server_tokens tokens;

    // fork (modelai)
    server_prompt_compaction compaction;
    int32_t alora_start = -1;
};

struct server_prompt_cache_disk {
    // compat: 16 hex chars, changes when the saved states can no longer be used (other model, mmproj, etc.)
    // limit_size: in bytes, 0 = no limit
    // vocab: for the conversations of the compacted states, see server_prompt_chat (fork)
    server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd, const llama_vocab * vocab = nullptr);

    // the files as of the last operation, another server can change them at any time
    const std::list<server_prompt_cache_disk_entry> & get_entries() const { return entries; }

    size_t size() const;

    server_prompt_cache_disk_stats get_stats() const;

    // shorter prompts are not saved, and a file is not read to gain fewer tokens than this
    int32_t min_tokens = 0;

    // the lora config at startup, the disk only holds the states made with it
    std::vector<common_adapter_lora_info> lora;

    // removes the saved prompts that are a prefix of this one, then the oldest files if over the limit
    bool save(const server_prompt_cache_state & state);

    // loads the saved prompt that shares the longest prefix with the tokens
    // n_prefix_min: the saved prompt must share over min_tokens more tokens than this
    // n_tokens_max: longer saved prompts are skipped
    // f_keep_min: fraction of the slot or RAM prompt kept by the best match so far
    // message_hashes: the messages of the request, a compacted state is only for its own conversation (fork)
    bool load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min = -1.0f, const server_message_hashes & message_hashes = {});

    // same match as load(), but only among the files that are already known: the directory is not accessed
    bool has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min, const server_message_hashes & message_hashes = {});

private:
    using entry_list = std::list<server_prompt_cache_disk_entry>;

    // reads the directory again, the lock must be held
    void refresh();

    // the prompts are compared by their tokens in RAM, no file is read
    entry_list::iterator find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min, const server_message_hashes & message_hashes);

    bool read(entry_list::iterator it, server_prompt_cache_state & state);

    entry_list::iterator remove(entry_list::iterator it);

    // marks the entry as the most recently used one
    void touch(entry_list::iterator it);

    std::filesystem::path dir;
    std::string compat;
    size_t limit_size;
    bool has_mtmd;
    const llama_vocab * vocab;

    // oldest first
    entry_list entries;

    std::string lock_path;
    std::filesystem::file_time_type dir_mtime = std::filesystem::file_time_type::min();

    server_prompt_cache_disk_stats stats;
};

// id of everything that makes a saved state unusable when it changes
std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft);

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // optional, the states that are dropped from the RAM are saved there
    std::unique_ptr<server_prompt_cache_disk> disk;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    // hashes_new: the messages of the new request, the compacted states of other conversations are skipped (fork)
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best, const server_message_hashes & hashes_new) const;

    // true if load() can find a better starting point than `prompt`, in the RAM or on disk
    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot, const server_message_hashes & hashes_new) const;

    // restore the result of find_better into the slot `id_slot`
    // n_ctx_slot: longer prompts are not loaded from the disk
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot, const server_message_hashes & hashes_new);

    void update();

    // saves all the states to disk, they stay in the RAM
    void flush_to_disk();

private:
    void save_to_disk(const server_prompt_cache_state & state);

    void pop_oldest();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // for logging and the KV preemption policy

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    int32_t n_ctx = 0;

    // the slot runs a task whose prompt a new task can copy, see select_donor()
    bool can_donate = false;

    // tokens of the task that are processed, -1 if the task has not started yet
    int32_t n_task_done = -1;
    // KV preemption
    bool is_running = false; // processes its prompt or generates
    bool is_paused = false; // paused because the KV cache was full, its cells are freed
    bool is_alora = false;
    bool is_text_only = true; // the tokens can be replayed from the history, media chunks cannot
    bool audio_wait = false;
    uint64_t preempt_epoch = 0; // number of released requests when it was paused
    int32_t n_preempt_tokens = 0; // tokens that a paused request has to recompute
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// a busy slot that has, or will have, the start of the prompt of a new task
struct server_slot_donor {
    int id_slot = -1; // -1 if there is none

    // tokens shared with the new task, the task waits until the donor has them
    int32_t n_tokens = 0;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // a donor must give at least this many tokens more than the slot of the task already has
    int32_t n_donor_min = 256;

    // another conversation takes the slot: its state is saved only if at least this many tokens would be lost
    int32_t n_save_min = 256;

    // the memory can only be copied as a whole: the donor must end a batch exactly at the end of the shared tokens
    bool donor_exact = false;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    // no slot while a request is paused
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;

    // id_slot: the slot of the task
    // n_have: tokens of the task that its slot already has
    server_slot_donor select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const;
    // the KV cache is full: the request to pause so that the token of the slot `id_failed` can get a cell, -1 if none can be paused
    // n_undecoded: for each slot, the tokens in the batch that are not decoded yet, so they have no cells
    int select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const;

    // a paused request resumes after another request is released and its tokens fit next to the running ones, or when no other request can release cells
    // n_release: number of released requests so far, n_ctx: size of the KV cache in tokens
    bool can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const;
};
