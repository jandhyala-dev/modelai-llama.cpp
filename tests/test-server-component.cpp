#include "testing.h"

#include "../tools/server/server-chat.h"
#include "../tools/server/server-common.h"
#include "../tools/server/server-decision.h"
#include "../tools/server/server-queue.h"
#include "../tools/server/server-realtime.h"
#include "../tools/server/server-schema.h"
#include "../tools/server/server-slot-sched.h"
#include "../tools/server/server-task.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// unit tests for server internal components, no model required
// NOTE: end-to-end tests live in tools/server/tests
// see skills/code-review/SKILL.md for more

//
// server_tokens (text only, has_mtmd = false)
//

static void test_server_tokens_basic(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    t.assert_equal("size", (size_t) 3, st.size());
    t.assert_true("not empty", !st.empty());
    t.assert_equal("operator[]", 2, st[1]);

    st.push_back(4);
    t.assert_equal("push_back", (size_t) 4, st.size());
    t.assert_true("get_tokens", st.get_tokens() == llama_tokens({1, 2, 3, 4}));

    st.insert({5, 6});
    t.assert_true("insert appends", st.get_tokens() == llama_tokens({1, 2, 3, 4, 5, 6}));

    st.set_token(0, 9);
    t.assert_equal("set_token", 9, st[0]);

    bool thrown = false;
    try {
        st.push_back(LLAMA_TOKEN_NULL);
    } catch (const std::exception &) {
        thrown = true;
    }
    t.assert_true("push_back(LLAMA_TOKEN_NULL) throws", thrown);
    t.assert_equal("size unchanged after throw", (size_t) 6, st.size());

    st.clear();
    t.assert_true("clear", st.empty());
}

static void test_server_tokens_pos(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    t.assert_equal("pos_next()", (llama_pos) 5, st.pos_next());
    t.assert_equal("pos_next(0)", (llama_pos) 0, st.pos_next(0));
    t.assert_equal("pos_next(3)", (llama_pos) 3, st.pos_next(3));

    t.assert_equal("size_up_to_pos(0)", (size_t) 0, st.size_up_to_pos(0));
    t.assert_equal("size_up_to_pos(3)", (size_t) 3, st.size_up_to_pos(3));
    t.assert_equal("size_up_to_pos clamps", (size_t) 5, st.size_up_to_pos(100));
}

static void test_server_tokens_keep_first(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    st.keep_first(5);
    t.assert_equal("keep all", (size_t) 5, st.size());
    st.keep_first(2);
    t.assert_true("keep 2", st.get_tokens() == llama_tokens({1, 2}));
    st.keep_first(0);
    t.assert_true("keep 0", st.empty());
}

static void test_server_tokens_common_prefix(testing & t) {
    server_tokens a(llama_tokens{1, 2, 3, 4}, false);
    server_tokens empty(llama_tokens{}, false);

    t.assert_equal("both empty",  (size_t) 0, empty.get_common_prefix(empty));
    t.assert_equal("one empty",   (size_t) 0, a.get_common_prefix(empty));
    t.assert_equal("identical",   (size_t) 4, a.get_common_prefix(a));
    t.assert_equal("diverge at 2", (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 9, 4}, false)));
    t.assert_equal("diverge at 0", (size_t) 0, a.get_common_prefix(server_tokens(llama_tokens{9, 2, 3, 4}, false)));
    t.assert_equal("b is prefix",  (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2}, false)));
    t.assert_equal("a is prefix",  (size_t) 4, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 3, 4, 5, 6}, false)));
}

static void test_server_tokens_serialize(testing & t) {
    // same packing as slot save/restore in server-context.cpp
    auto pack = [](const std::vector<char> & data) {
        llama_tokens packed(data.size() / sizeof(llama_token));
        memcpy(packed.data(), data.data(), data.size());
        return packed;
    };

    t.test("roundtrip", [&](testing & t) {
        server_tokens st(llama_tokens{10, 20, 30}, false);
        std::vector<char> data = st.serialize();
        t.assert_equal("aligned to llama_token", (size_t) 0, data.size() % sizeof(llama_token));

        server_tokens restored = server_tokens::deserialize(pack(data), false);
        t.assert_true("tokens", restored.get_tokens() == st.get_tokens());
    });

    t.test("roundtrip empty", [&](testing & t) {
        server_tokens st(llama_tokens{}, false);
        server_tokens restored = server_tokens::deserialize(pack(st.serialize()), false);
        t.assert_true("empty", restored.empty());
    });

    t.test("legacy plain token list", [&](testing & t) {
        server_tokens restored = server_tokens::deserialize(llama_tokens{7, 8, 9}, false);
        t.assert_true("tokens", restored.get_tokens() == llama_tokens({7, 8, 9}));
    });

    auto expect_throw = [](testing & t, const std::string & msg, const llama_tokens & packed) {
        bool thrown = false;
        try {
            server_tokens::deserialize(packed, false);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true(msg, thrown);
    };

    t.test("corrupted", [&](testing & t) {
        llama_tokens good = pack(server_tokens(llama_tokens{10, 20, 30}, false).serialize());

        llama_tokens bad_version = good;
        bad_version[1] = 999;
        expect_throw(t, "bad version", bad_version);

        llama_tokens truncated = good;
        truncated.pop_back();
        expect_throw(t, "truncated", truncated);

        llama_tokens trailing = good;
        trailing.push_back(42);
        expect_throw(t, "trailing data", trailing);

        llama_tokens huge_count = good;
        huge_count[2] = 0x7fffffff;
        expect_throw(t, "huge token count", huge_count);

        expect_throw(t, "marker only", llama_tokens{LLAMA_TOKEN_NULL});
    });
}

static void test_server_tokens_clone(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    server_tokens cl = st.clone();
    cl.push_back(4);
    t.assert_equal("original untouched", (size_t) 3, st.size());
    t.assert_equal("clone grew", (size_t) 4, cl.size());
    t.assert_true("get_text_tokens", cl.get_text_tokens() == llama_tokens({1, 2, 3, 4}));
}

static void test_server_tokens_get_hash(testing & t) {
    auto make_tokens = [](size_t n) {
        llama_tokens res(n);
        for (size_t i = 0; i < n; i++) {
            res[i] = 100 + (llama_token) i;
        }
        return res;
    };

    {
        server_tokens a(make_tokens(200), false);
        t.assert_true("same tokens", a.get_hash() == a.clone().get_hash());

        llama_tokens toks = make_tokens(200);
        toks.back() = 7;
        t.assert_true("other last token", a.get_hash() != server_tokens(toks, false).get_hash());
        t.assert_true("prefix", a.get_hash() != server_tokens(make_tokens(199), false).get_hash());
        t.assert_equal("common prefix, other last token", (size_t) 199, a.get_common_prefix(server_tokens(toks, false)));

        // fork (modelai): the first tokens have the hash of a prompt that ends there
        t.assert_true("start", a.get_hash(199) == server_tokens(make_tokens(199), false).get_hash());
        t.assert_true("start, all tokens", a.get_hash(200) == a.get_hash() && a.get_hash(1000) == a.get_hash());
        t.assert_true("start, no tokens", a.get_hash(0) == server_tokens(llama_tokens{}, false).get_hash());
    }

    {
        mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
        const mtmd_input_chunk * image = chunks[1];
        const size_t n_image = mtmd_input_chunk_get_n_tokens(image);
        const size_t i_image = 10;

        auto make_mtmd = [&](bool with_image, llama_token last) {
            server_tokens res(make_tokens(i_image), true);
            if (with_image) {
                res.push_back(image);
            }
            while (res.size() < i_image + n_image) {
                res.push_back(5);
            }
            res.push_back(last);
            return res;
        };

        server_tokens a = make_mtmd(true, 1);
        t.assert_true("image, same tokens", a.get_hash() == make_mtmd(true, 1).get_hash());
        t.assert_true("text in place of the image", a.get_hash() != make_mtmd(false, 1).get_hash());
        t.assert_equal("common prefix, image", i_image + n_image, a.get_common_prefix(make_mtmd(true, 2)));
        t.assert_equal("common prefix, text in place of the image", i_image, a.get_common_prefix(make_mtmd(false, 1)));

        // fork (modelai): only the images in the first tokens count
        t.assert_true("start before the image", a.get_hash(i_image) == make_mtmd(false, 1).get_hash(i_image));
        t.assert_true("start with the image", a.get_hash(i_image + n_image) == make_mtmd(true, 2).get_hash(i_image + n_image));
        t.assert_true("start with text in place of the image", a.get_hash(i_image + n_image) != make_mtmd(false, 1).get_hash(i_image + n_image));
    }
}

//
// hash_chat_messages, server_prompt_chat, server_prompt_compaction (fork)
//

static common_chat_msg make_msg(const std::string & role, const std::string & content) {
    common_chat_msg res;
    res.role    = role;
    res.content = content;
    return res;
}

static server_message_hashes make_hashes(const std::vector<common_chat_msg> & messages, const std::vector<common_chat_tool> & tools = {}, const std::map<std::string, std::string> & kwargs = {}) {
    common_chat_templates_inputs inputs;
    inputs.messages             = messages;
    inputs.tools                = tools;
    inputs.chat_template_kwargs = kwargs;
    return hash_chat_messages(inputs);
}

static void test_hash_chat_messages(testing & t) {
    const std::vector<common_chat_msg>  chat  = { make_msg("system", "Be brief."), make_msg("user", "Hello"), make_msg("assistant", "Hi"), make_msg("user", "Bye") };
    const std::vector<common_chat_tool> tools = { { "add", "adds", "{}", false }, { "sub", "subtracts", "{}", false } };

    t.test("one hash for each message", [&](testing & t) {
        const auto hashes = make_hashes(chat);
        t.assert_equal("size", chat.size(), hashes.size());
        for (size_t n = 0; n <= chat.size(); n++) {
            const auto part = make_hashes({ chat.begin(), chat.begin() + n });
            t.assert_equal("the first messages, size", n == 3 ? 2 : n, part.size()); // the third one is an answer
            t.assert_true("the first messages", std::equal(part.begin(), part.end(), hashes.begin()));
        }

        auto longer = chat;
        longer.push_back(make_msg("assistant", "See you"));
        longer.push_back(make_msg("assistant", "soon"));
        t.assert_true("the answers at the end do not count", make_hashes(longer) == hashes);
        longer.push_back(make_msg("user", "When?"));
        t.assert_equal("they count when the chat goes on, size", (size_t) 7, make_hashes(longer).size());
        t.assert_true("only an answer", make_hashes({ make_msg("assistant", "Hi") }).empty());
    });

    t.test("what counts", [&](testing & t) {
        const auto is_same = [&](const std::vector<common_chat_msg> & a, const std::vector<common_chat_msg> & b) {
            return make_hashes(a) == make_hashes(b);
        };
        const auto changed = [&](size_t i, const std::function<void(common_chat_msg &)> & change) {
            auto res = chat;
            change(res[i]);
            return res;
        };

        t.assert_true("role",              !is_same(chat, changed(0, [](auto & msg) { msg.role = "user"; })));
        t.assert_true("content",           !is_same(chat, changed(1, [](auto & msg) { msg.content = "hello"; })));
        t.assert_true("an older answer",   !is_same(chat, changed(2, [](auto & msg) { msg.content = "Ho"; })));
        t.assert_true("tool name",         !is_same(chat, changed(1, [](auto & msg) { msg.tool_name = "add"; })));
        t.assert_true("tool call",         !is_same(chat, changed(2, [](auto & msg) { msg.tool_calls = { { "add", "{}", "1" } }; })));
        t.assert_true("without a message", !is_same(chat, { chat[0], chat[1], chat[3] }));
        t.assert_true("other order",       !is_same({ chat[1], chat[3] }, { chat[3], chat[1] }));
        t.assert_true("one message, two",  !is_same({ make_msg("user", "ab") }, { make_msg("user", "a"), make_msg("user", "b") }));

        t.assert_true("reasoning",         is_same(chat, changed(2, [](auto & msg) { msg.reasoning_content = "A greeting."; })));
        t.assert_true("tool call id",      is_same(chat, changed(1, [](auto & msg) { msg.tool_call_id = "1"; })));
        t.assert_true("other fields",      is_same(chat, changed(1, [](auto & msg) { msg.extra_json = "{\"a\":1}"; })));

        const auto with_call = [&](const std::string & name, const std::string & args, const std::string & id) {
            return changed(2, [&](auto & msg) { msg.tool_calls = { { "add", "{}", "1" }, { name, args, id } }; });
        };
        t.assert_true("tool call, name",      !is_same(with_call("sub", "{}", "2"), with_call("add", "{}", "2")));
        t.assert_true("tool call, arguments", !is_same(with_call("sub", "{}", "2"), with_call("sub", "[]", "2")));
        t.assert_true("tool call, its id",    is_same(with_call("sub", "{}", "2"), with_call("sub", "{}", "3")));

        const auto with_parts = [&](const std::vector<common_chat_msg_content_part> & parts) {
            return changed(1, [&](auto & msg) { msg.content.clear(); msg.content_parts = parts; });
        };
        t.assert_true("one text part is the same as its text", is_same(chat, with_parts({ { "text", "Hello", "" } })));
        t.assert_true("two text parts",    !is_same(chat, with_parts({ { "text", "Hel", "" }, { "text", "lo", "" } })));
        t.assert_true("the kind of part",  !is_same(chat, with_parts({ { "media_marker", "Hello", "" } })));
        t.assert_true("the name of a part", !is_same(with_parts({ { "tool_reference", "", "add" } }), with_parts({ { "tool_reference", "", "sub" } })));

        // each part of the data has its size: the same letters in other places are something else
        t.assert_true("letters move between two messages", !is_same({ make_msg("user", "ab"), make_msg("user", "c") }, { make_msg("user", "a"), make_msg("user", "bc") }));
        t.assert_true("letters move between two fields", !is_same(with_call("sub", "2", ""), with_call("sub2", "", "")));
    });

    t.test("tools", [&](testing & t) {
        const auto hashes = make_hashes(chat, tools);
        const auto is_same = [&](const std::vector<common_chat_tool> & other) {
            return make_hashes(chat, other) == hashes;
        };
        t.assert_true("the same tools", is_same(tools));
        t.assert_true("no tools",       !is_same({}));
        t.assert_true("one of them",    !is_same({ tools[0] }));
        t.assert_true("other order",    !is_same({ tools[1], tools[0] }));
        t.assert_true("name",           !is_same({ tools[0], { "div", "subtracts", "{}", false } }));
        t.assert_true("description",    !is_same({ tools[0], { "sub", "takes away", "{}", false } }));
        t.assert_true("parameters",     !is_same({ tools[0], { "sub", "subtracts", "{\"a\":1}", false } }));
        t.assert_true("loaded later",   !is_same({ tools[0], { "sub", "subtracts", "{}", true } }));
        t.assert_true("a tool is no message", make_hashes({}, tools).empty());
    });

    t.test("values for the template", [&](testing & t) {
        const auto is_same = [&](const std::map<std::string, std::string> & a, const std::map<std::string, std::string> & b) {
            return make_hashes(chat, {}, a) == make_hashes(chat, {}, b);
        };
        t.assert_true("switches",          is_same({}, { { "enable_thinking", "false" }, { "reasoning_effort", "\"high\"" }, { "n", "2" }, { "x", "null" } }));
        t.assert_true("the same documents", is_same({ { "documents", "[1]" } }, { { "documents", "[1]" }, { "enable_thinking", "true" } }));
        t.assert_true("documents",         !is_same({}, { { "documents", "[1]" } }));
        t.assert_true("other documents",   !is_same({ { "documents", "[1]" } }, { { "documents", "[2]" } }));
        t.assert_true("other name",        !is_same({ { "documents", "[1]" } }, { { "files", "[1]" } }));
        t.assert_true("an object",         !is_same({ { "user", "{\"a\":1}" } }, { { "user", "{\"a\":2}" } }));
        t.assert_true("one more list",     !is_same({ { "a", "[1]" } }, { { "a", "[1]" }, { "b", "[1]" } }));
        t.assert_true("a list is no message", make_hashes({}, {}, { { "documents", "[1]" } }).empty());
        t.assert_true("a list is no tool",  make_hashes(chat, { { "a", "", "", false } }) != make_hashes(chat, {}, { { "a", "[]" } }));
    });
}

// a chat request as the server gets it: a text with one token for each letter, and the hashes of the messages. As with the templates of
// many models, a prompt ends with the start of the reasoning, and the older answers have none
struct test_chat {
    server_tokens         tokens;
    server_message_hashes hashes;

    test_chat(const std::vector<common_chat_msg> & messages) : tokens(llama_tokens{ 1 }, false), hashes(make_hashes(messages)) {
        for (const auto & msg : messages) {
            add(msg.role[0], msg.content);
            tokens.push_back(2);
        }
        add('a', "<think>");
    }

    void add(llama_token mark, const std::string & text) {
        tokens.push_back(1000 + mark);
        for (const char c : text) {
            tokens.push_back(c);
        }
    }
};

static void test_server_prompt_chat(testing & t) {
    const auto system = [](const std::string & x) { return make_msg("system",    x); };
    const auto user   = [](const std::string & x) { return make_msg("user",      x); };
    const auto answer = [](const std::string & x) { return make_msg("assistant", x); };

    t.test("messages", [&](testing & t) {
        const test_chat cur({ system("S"), user("one"), answer("A"), user("two") });
        const server_prompt_chat chat(nullptr, cur.tokens, cur.hashes);

        const auto is_continued_by = [&](const std::vector<common_chat_msg> & messages) {
            const test_chat next(messages);
            return chat.is_continued_by(next.tokens, next.hashes);
        };

        t.assert_true("the same request",         is_continued_by({ system("S"), user("one"), answer("A"), user("two") }));
        t.assert_true("next turn",                is_continued_by({ system("S"), user("one"), answer("A"), user("two"), answer("B"), user("three") }));
        t.assert_true("the start of an answer",   is_continued_by({ system("S"), user("one"), answer("A"), user("two"), answer("B") }));

        t.assert_true("another last message",     !is_continued_by({ system("S"), user("one"), answer("A"), user("twO") }));
        t.assert_true("a longer last message",    !is_continued_by({ system("S"), user("one"), answer("A"), user("two!") }));
        t.assert_true("a shorter last message",   !is_continued_by({ system("S"), user("one"), answer("A"), user("tw") }));
        t.assert_true("another first message",    !is_continued_by({ system("S"), user("One"), answer("A"), user("two") }));
        t.assert_true("another first answer",     !is_continued_by({ system("S"), user("one"), answer("C"), user("two") }));
        t.assert_true("without the last message", !is_continued_by({ system("S"), user("one") }));
        t.assert_true("one more message before",  !is_continued_by({ system("S"), user("one"), answer("A"), user("x"), answer("B"), user("two") }));
        t.assert_true("without the first one",    !is_continued_by({ system("S"), user("two") }));
        t.assert_true("another system prompt",    !is_continued_by({ system("T"), user("one"), answer("A"), user("two") }));
        t.assert_true("without a system prompt",  !is_continued_by({ user("one"), answer("A"), user("two") }));

        // the text of the next turn does not begin with the whole prompt, so only the messages can tell
        const test_chat next({ system("S"), user("one"), answer("A"), user("two"), answer("B"), user("three") });
        t.assert_true("next turn, only its text", !chat.is_continued_by(next.tokens, {}));
        t.assert_true("the same request, only its text", chat.is_continued_by(cur.tokens, {}));

        // a system prompt alone was compacted for all chats that begin with it
        const test_chat first({ system("S") });
        t.assert_true("only a system prompt", server_prompt_chat(nullptr, first.tokens, first.hashes).is_continued_by(next.tokens, next.hashes));
    });

    t.test("text", [&](testing & t) {
        // shorter and longer than the tail, which is compared by its characters
        for (const size_t n : { 1, 7, 8, 9, 30 }) {
            llama_tokens toks(n);
            for (size_t i = 0; i < n; i++) {
                toks[i] = 100 + (llama_token) i;
            }
            const std::string name = std::to_string(n) + " tokens, ";
            const server_prompt_chat chat(nullptr, server_tokens(toks, false));
            const auto is_continued_by = [&](const llama_tokens & x) {
                return chat.is_continued_by(server_tokens(x, false), {});
            };

            t.assert_true(name + "the same text", is_continued_by(toks));
            t.assert_true(name + "no text", !is_continued_by({}));

            auto longer = toks;
            longer.push_back(50);
            t.assert_true(name + "more text", is_continued_by(longer));
            t.assert_true(name + "less text", !is_continued_by({ toks.begin(), toks.end() - 1 }));

            for (size_t i = 0; i < n; i++) {
                auto other = longer;
                other[i] = 60;
                t.assert_true(name + "another text at " + std::to_string(i), !is_continued_by(other));
            }
        }
    });

    t.test("not known", [&](testing & t) {
        const test_chat cur({ user("one") });
        const server_prompt_chat none;
        t.assert_true("empty", none.empty());
        t.assert_true("nothing goes on with it", !none.is_continued_by(cur.tokens, cur.hashes) && !none.is_continued_by(server_tokens(llama_tokens{}, false), {}));
        t.assert_true("empty prompt", server_prompt_chat(nullptr, server_tokens(llama_tokens{}, false)).empty());
    });
}

static server_prompt_compaction make_compaction(uint64_t id, llama_pos p0, llama_pos p1, const server_tokens & tokens, const server_message_hashes & hashes = {}) {
    server_prompt_compaction res;
    res.id   = id;
    res.p0   = p0;
    res.p1   = p1;
    res.chat = server_prompt_chat(nullptr, tokens, hashes);
    return res;
}

static void test_server_prompt_compaction(testing & t) {
    const test_chat cur ({ make_msg("system", "S"), make_msg("user", "one"), make_msg("assistant", "A"), make_msg("user", "two") });
    const test_chat next({ make_msg("system", "S"), make_msg("user", "one"), make_msg("assistant", "A"), make_msg("user", "two"), make_msg("assistant", "B"), make_msg("user", "x") });

    t.test("serialize", [&](testing & t) {
        const auto deserialize = [](const std::vector<char> & bytes) { return server_prompt_compaction::deserialize(bytes, nullptr); };

        const auto data = make_compaction(7, 4, 12, cur.tokens, cur.hashes).serialize();
        const auto res  = deserialize(data);
        t.assert_true("active", res.active());
        t.assert_equal("id is not valid in another process", (uint64_t) 0, res.id);
        t.assert_equal("p0", 4,  res.p0);
        t.assert_equal("p1", 12, res.p1);
        t.assert_equal("messages", (size_t) 4, (size_t) res.chat.n_messages);
        t.assert_equal("tokens", cur.tokens.size(), (size_t) res.chat.n_tokens);
        t.assert_true("same bytes", res.serialize() == data);
        t.assert_equal("size", (size_t) 112, data.size());
        t.assert_true("goes on with its messages", res.chat.is_continued_by(next.tokens, next.hashes));
        t.assert_true("goes on with its text", res.chat.is_continued_by(cur.tokens, {}) && !res.chat.is_continued_by(next.tokens, {}));

        // a slot that is not compacted names its conversation too
        server_prompt_compaction none;
        none.chat = server_prompt_chat(nullptr, cur.tokens, cur.hashes);
        const auto known = deserialize(none.serialize());
        t.assert_true("not compacted", !known.active() && known.p0 == -1 && known.p1 == -1 && known.chat.is_continued_by(next.tokens, next.hashes));

        const auto throws = [&](const std::vector<char> & bytes) {
            try {
                deserialize(bytes);
            } catch (const std::exception &) {
                return true;
            }
            return false;
        };

        auto longer = data;
        longer.push_back(0);
        t.assert_true("one byte too much", throws(longer));
        t.assert_true("one byte too few", throws({ data.begin(), data.end() - 1 }));
        t.assert_true("no bytes", throws({}));
        t.assert_true("the range ends before its start", throws(make_compaction(0, 5, 4, cur.tokens).serialize()));
        t.assert_true("negative start", throws(make_compaction(0, -2, 4, cur.tokens).serialize()));
        t.assert_true("no conversation", throws(server_prompt_compaction().serialize()));
    });

    t.test("is_same", [&](testing & t) {
        const server_prompt_compaction none;
        const auto a = make_compaction(1, 0, 10, cur.tokens);

        t.assert_true("both complete", none.is_same(none));
        t.assert_true("the same tokens", a.is_same(make_compaction(1, 0, 10, cur.tokens)));
        t.assert_true("compacted and complete", !a.is_same(none) && !none.is_same(a));
        t.assert_true("another compaction", !a.is_same(make_compaction(2, 0, 10, cur.tokens)));
        t.assert_true("another range", !a.is_same(make_compaction(1, 0, 9, cur.tokens)) && !a.is_same(make_compaction(1, 1, 10, cur.tokens)));
        t.assert_true("from two files", !make_compaction(0, 0, 10, cur.tokens).is_same(make_compaction(0, 0, 10, cur.tokens)));
    });

    t.test("what a prompt can use", [&](testing & t) {
        server_prompt prompt;
        prompt.tokens = server_tokens(llama_tokens{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, false);

        const server_tokens next (llama_tokens{ 1, 2, 3, 4, 5, 6, 7, 8, 20, 21 }, false);
        const server_tokens other(llama_tokens{ 1, 2, 3, 4, 5, 20, 21 }, false);
        const server_tokens far  (llama_tokens{ 1, 2, 20 }, false);

        t.assert_equal("complete, n_complete", 9, prompt.get_n_complete());
        t.assert_equal("complete, next turn", 8, prompt.get_usable_prefix(next, {}));
        t.assert_equal("complete, other prompt", 5, prompt.get_usable_prefix(other, {}));
        t.assert_true("complete, for every prompt", prompt.is_continued_by(other, {}));

        // the request had 7 tokens, the other two were generated
        prompt.compaction = make_compaction(1, 3, 8, server_tokens(llama_tokens{ 1, 2, 3, 4, 5, 6, 7 }, false));
        t.assert_equal("compacted, n_complete", 3, prompt.get_n_complete());
        t.assert_equal("compacted, next turn", 8, prompt.get_usable_prefix(next, {}));
        t.assert_equal("compacted, other prompt", 3, prompt.get_usable_prefix(other, {}));
        t.assert_equal("compacted, a prompt that parts before the range", 2, prompt.get_usable_prefix(far, {}));
        t.assert_true("compacted, only for its conversation", prompt.is_continued_by(next, {}) && !prompt.is_continued_by(other, {}));

        prompt.compaction.p0 = 0;
        t.assert_equal("compacted from the start, n_complete", 0, prompt.get_n_complete());
        t.assert_equal("compacted from the start, other prompt", 0, prompt.get_usable_prefix(other, {}));

        prompt.chat = prompt.compaction.chat;
        const auto copy = prompt.clone();
        t.assert_true("clone", copy.compaction.is_same(prompt.compaction) && copy.is_continued_by(next, {}) && !copy.chat.empty());
        prompt.clear();
        t.assert_true("clear", !prompt.compaction.active() && prompt.compaction.chat.empty() && prompt.chat.empty());
    });
}

//
// server_prompt_cache (fork)
//

// a prompt of n_same tokens that all prompts have, and own ones
static server_tokens make_cache_tokens(size_t n_same, size_t n, llama_token seed) {
    llama_tokens res(n);
    for (size_t i = 0; i < n; i++) {
        res[i] = i < n_same ? (llama_token) (10 + i) : (llama_token) (seed + i);
    }
    return server_tokens(res, false);
}

static void test_server_prompt_cache_compacted(testing & t) {
    const int n_ctx = 4096;

    server_prompt chat;
    chat.tokens = make_cache_tokens(300, 400, 1000);
    server_prompt compacted = chat.clone();
    compacted.compaction = make_compaction(1, 0, 350, chat.tokens);

    server_prompt empty;
    server_tokens next = make_cache_tokens(300, 400, 1000);
    for (int i = 0; i < 20; i++) {
        next.push_back(5000 + i);
    }
    const auto other = make_cache_tokens(300, 400, 2000);

    t.test("only for its conversation", [&](testing & t) {
        server_prompt_cache cache(0, 0);
        t.assert_true("save", cache.alloc(compacted, 100, 0) != nullptr);
        t.assert_true("next turn", cache.has_better(empty, next, {}, n_ctx, {}));
        t.assert_true("another conversation", !cache.has_better(empty, other, {}, n_ctx, {}));

        server_prompt_cache cache_complete(0, 0);
        t.assert_true("complete, save", cache_complete.alloc(chat, 100, 0) != nullptr);
        t.assert_true("complete, another conversation", cache_complete.has_better(empty, other, {}, n_ctx, {}));
        // the slot has the start of the prompt, but its compacted tokens are not for this conversation
        t.assert_true("complete, better than a compacted slot", cache_complete.has_better(compacted, other, {}, n_ctx, {}));
        t.assert_true("complete, not better than the same complete slot", !cache_complete.has_better(chat, other, {}, n_ctx, {}));
    });

    t.test("the messages decide", [&](testing & t) {
        const auto first = make_msg("user", std::string(200, 'x'));
        const test_chat cur ({ first, make_msg("assistant", "A"), make_msg("user", "two") });
        const test_chat turn({ first, make_msg("assistant", "A"), make_msg("user", "two"), make_msg("assistant", "B"), make_msg("user", "three") });
        const test_chat fork({ first, make_msg("assistant", "A"), make_msg("user", "2") });

        server_prompt prompt;
        prompt.tokens     = cur.tokens.clone();
        prompt.compaction = make_compaction(1, 0, 200, cur.tokens, cur.hashes);

        server_prompt_cache cache(0, 0);
        t.assert_true("save", cache.alloc(prompt, 100, 0) != nullptr);
        t.assert_true("next turn", cache.has_better(empty, turn.tokens, {}, n_ctx, turn.hashes));
        t.assert_true("next turn, messages not known", !cache.has_better(empty, turn.tokens, {}, n_ctx, {}));
        t.assert_true("another second message", !cache.has_better(empty, fork.tokens, {}, n_ctx, fork.hashes));
        // the slot has the same tokens for the next turn as the cache
        t.assert_true("next turn, already in the slot", !cache.has_better(prompt, turn.tokens, {}, n_ctx, turn.hashes));
    });

    t.test("compacted and complete states of the same text", [&](testing & t) {
        server_prompt_cache cache(0, 0);
        t.assert_true("save complete", cache.alloc(chat, 100, 0) != nullptr);
        t.assert_true("save complete again", cache.alloc(chat, 100, 0) == nullptr);
        t.assert_true("save compacted", cache.alloc(compacted, 100, 0) != nullptr);
        t.assert_true("the newest state stays", cache.states.size() == 1 && cache.states.front().prompt.compaction.active());
        t.assert_true("save compacted again", cache.alloc(compacted, 100, 0) == nullptr);

        server_prompt second = chat.clone();
        second.compaction = make_compaction(2, 0, 380, chat.tokens);
        t.assert_true("save after another compaction", cache.alloc(second, 100, 0) != nullptr);
        t.assert_true("the newest compaction stays", cache.states.size() == 1 && cache.states.front().prompt.compaction.id == 2);

        t.assert_true("save complete after compacted", cache.alloc(chat, 100, 0) != nullptr);
        t.assert_true("the complete state stays", cache.states.size() == 1 && !cache.states.front().prompt.compaction.active());
    });
}

// fork (modelai): a text whose end was processed with an aLoRA
static void test_server_prompt_cache_alora(testing & t) {
    const int n_ctx = 4096;

    server_prompt chat;
    chat.tokens = make_cache_tokens(400, 400, 0);
    server_prompt with_alora = chat.clone();
    with_alora.alora_start = 350;

    auto next = chat.tokens.clone();
    for (int i = 0; i < 20; i++) {
        next.push_back(5000 + i);
    }
    const auto other = make_cache_tokens(300, 400, 2000);

    t.test("what a prompt can use", [&](testing & t) {
        t.assert_equal("without", 400, chat.get_usable_prefix(next, {}));
        t.assert_equal("next turn", 350, with_alora.get_usable_prefix(next, {}));
        t.assert_equal("a prompt that parts before the start", 300, with_alora.get_usable_prefix(other, {}));
        t.assert_equal("clone", 350, with_alora.clone().alora_start);

        server_prompt prompt = with_alora.clone();
        prompt.alora_start = 0;
        t.assert_equal("from the first token on", 0, prompt.get_usable_prefix(next, {}));
        prompt.clear();
        t.assert_equal("clear", -1, prompt.alora_start);
    });

    t.test("cache", [&](testing & t) {
        server_prompt_cache cache(0, 0);
        t.assert_true("save", cache.alloc(with_alora, 100, 0) != nullptr);
        t.assert_true("better than nothing", cache.has_better({}, next, {}, n_ctx, {}));
        t.assert_true("not better than the same text", !cache.has_better(with_alora, next, {}, n_ctx, {}));

        server_prompt slot;
        slot.tokens = make_cache_tokens(360, 360, 0);
        t.assert_true("not better than a longer text without the aLoRA", !cache.has_better(slot, next, {}, n_ctx, {}));
        slot.tokens = make_cache_tokens(340, 400, 3000);
        t.assert_true("better than a shorter one", cache.has_better(slot, next, {}, n_ctx, {}));
    });
}

//
// server_prompt_cache_disk
//

// the prompts share the first n_tokens - 1 tokens when only "last" differs
static server_prompt_cache_state make_cache_state(size_t n_tokens, llama_token last, size_t size_main) {
    llama_tokens toks(n_tokens);
    for (size_t i = 0; i < n_tokens; i++) {
        toks[i] = 100 + (llama_token) i;
    }
    toks.back() = last;

    server_prompt_cache_state res;
    res.prompt.tokens = server_tokens(toks, false);
    res.data.main.assign(size_main, (uint8_t) last);
    res.data.drft.assign(3, 7);

    auto ckpt = std::make_shared<common_prompt_checkpoint>();
    ckpt->n_tokens  = n_tokens / 2;
    ckpt->pos_min   = 1;
    ckpt->pos_max   = (llama_pos) n_tokens / 2;
    ckpt->data_tgt  = { 1, 2, 3, 4 };
    ckpt->data_spec = { 5 };
    res.prompt.checkpoints.push_back(std::move(ckpt));

    return res;
}

static void test_server_prompt_cache_disk(testing & t) {
    namespace fs = std::filesystem;

    const size_t n_tok = 138;

    const fs::path dir = fs::temp_directory_path() / ("test-server-cache-disk-" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);

    const std::string compat   = "0123456789abcdef";
    const auto        state    = make_cache_state(n_tok, 1, 1000);
    const auto &      tokens   = state.prompt.tokens;

    {
        common_params params;
        const auto plain = server_prompt_cache_disk_compat(params, 1, std::nullopt);
        t.assert_true("different target layout", server_prompt_cache_disk_compat(params, 2, std::nullopt) != plain);
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        const auto mtp = server_prompt_cache_disk_compat(params, 1, 2);
        t.assert_true("MTP without a separate draft model", mtp != plain);
        t.assert_true("MTP disabled at runtime", server_prompt_cache_disk_compat(params, 1, std::nullopt) != mtp);
        t.assert_true("different draft layout", server_prompt_cache_disk_compat(params, 1, 3) != mtp);

        // fork (modelai): the ids of a server from before 2027. It computed some texts with the wrong adapters, so a server with adapters
        // must not read its files. If upstream changes what is in an id, no older file is read any more, and this check can go
        params.speculative.types = common_params().speculative.types;
        t.assert_equal("files of an older server", std::string("d3465dade70d6cc5"), server_prompt_cache_disk_compat(params, 1, std::nullopt));
        params.lora_adapters = { { /*.path =*/ "", /*.scale =*/ 1.0f, "", "", nullptr } };
        t.assert_true("files of an older server with adapters", server_prompt_cache_disk_compat(params, 1, std::nullopt) != "9ec915c24e1f68e5");
    }

    {
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_equal("empty dir", (size_t) 0, disk.get_entries().size());
        t.assert_true("save", disk.save(state));
        t.assert_true("save again", disk.save(state));
        t.assert_equal("one file", (size_t) 1, disk.get_entries().size());
        t.assert_equal("size", (size_t) fs::file_size(dir / disk.get_entries().front().name), disk.size());
    }

    {
        // the files are found again after a restart
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_equal("scan", (size_t) 1, disk.get_entries().size());

        const auto & entry = disk.get_entries().front();
        t.assert_equal("n_tokens", n_tok, entry.tokens.size());
        t.assert_equal("tokens in the index", n_tok, entry.tokens.get_common_prefix(tokens));

        const auto other = make_cache_state(n_tok + 50, 2, 10);
        t.assert_equal("lookup", n_tok - 1, other.prompt.tokens.get_common_prefix(entry.tokens));

        const size_t n_max = 100000;

        server_prompt_cache_state loaded;
        t.assert_true("load, not enough shared",  !disk.load(other.prompt.tokens, n_tok - 1, n_max, loaded));
        t.assert_true("load, prompt is too long", !disk.load(other.prompt.tokens, 0, n_tok - 1, loaded));
        t.assert_true("load", disk.load(other.prompt.tokens, n_tok - 2, n_max, loaded));
        t.assert_equal("tokens", n_tok, loaded.prompt.tokens.get_common_prefix(tokens));
        t.assert_equal("tokens size", n_tok, loaded.prompt.tokens.size());
        t.assert_true("state", loaded.data.main == state.data.main);
        t.assert_true("draft state", loaded.data.drft == state.data.drft);
        t.assert_equal("checkpoints", (size_t) 1, loaded.prompt.checkpoints.size());

        const auto & ckpt     = *loaded.prompt.checkpoints.front();
        const auto & ckpt_ref = *state.prompt.checkpoints.front();
        t.assert_equal("checkpoint n_tokens", ckpt_ref.n_tokens, ckpt.n_tokens);
        t.assert_equal("checkpoint pos_min", ckpt_ref.pos_min, ckpt.pos_min);
        t.assert_equal("checkpoint pos_max", ckpt_ref.pos_max, ckpt.pos_max);
        t.assert_true("checkpoint data", ckpt.data_tgt == ckpt_ref.data_tgt && ckpt.data_dft.empty() && ckpt.data_spec == ckpt_ref.data_spec);

        // same length, other last token: both are kept
        t.assert_true("save other", disk.save(make_cache_state(n_tok, 2, 1000)));
        t.assert_equal("two files", (size_t) 2, disk.get_entries().size());

        // a longer prompt replaces the prompts that are its prefix
        auto longer = make_cache_state(n_tok, 1, 1000);
        longer.prompt.tokens.push_back(3);
        t.assert_true("save longer", disk.save(longer));
        t.assert_equal("prefix removed", (size_t) 2, disk.get_entries().size());
        t.assert_equal("longer is the newest", n_tok + 1, disk.get_entries().back().tokens.size());
    }

    {
        // a file that is not a cache file is left alone
        const fs::path path_other = dir / "notes.cache";
        std::ofstream(path_other) << "not a cache file";

        // another model sees the files but cannot use them
        server_prompt_cache_disk disk(dir.string(), "fedcba9876543210", 0, false);
        t.assert_equal("other compat, files", (size_t) 2, disk.get_entries().size());
        t.assert_equal("other compat, n_tokens", (size_t) 0, disk.get_entries().front().tokens.size());
        t.assert_true("other compat, size", disk.size() > 2000);
        t.assert_true("file name", string_starts_with(disk.get_entries().front().name, "0123456789abcdef-") && string_ends_with(disk.get_entries().front().name, ".cache"));
    }

    {
        // room for two files of this size
        server_prompt_cache_disk disk(dir.string(), compat, 4000, false);
        const std::string oldest = disk.get_entries().front().name;

        t.assert_true("save over the limit", disk.save(make_cache_state(n_tok, 4, 1000)));
        t.assert_equal("oldest removed", (size_t) 2, disk.get_entries().size());
        t.assert_true("oldest file removed", !fs::exists(dir / oldest));
        t.assert_true("too large", !disk.save(make_cache_state(n_tok, 5, 5000)));
        t.assert_equal("quota skips", (uint64_t) 1, disk.get_stats().n_skips_quota);
    }

    {
        // a broken file is removed
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        const auto & entry = disk.get_entries().front();
        const fs::path path = dir / entry.name;
        fs::resize_file(path, fs::file_size(path) - 1);

        // the other file matches the same prompt and is loaded in its place
        server_prompt_cache_state loaded;
        t.assert_true("load with a broken file", disk.load(tokens, 0, 100000, loaded));
        t.assert_equal("broken file removed", (size_t) 1, disk.get_entries().size());
        t.assert_true("broken file deleted", !fs::exists(path));

        const fs::path path_last = dir / disk.get_entries().front().name;
        fs::resize_file(path_last, fs::file_size(path_last) - 1);
        server_prompt_cache_disk disk_new(dir.string(), compat, 0, false);
        t.assert_equal("broken file removed by the scan", (size_t) 0, disk_new.get_entries().size());
    }

    t.assert_true("other file is kept", fs::exists(dir / "notes.cache"));

    {
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_true("save before corrupting header", disk.save(state));
        const fs::path path = dir / disk.get_entries().front().name;
#ifndef _WIN32
        const auto perms = fs::status(path).permissions();
        fs::permissions(path, fs::perms::none);
        if (!std::ifstream(path)) {
            server_prompt_cache_disk unreadable(dir.string(), compat, 0, false);
            t.assert_equal("unreadable file counts towards quota", disk.size(), unreadable.size());
            server_prompt_cache_state loaded;
            t.assert_true("unreadable file not loaded", !disk.load(tokens, 0, 100000, loaded));
            t.assert_true("unreadable file kept", fs::exists(path));
        }
        fs::permissions(path, perms);
#endif
        {
            std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
            const uint64_t sizes[] = { UINT64_MAX, state.data.main.size() + state.data.drft.size() + 1 };
            const std::streamoff offset_main_size = 2 * sizeof(uint32_t) + 3 * sizeof(uint64_t);
            file.seekp(offset_main_size);
            file.write((const char *) sizes, sizeof(sizes));
        }
        server_prompt_cache_disk scanned(dir.string(), compat, 0, false);
        t.assert_true("wrapped header sizes rejected during scan", scanned.get_entries().empty());

        t.assert_true("save before corrupting checkpoint", scanned.save(state));
        {
            std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
            const uint64_t size_tgt = 0;
            const std::streamoff payload = state.prompt.checkpoints.front()->size();
            file.seekp(-payload - 3 * (std::streamoff) sizeof(uint64_t), std::ios::end);
            file.write((const char *) &size_tgt, sizeof(size_tgt));
        }
        server_prompt_cache_state loaded;
        t.assert_true("unused checkpoint bytes rejected", !scanned.load(tokens, 0, 100000, loaded));
        t.assert_true("invalid checkpoint removed", !fs::exists(path));
    }

    {
        // the last user message predates the tool calls
        fs::remove_all(dir);
        fs::create_directories(dir);

        auto st = make_cache_state(n_tok, 1, 1000);
        st.prompt.checkpoints.clear();
        st.prompt.n_system = 25;
        st.prompt.last_user_pos = 75;
        const std::vector<std::pair<int64_t, int>> ckpts = { {10, 1}, {20, 1}, {60, 2}, {70, 2}, {90, 3}, {100, 4}, {130, 4} };
        for (const auto & [n, id_task] : ckpts) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = n;
            ckpt->id_task  = id_task;
            ckpt->pos_min  = 0;
            ckpt->pos_max  = (llama_pos) n;
            ckpt->data_tgt = { 1 };
            st.prompt.checkpoints.push_back(std::move(ckpt));
        }

        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_true("thin, save", disk.save(st));

        server_prompt_cache_state loaded;
        t.assert_true("thin, load", disk.load(st.prompt.tokens, 0, 100000, loaded));

        std::vector<int64_t> n_tokens;
        for (const auto & ckpt : loaded.prompt.checkpoints) {
            n_tokens.push_back(ckpt->n_tokens);
        }
        t.assert_true("thin, kept", n_tokens == std::vector<int64_t>({ 20, 70, 100, 130 }));

        st.prompt.tokens.push_back(9);
        st.prompt.last_user_pos = st.prompt.n_system;
        t.assert_true("first turn, save", disk.save(st));
        t.assert_true("first turn, load", disk.load(st.prompt.tokens, 0, 100000, loaded));
        t.assert_equal("first turn, no duplicate", (size_t) 3, loaded.prompt.checkpoints.size());

        disk.min_tokens = n_tok + 1;
        t.assert_true("min tokens, not saved", !disk.save(make_cache_state(n_tok, 9, 1000)));
        t.assert_equal("short prompt skips", (uint64_t) 1, disk.get_stats().n_skips_min_tokens);
        disk.lora.emplace_back();
        t.assert_true("different lora, not saved", !disk.save(state));
        t.assert_equal("lora skips", (uint64_t) 1, disk.get_stats().n_skips_lora);
        t.assert_equal("only one skip reason", (uint64_t) 1, disk.get_stats().n_skips_min_tokens);
    }

    {
        fs::remove_all(dir);
        fs::create_directories(dir);
        server_prompt_cache_disk disk(dir.string(), compat, 4000, false);
        auto longer = make_cache_state(n_tok, 1, 2000);
        longer.prompt.tokens.push_back(3);
        t.assert_true("save replacement", disk.save(longer));
        const auto path = dir / disk.get_entries().front().name;
        fs::remove(path);
        fs::create_directory(path);

        t.assert_true("save prefix", disk.save(state));
        t.assert_true("save unrelated prompt", disk.save(make_cache_state(n_tok, 2, 1000)));
        const auto prefix = dir / disk.get_entries().front().name;
        const auto other  = dir / disk.get_entries().back().name;
        t.assert_true("rename failed", !disk.save(longer));
        t.assert_true("prefix kept", fs::is_regular_file(prefix));
        t.assert_true("unrelated prompt kept", fs::is_regular_file(other));
        t.assert_equal("no eviction on failure", (uint64_t) 0, disk.get_stats().n_evictions);
    }

    {
        fs::remove_all(dir);
        fs::create_directories(dir);
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_true("save before lock failure", disk.save(state));
        const auto tmp = dir / (disk.get_entries().front().name + ".tmp");
        std::ofstream(tmp) << "partial";
        const auto lock = dir / ".lock";
        fs::remove(lock);
        fs::create_directory(lock);

        server_prompt_cache_disk restarted(dir.string(), compat, 0, false);
        t.assert_true("no unlocked scan", restarted.get_entries().empty());
        server_prompt_cache_state loaded;
        t.assert_true("no unlocked load", !disk.load(tokens, 0, 100000, loaded));
        t.assert_true("no unlocked save", !disk.save(make_cache_state(n_tok, 2, 1000)));
        t.assert_true("no unlocked cleanup", fs::exists(tmp));

        fs::remove(lock);
        t.assert_true("retry initial scan", restarted.load(tokens, 0, 100000, loaded));
        t.assert_true("cleanup after lock recovery", !fs::exists(tmp));
        t.assert_true("save after lock recovery", disk.save(make_cache_state(n_tok, 2, 1000)));
    }

    {
        fs::remove_all(dir);
        fs::create_directories(dir);
        server_prompt_cache_disk writer(dir.string(), compat, 0, false);
        fs::last_write_time(dir, fs::file_time_type::clock::now() - std::chrono::hours(1));
        server_prompt_cache_disk reader(dir.string(), compat, 0, false);
        server_prompt_cache_state loaded;
        t.assert_true("shared, initial miss", !reader.load(tokens, 0, 100000, loaded));
        t.assert_true("shared, write after miss", writer.save(state));
        t.assert_true("shared, discover new file", reader.load(tokens, 0, 100000, loaded));
        t.assert_true("shared, new state", loaded.data.main == state.data.main);
    }

    {
        fs::remove_all(dir);
        fs::create_directories(dir);
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        const auto request = make_cache_state(101, 3, 1000);
        auto longer = make_cache_state(101, 1, 1000);
        while (longer.prompt.tokens.size() < 200) {
            longer.prompt.tokens.push_back(4);
        }
        t.assert_true("save 100/200 match", disk.save(longer));
        server_prompt_cache_state loaded;
        t.assert_true("equal fraction, skip read", !disk.load(request.prompt.tokens, 50, 200, loaded, 0.5f));
        t.assert_equal("no disk reads", (uint64_t) 0, disk.get_stats().n_loads);
        t.assert_true("save 80/81 match", disk.save(make_cache_state(81, 2, 1000)));
        t.assert_true("shorter prefix with better fraction", disk.load(request.prompt.tokens, 50, 200, loaded, 0.5f));
        t.assert_equal("only eligible file loaded", (size_t) 81, loaded.prompt.tokens.size());

        t.assert_true("has_better, eligible file", disk.has_better(request.prompt.tokens, 50, 200, 0.5f));
        disk.min_tokens = 30;
        t.assert_true("has_better, gain is too small", !disk.has_better(request.prompt.tokens, 50, 200, 0.5f));
        t.assert_true("load, gain is too small", !disk.load(request.prompt.tokens, 50, 200, loaded, 0.5f));
        t.assert_equal("gain is too small, no disk reads", (uint64_t) 1, disk.get_stats().n_loads);
    }

    {
        // two servers with different models share the directory, both started on an empty directory
        fs::remove_all(dir);
        fs::create_directories(dir);

        server_prompt_cache_disk disk_a(dir.string(), compat, 0, false);
        server_prompt_cache_disk disk_b(dir.string(), "fedcba9876543210", 4000, false);

        t.assert_true("shared, save a", disk_a.save(make_cache_state(n_tok, 1, 1000)));
        t.assert_true("shared, save a again", disk_a.save(make_cache_state(n_tok, 2, 1000)));
        const std::string oldest = disk_a.get_entries().front().name;
        fs::last_write_time(dir / oldest, fs::file_time_type::clock::now() - std::chrono::hours(1));

        // b sees the files of a and removes the oldest one to stay under its limit
        t.assert_true("shared, save b", disk_b.save(make_cache_state(n_tok, 3, 1000)));
        t.assert_equal("shared, b sees all files", (size_t) 2, disk_b.get_entries().size());
        t.assert_true("shared, oldest file removed", !fs::exists(dir / oldest));

        // a finds out when it looks for the removed prompt, the other one is still there
        const auto state_1 = make_cache_state(n_tok, 1, 1000);
        const auto state_2 = make_cache_state(n_tok, 2, 1000);
        server_prompt_cache_state loaded;
        t.assert_true("shared, removed prompt", !disk_a.load(state_1.prompt.tokens, n_tok - 1, 100000, loaded));
        t.assert_equal("shared, a sees all files", (size_t) 2, disk_a.get_entries().size());
        t.assert_true("shared, kept prompt", disk_a.load(state_2.prompt.tokens, 0, 100000, loaded));
        t.assert_equal("shared, kept prompt tokens", n_tok, loaded.prompt.tokens.get_common_prefix(state_2.prompt.tokens));

        // a file left by a killed server is removed
        const fs::path path_tmp = dir / (oldest + ".tmp");
        std::ofstream(path_tmp) << "partial";
        t.assert_true("shared, save a after tmp", disk_a.save(make_cache_state(n_tok, 4, 1000)));
        t.assert_true("shared, tmp file removed", !fs::exists(path_tmp));
    }

    fs::remove_all(dir);
}

// fork (modelai): a compacted state is only for the conversation that was compacted
// fork (modelai)
static void test_server_prompt_cache_disk_alora(testing & t) {
    namespace fs = std::filesystem;

    const fs::path dir_all = fs::temp_directory_path() / ("test-server-cache-disk-alora-" + std::to_string(std::random_device{}()));

    const std::string compat = "0123456789abcdef";
    const size_t      n_max  = 100000;

    for (const bool is_compacted : { false, true }) {
        const std::string what = is_compacted ? ", compacted" : "";

        const fs::path dir = dir_all / (is_compacted ? "compacted" : "complete");
        fs::create_directories(dir);

        auto state = make_cache_state(138, 1, 1000);
        state.prompt.alora_start = 100;
        if (is_compacted) {
            state.prompt.compaction = make_compaction(5, 3, 90, state.prompt.tokens);
        }

        auto next = state.prompt.tokens.clone();
        next.push_back(3);

        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_true("save" + what, disk.save(state));
        t.assert_equal("size" + what, (size_t) fs::file_size(dir / disk.get_entries().back().name), disk.get_entries().back().size);

        // the same process, one that reads the directory, and one that reads it again and knows the file
        for (int i = 0; i < 3; i++) {
            const std::string when = what + (i == 0 ? "" : i == 1 ? ", after a restart" : ", when the directory has changed");
            server_prompt_cache_disk restarted(dir.string(), compat, 0, false);
            auto & cur = i == 0 ? disk : restarted;
            if (i == 2) {
                std::error_code ec;
                fs::last_write_time(dir, fs::file_time_type::clock::now() - std::chrono::hours(1), ec);
            }

            server_prompt_cache_state loaded;
            t.assert_true("the slot has all that can be used" + when, !cur.has_better(next, 100, n_max, -1.0f) && !cur.load(next, 100, n_max, loaded));
            t.assert_true("load" + when, cur.has_better(next, 99, n_max, -1.0f) && cur.load(next, 99, n_max, loaded));
            t.assert_equal("start" + when, 100, loaded.prompt.alora_start);
            t.assert_equal("tokens" + when, (size_t) 138, loaded.prompt.tokens.size());
            t.assert_equal("what the next turn can use" + when, 100, loaded.prompt.get_usable_prefix(next, {}));
            t.assert_true("state" + when, loaded.data.main == state.data.main && loaded.data.drft == state.data.drft);
            t.assert_equal("checkpoints" + when, (size_t) 1, loaded.prompt.checkpoints.size());
            t.assert_true("compacted tokens" + when, loaded.prompt.compaction.active() == is_compacted);
        }
    }

    t.test("a file that is not valid", [&](testing & t) {
        const fs::path dir = dir_all / "bad";
        fs::create_directories(dir);

        auto state = make_cache_state(138, 1, 1000);
        state.prompt.alora_start = 100;

        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_true("save", disk.save(state));
        {
            std::fstream file(dir / disk.get_entries().front().name, std::ios::binary | std::ios::in | std::ios::out);
            uint64_t size_tokens = 0;
            file.seekg(24);
            file.read((char *) &size_tokens, sizeof(size_tokens));
            int32_t start = 0;
            file.seekg(56 + size_tokens); // the header and the tokens
            file.read((char *) &start, sizeof(start));
            t.assert_equal("the start is there", 100, start);
            start = -5;
            file.seekp(56 + size_tokens);
            file.write((const char *) &start, sizeof(start));
        }
        t.assert_true("negative start", server_prompt_cache_disk(dir.string(), compat, 0, false).get_entries().empty());
    });

    fs::remove_all(dir_all);
}

static void test_server_prompt_cache_disk_compacted(testing & t) {
    namespace fs = std::filesystem;

    const fs::path dir = fs::temp_directory_path() / ("test-server-cache-disk-compacted-" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);

    const std::string compat = "0123456789abcdef";
    const size_t      n_max  = 100000;

    const auto complete = make_cache_state(138, 1, 1000);
    auto compacted = make_cache_state(138, 1, 400);
    compacted.data.main.assign(400, 9);
    compacted.prompt.compaction = make_compaction(5, 3, 120, complete.prompt.tokens);

    auto next = complete.prompt.tokens.clone();
    next.push_back(3);
    const auto other = make_cache_state(138, 2, 10).prompt.tokens.clone(); // all tokens but the last one are the same

    const auto read_version = [&](const std::string & name) {
        uint32_t res[2] = {};
        std::ifstream(dir / name, std::ios::binary).read((char *) res, sizeof(res));
        return res[1];
    };

    t.test("only for its conversation", [&](testing & t) {
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        t.assert_true("save", disk.save(compacted));
        t.assert_equal("size", (size_t) fs::file_size(dir / disk.get_entries().front().name), disk.size());

        // the same process, and one that reads the directory
        for (int i = 0; i < 2; i++) {
            const std::string when = i == 0 ? "" : ", after a restart";
            server_prompt_cache_disk restarted(dir.string(), compat, 0, false);
            auto & cur = i == 0 ? disk : restarted;

            server_prompt_cache_state loaded;
            t.assert_true("another conversation" + when, !cur.has_better(other, 0, n_max, -1.0f) && !cur.load(other, 0, n_max, loaded));
            t.assert_equal("the file stays" + when, (size_t) 1, cur.get_entries().size());
            t.assert_true("next turn" + when, cur.has_better(next, 0, n_max, -1.0f) && cur.load(next, 0, n_max, loaded));
            t.assert_true("state" + when, loaded.data.main == compacted.data.main && loaded.data.drft == compacted.data.drft);
            t.assert_equal("checkpoints" + when, (size_t) 1, loaded.prompt.checkpoints.size());
            t.assert_equal("p0" + when, 3,   loaded.prompt.compaction.p0);
            t.assert_equal("p1" + when, 120, loaded.prompt.compaction.p1);
            t.assert_true("only its conversation goes on" + when, loaded.prompt.is_continued_by(next, {}) && !loaded.prompt.is_continued_by(other, {}));
        }
    });

    t.test("the messages decide", [&](testing & t) {
        const fs::path dir_chat = dir / "chat";
        fs::create_directories(dir_chat);
        server_prompt_cache_disk disk(dir_chat.string(), compat, 0, false);

        const auto first = make_msg("user", std::string(200, 'x'));
        const test_chat cur ({ first, make_msg("assistant", "A"), make_msg("user", "two") });
        const test_chat turn({ first, make_msg("assistant", "A"), make_msg("user", "two"), make_msg("assistant", "B"), make_msg("user", "three") });
        const test_chat fork({ first, make_msg("assistant", "A"), make_msg("user", "2") });

        server_prompt_cache_state state;
        state.prompt.tokens     = cur.tokens.clone();
        state.prompt.compaction = make_compaction(1, 0, 200, cur.tokens, cur.hashes);
        state.data.main         = { 1, 2, 3 };
        t.assert_true("save", disk.save(state));

        server_prompt_cache_state loaded;
        t.assert_true("another second message", !disk.has_better(fork.tokens, 0, n_max, -1.0f, fork.hashes) && !disk.load(fork.tokens, 0, n_max, loaded, -1.0f, fork.hashes));
        t.assert_true("next turn, messages not known", !disk.has_better(turn.tokens, 0, n_max, -1.0f) && !disk.load(turn.tokens, 0, n_max, loaded));
        t.assert_true("next turn", disk.has_better(turn.tokens, 0, n_max, -1.0f, turn.hashes) && disk.load(turn.tokens, 0, n_max, loaded, -1.0f, turn.hashes));
        t.assert_true("next turn, loaded", loaded.prompt.is_continued_by(turn.tokens, turn.hashes) && !loaded.prompt.is_continued_by(fork.tokens, fork.hashes));

        // the server asks its cache, which asks the disk
        server_prompt_cache cache(0, 0);
        cache.disk = std::make_unique<server_prompt_cache_disk>(dir_chat.string(), compat, 0, false);
        t.assert_true("through the cache, messages not known", !cache.has_better({}, turn.tokens, {}, n_max, {}));
        t.assert_true("through the cache, next turn", cache.has_better({}, turn.tokens, {}, n_max, turn.hashes));
    });

    t.test("another server replaces the state", [&](testing & t) {
        const fs::path dir_two = dir / "two";
        fs::create_directories(dir_two);

        // the same text and size, compacted for two conversations
        const auto hashes_a = make_hashes({ make_msg("user", "a") });
        const auto hashes_b = make_hashes({ make_msg("user", "b") });
        const auto make_state = [&](const server_message_hashes & hashes) {
            auto res = make_cache_state(138, 1, 400);
            res.prompt.compaction = make_compaction(5, 3, 130, server_tokens(llama_tokens{ 1 }, false), hashes);
            return res;
        };

        server_prompt_cache_disk disk_a(dir_two.string(), compat, 0, false);
        t.assert_true("save", disk_a.save(make_state(hashes_a)));
        const size_t size = disk_a.size();

        server_prompt_cache_disk disk_b(dir_two.string(), compat, 0, false);
        t.assert_true("save, the other server", disk_b.save(make_state(hashes_b)));
        t.assert_true("one file of the same size", disk_b.get_entries().size() == 1 && disk_b.size() == size);

        server_prompt_cache_state loaded;
        t.assert_true("not there any more", !disk_a.load(next, 0, n_max, loaded, -1.0f, hashes_a));
        t.assert_true("the new one", disk_a.load(next, 0, n_max, loaded, -1.0f, hashes_b));
    });

    t.test("compacted and complete states of the same text", [&](testing & t) {
        server_prompt_cache_disk disk(dir.string(), compat, 0, false);
        const std::string name = disk.get_entries().front().name;
        t.assert_equal("version of a compacted state", (1u << 31) | 2u, read_version(name));

        const auto check = [&](const std::string & what, const server_prompt_cache_state & state) {
            t.assert_true(what + ", save", disk.save(state));
            t.assert_equal(what + ", one file", (size_t) 1, disk.get_entries().size());
            t.assert_equal(what + ", size", (size_t) fs::file_size(dir / name), disk.size());
            server_prompt_cache_state loaded;
            t.assert_true(what + ", load", disk.load(next, 0, n_max, loaded));
            t.assert_true(what + ", the newest state", loaded.data.main == state.data.main);
            t.assert_true(what + ", compacted", loaded.prompt.compaction.active() == state.prompt.compaction.active());
        };

        check("complete after compacted", complete);
        // the file is the same as before the compacted states had one of their own
        t.assert_equal("version of a complete state", 2u, read_version(name));
        const uintmax_t size_complete = 56 + complete.prompt.tokens.serialize().size() + 1000 + 3 + 40 + 5;
        t.assert_equal("size of a complete state", size_complete, fs::file_size(dir / name));
        server_prompt_cache_state loaded;
        t.assert_true("complete, another conversation", disk.load(other, 0, n_max, loaded));

        check("compacted after complete", compacted);
        t.assert_equal("size of a compacted state", size_complete - 600 + server_prompt_compaction::N_BYTES, fs::file_size(dir / name));

        auto again = make_cache_state(138, 1, 300);
        again.data.main.assign(300, 8);
        again.prompt.compaction = make_compaction(6, 3, 130, complete.prompt.tokens);
        check("compacted again", again);
        t.assert_true("compacted again, another conversation", !disk.load(other, 0, n_max, loaded));
    });

    t.test("a broken file", [&](testing & t) {
        const size_t size_tokens = complete.prompt.tokens.serialize().size();
        const size_t size_chat   = server_prompt_compaction::N_BYTES;

        const auto is_rejected = [&](const std::string & what, size_t pos, const std::vector<char> & bytes) {
            std::string name;
            {
                server_prompt_cache_disk disk(dir.string(), compat, 0, false);
                t.assert_true(what + ", save", disk.save(compacted));
                name = disk.get_entries().back().name;
            }
            {
                std::fstream file(dir / name, std::ios::binary | std::ios::in | std::ios::out);
                file.seekp(pos);
                file.write(bytes.data(), bytes.size());
            }
            server_prompt_cache_disk disk(dir.string(), compat, 0, false);
            t.assert_true(what + ", removed", disk.get_entries().empty() && !fs::exists(dir / name));
        };

        const auto bytes_of = [](auto value) {
            return std::vector<char>((const char *) &value, (const char *) &value + sizeof(value));
        };

        const size_t pos_chat = 56 + size_tokens;
        is_rejected("negative start",        pos_chat,                          bytes_of((llama_pos) -1));
        is_rejected("empty range",           pos_chat + sizeof(llama_pos),      bytes_of((llama_pos) 3));
        is_rejected("range without an end",  pos_chat + sizeof(llama_pos),      bytes_of((llama_pos) -5));
        is_rejected("no text",               pos_chat + 2 * sizeof(llama_pos) + sizeof(uint32_t) + 32, bytes_of((uint32_t) 0));
        // one byte of the state counts as a part of the conversation, and the other way round
        const size_t pos_size_main = 2 * sizeof(uint32_t) + 3 * sizeof(uint64_t);
        is_rejected("the state is shorter",  pos_size_main, bytes_of((uint64_t) 399));
        is_rejected("the state is longer",   pos_size_main, bytes_of((uint64_t) 401));
        is_rejected("no conversation",       pos_size_main, bytes_of((uint64_t) (400 + size_chat)));
        is_rejected("another version",       sizeof(uint32_t), bytes_of((uint32_t) ((1u << 31) | 3u)));
        is_rejected("a complete state",      sizeof(uint32_t), bytes_of((uint32_t) 2));
    });

    fs::remove_all(dir);
}

static void test_server_tokens(testing & t) {
    t.test("basic",         test_server_tokens_basic);
    t.test("pos",           test_server_tokens_pos);
    t.test("keep_first",    test_server_tokens_keep_first);
    t.test("common_prefix", test_server_tokens_common_prefix);
    t.test("serialize",     test_server_tokens_serialize);
    t.test("clone",         test_server_tokens_clone);
    t.test("get_hash", test_server_tokens_get_hash);
}

//
// server_slot_sched
//

static void test_server_slot_sched_donor(testing & t) {
    const int n_min = 64;

    // tokens [0, n_same) are common to all prompts, the rest depends on the seed
    auto make_tokens = [](size_t n_same, size_t n, llama_token seed) {
        llama_tokens res(n);
        for (size_t i = 0; i < n; i++) {
            res[i] = i < n_same ? (llama_token) (i % 1000) : (llama_token) (seed + i % 1000);
        }
        return server_tokens(res, false);
    };

    // a slot that has processed n_done tokens of its task
    struct slot_data {
        server_task   task = server_task(SERVER_TASK_TYPE_COMPLETION);
        server_prompt prompt;
    };

    auto make_slot = [&](size_t n_same, size_t n, llama_token seed, size_t n_done) {
        auto res = std::make_unique<slot_data>();
        res->task.tokens   = make_tokens(n_same, n, seed);
        res->prompt.tokens = make_tokens(n_same, n_done, seed);
        return res;
    };

    auto make_info = [](int id, const slot_data & data) {
        server_slot_info res;
        res.id            = id;
        res.task          = &data.task;
        res.is_processing = true;
        res.prompt        = &data.prompt;
        res.can_donate    = true;
        return res;
    };

    server_slot_sched sched;
    sched.n_donor_min = n_min;

    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.tokens = make_tokens(500, 800, 5000);

    const auto s0 = make_slot(500, 900, 2000, 100); // shares 500 tokens, 100 done
    const auto s1 = make_slot(300, 900, 3000, 300); // shares 300 tokens, all done
    const auto s2 = make_slot(500, 700, 4000, 400); // shares 500 tokens, 400 done

    {
        const auto donor = sched.select_donor({ make_info(0, *s0), make_info(1, *s1) }, task, 3, 0);
        t.assert_equal("longest prefix: slot",     0,   donor.id_slot);
        t.assert_equal("longest prefix: n_tokens", 500, (int) donor.n_tokens);
    }

    {
        const auto donor = sched.select_donor({ make_info(0, *s0), make_info(1, *s1), make_info(2, *s2) }, task, 3, 0);
        t.assert_equal("same prefix, the furthest along: slot",     2,   donor.id_slot);
        t.assert_equal("same prefix, the furthest along: n_tokens", 500, (int) donor.n_tokens);
    }

    t.assert_equal("the slot has enough",      -1, sched.select_donor({ make_info(0, *s0) }, task, 3, 500 - n_min + 1).id_slot);
    t.assert_equal("the slot has just too few", 0, sched.select_donor({ make_info(0, *s0) }, task, 3, 500 - n_min).id_slot);
    t.assert_equal("own slot is skipped",      -1, sched.select_donor({ make_info(0, *s0) }, task, 0, 0).id_slot);
    t.assert_equal("no slots",                 -1, sched.select_donor({}, task, 0, 0).id_slot);

    {
        auto info = make_info(0, *s0);
        info.can_donate = false;
        t.assert_equal("cannot donate", -1, sched.select_donor({ info }, task, 3, 0).id_slot);
    }

    {
        auto info = make_info(0, *s0);
        info.is_processing = false;
        t.assert_equal("idle slot", -1, sched.select_donor({ info }, task, 3, 0).id_slot);
    }

    {
        // the prefix is shorter than the min
        const auto s = make_slot(n_min - 1, 900, 2000, 0);
        t.assert_equal("prefix too short", -1, sched.select_donor({ make_info(0, *s) }, task, 3, 0).id_slot);
    }

    {
        // the slot still holds a longer match from its previous task
        auto s = make_slot(200, 900, 2000, 0);
        s->prompt.tokens = make_tokens(500, 600, 5000);
        const auto donor = sched.select_donor({ make_info(0, *s) }, task, 3, 0);
        t.assert_equal("tokens of the previous task: slot",     0,   donor.id_slot);
        t.assert_equal("tokens of the previous task: n_tokens", 600, (int) donor.n_tokens);
    }

    // the memory is copied as a whole
    sched.donor_exact = true;
    {
        auto info = make_info(0, *s0);

        info.n_task_done = -1;
        t.assert_equal("exact: not started", 0, sched.select_donor({ info }, task, 3, 0).id_slot);

        info.n_task_done = 500;
        t.assert_equal("exact: at the end of the shared tokens", 0, sched.select_donor({ info }, task, 3, 0).id_slot);

        info.n_task_done = 501;
        const auto past = make_slot(500, 900, 2000, 501);
        info.prompt = &past->prompt;
        t.assert_equal("exact: past the shared tokens", -1, sched.select_donor({ info }, task, 3, 0).id_slot);

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->pos_min = ckpt->pos_max = 249;
        ckpt->n_tokens = 250;
        past->prompt.checkpoints.push_back(ckpt);
        t.assert_equal("exact: reuse checkpoint", 250, sched.select_donor({ info }, task, 3, 0).n_tokens);
        t.assert_equal("exact: checkpoint saves too little", -1, sched.select_donor({ info }, task, 3, 200).id_slot);
        t.assert_equal("exact: shorter prefix reuses more", 1, sched.select_donor({ info, make_info(1, *s1) }, task, 3, 0).id_slot);
    }

    {
        // the task has the same prompt as the slot: 1 token is left for the task
        server_task same(SERVER_TASK_TYPE_COMPLETION);
        same.tokens = make_tokens(500, 900, 2000);
        const auto donor = sched.select_donor({ make_info(0, *s0) }, same, 3, 0);
        t.assert_equal("exact: same prompt: slot",     0,   donor.id_slot);
        t.assert_equal("exact: same prompt: n_tokens", 899, (int) donor.n_tokens);

        sched.donor_exact = false;
        t.assert_equal("same prompt: n_tokens", 900, (int) sched.select_donor({ make_info(0, *s0) }, same, 3, 0).n_tokens);
    }
}

static void test_server_slot_sched_save(testing & t) {
    auto make_tokens = [](size_t n_same, size_t n, llama_token seed) {
        llama_tokens res(n);
        for (size_t i = 0; i < n; i++) {
            res[i] = i < n_same ? (llama_token) i : (llama_token) (seed + i);
        }
        return server_tokens(res, false);
    };

    server_slot_sched sched;
    sched.slot_prompt_similarity = 0.1f;
    sched.n_save_min = 64;

    server_prompt_cache cache(0, 0);

    // system prompt [0, 600), last user message [600, 800), generated [800, 1000)
    server_prompt prompt;
    prompt.tokens        = make_tokens(1000, 1000, 0);
    prompt.n_system      = 600;
    prompt.last_user_pos = 600;
    prompt.last_user_end = 800;

    server_slot_info slot;
    slot.id     = 0;
    slot.prompt = &prompt;

    auto is_saved = [&](size_t n_same, size_t n) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.tokens = make_tokens(n_same, n, 5000);
        return sched.select({ slot }, task, {}, &cache).update_cache;
    };

    t.assert_true("other conversation, same system prompt", is_saved(600, 900));
    t.assert_true("other conversation, same start of the user message", is_saved(603, 900));
    t.assert_true("less than half is kept", is_saved(400, 900));
    t.assert_true("next turn", !is_saved(1000, 1200));
    t.assert_true("next turn, the generated tokens are not sent back", !is_saved(800, 1200));

    prompt.tokens = make_tokens(660, 660, 0);
    t.assert_true("too few tokens are lost", !is_saved(600, 900));
    prompt.tokens = make_tokens(700, 700, 0);
    t.assert_true("the user message was partly processed", is_saved(600, 900));
    t.assert_true("the same user message goes on", !is_saved(700, 900));

    prompt.tokens = make_tokens(1000, 1000, 0);
    prompt.last_user_end = -1;
    t.assert_true("no message spans", !is_saved(600, 900));
}

// fork (modelai): the choice of a slot when one of them is compacted
static void test_server_slot_sched_compacted(testing & t) {
    server_slot_sched sched;
    sched.slot_prompt_similarity = 0.1f;
    sched.n_save_min = 64;

    server_prompt_cache cache(0, 0);

    // both have the first 600 tokens of the request, the compacted one has 100 more
    server_prompt complete;
    complete.tokens = make_cache_tokens(600, 1000, 5000);
    server_prompt compacted;
    compacted.tokens     = make_cache_tokens(700, 1000, 6000);
    compacted.compaction = make_compaction(1, 0, 900, compacted.tokens);

    server_slot_info slot0;
    slot0.id          = 0;
    slot0.prompt      = &compacted;
    slot0.t_last_used = 1;
    server_slot_info slot1;
    slot1.id          = 1;
    slot1.prompt      = &complete;
    slot1.t_last_used = 2;

    const auto select = [&](const std::vector<server_slot_info> & slots, const server_tokens & tokens) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.tokens = tokens.clone();
        return sched.select(slots, task, {}, &cache);
    };

    const auto other = make_cache_tokens(700, 900, 7000);
    t.assert_equal("another conversation goes to the complete slot", 1, select({ slot0, slot1 }, other).id_slot);

    auto next = compacted.tokens.clone();
    next.push_back(8000);
    auto plan = select({ slot0, slot1 }, next);
    t.assert_equal("the next turn goes to its slot", 0, plan.id_slot);
    t.assert_true("the next turn, nothing to save", !plan.update_cache);

    // the request has the messages of the compacted conversation, but not its text
    {
        const auto hashes = make_hashes({ make_msg("user", "Hello") });
        const auto chat   = compacted.compaction.chat;
        compacted.compaction.chat = server_prompt_chat(nullptr, compacted.tokens, hashes);

        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.tokens = other.clone();
        t.assert_equal("messages not known", 1, sched.select({ slot0, slot1 }, task, {}, &cache).id_slot);
        task.params.message_hashes = hashes;
        t.assert_equal("the same messages", 0, sched.select({ slot0, slot1 }, task, {}, &cache).id_slot);

        compacted.compaction.chat = chat;
    }

    // the same conversation in the cache: the slot has a shorter start of the request, and nothing that has to be saved
    {
        const auto hashes = make_hashes({ make_msg("user", "Hello") });

        server_prompt saved;
        saved.tokens     = compacted.tokens.clone();
        saved.compaction = make_compaction(1, 0, 900, saved.tokens, hashes);
        server_prompt_cache cache_saved(0, 0);
        t.assert_true("in the cache, save", cache_saved.alloc(saved, 100, 0) != nullptr);

        server_prompt start;
        start.tokens = make_cache_tokens(300, 500, 8000);
        server_slot_info slot;
        slot.id     = 0;
        slot.prompt = &start;

        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.tokens = other.clone();
        t.assert_true("in the cache, messages not known", !sched.select({ slot }, task, {}, &cache_saved).update_cache);
        task.params.message_hashes = hashes;
        t.assert_true("in the cache, the same messages", sched.select({ slot }, task, {}, &cache_saved).update_cache);
    }

    // without the rule the request would take 700 of the 1000 tokens, and the compacted conversation would be lost
    plan = select({ slot0 }, other);
    t.assert_equal("only a compacted slot", 0, plan.id_slot);
    t.assert_true("only a compacted slot, its conversation is saved", plan.update_cache);

    compacted.compaction.p0 = 650;
    t.assert_equal("650 complete tokens are more than 600", 0, select({ slot0, slot1 }, other).id_slot);
    compacted.compaction.p0 = 550;
    t.assert_equal("550 complete tokens are less than 600", 1, select({ slot0, slot1 }, other).id_slot);

    // the task asks for the slot
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.tokens  = other.clone();
    task.id_slot = 0;
    compacted.compaction.p0 = 0;
    plan = sched.select({ slot0, slot1 }, task, {}, &cache);
    t.assert_equal("the slot of the task", 0, plan.id_slot);
    t.assert_true("the slot of the task, its conversation is saved", plan.update_cache);
}

static void test_server_slot_sched(testing & t) {
    t.test("donor", test_server_slot_sched_donor);
    t.test("save", test_server_slot_sched_save);
    t.test("compacted", test_server_slot_sched_compacted);
}

//
// string / json helpers
//

static void test_utf8(testing & t) {
    t.test("validate_utf8", [](testing & t) {
        t.assert_equal("empty",            (size_t) 0, validate_utf8(""));
        t.assert_equal("ascii",            (size_t) 3, validate_utf8("abc"));
        t.assert_equal("full 2-byte",      (size_t) 3, validate_utf8("a\xC3\xA9"));
        t.assert_equal("full 3-byte",      (size_t) 4, validate_utf8("a\xE2\x82\xAC"));
        t.assert_equal("full 4-byte",      (size_t) 5, validate_utf8("a\xF0\x9F\x98\x80"));
        t.assert_equal("cut 2-byte (1/2)", (size_t) 1, validate_utf8("a\xC3"));
        t.assert_equal("cut 3-byte (1/3)", (size_t) 1, validate_utf8("a\xE2"));
        t.assert_equal("cut 3-byte (2/3)", (size_t) 1, validate_utf8("a\xE2\x82"));
        t.assert_equal("cut 4-byte (1/4)", (size_t) 1, validate_utf8("a\xF0"));
        t.assert_equal("cut 4-byte (2/4)", (size_t) 1, validate_utf8("a\xF0\x9F"));
        t.assert_equal("cut 4-byte (3/4)", (size_t) 1, validate_utf8("a\xF0\x9F\x98"));
        t.assert_equal("cut only",         (size_t) 0, validate_utf8("\xF0\x9F\x98"));
        t.assert_equal("full then cut",    (size_t) 4, validate_utf8("\xF0\x9F\x98\x80\xC3"));
    });

    t.test("realtime text split across tokens", [](testing & t) {
        common_chat_input pending;
        pending.append("a\xE6", 1);
        const auto first = server_realtime_take_text(pending);
        t.assert_equal("complete prefix", std::string("a"), first.text);
        pending.append("\xB5", 2);
        t.assert_true("still incomplete", server_realtime_take_text(pending).empty());
        pending.append("\x84", 3);
        const auto last = server_realtime_take_text(pending);
        t.assert_true("valid delta", is_valid_utf8(last.text));
        t.assert_equal("joined text", std::string("a\xE6\xB5\x84"), first.text + last.text);
        t.assert_true("token alignment", last.tokens == llama_tokens({LLAMA_TOKEN_NULL, 2, 3}));
        t.assert_true("drained", pending.empty());
    });

    t.test("is_valid_utf8", [](testing & t) {
        t.assert_true("empty",          is_valid_utf8(""));
        t.assert_true("ascii",          is_valid_utf8("hello"));
        t.assert_true("multi-byte",     is_valid_utf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"));
        t.assert_true("truncated",      !is_valid_utf8("\xE2\x82"));
        t.assert_true("bad cont. byte", !is_valid_utf8("\xC3\x41"));
        t.assert_true("lone cont. byte", !is_valid_utf8("\x80"));
        t.assert_true("invalid lead",   !is_valid_utf8("\xFF"));
    });
}

static void test_sse(testing & t) {
    t.test("oai", [](testing & t) {
        t.assert_equal("single", std::string("data: {\"a\":1}\n\n"), format_oai_sse(json{{"a", 1}}));
        t.assert_equal("array",  std::string("data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"),
                format_oai_sse(json::array({json{{"a", 1}}, json{{"b", 2}}})));
        t.assert_equal("invalid utf8 replaced", std::string("data: \"x\xEF\xBF\xBD\"\n\n"), format_oai_sse(json("x\xC3")));
    });

    t.test("oai_resp", [](testing & t) {
        json ev = {{"event", "response.created"}, {"data", {{"id", "r1"}}}};
        t.assert_equal("single", std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\n"), format_oai_resp_sse(ev));
        t.assert_equal("array",  std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\nevent: response.created\ndata: {\"id\":\"r1\"}\n\n"),
                format_oai_resp_sse(json::array({ev, ev})));
    });

    t.test("anthropic", [](testing & t) {
        json ev = {{"event", "message_start"}, {"data", {{"type", "message_start"}}}};
        t.assert_equal("with event", std::string("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"), format_anthropic_sse(ev));
        t.assert_equal("data only",  std::string("data: {\"type\":\"ping\"}\n\n"), format_anthropic_sse(json{{"type", "ping"}}));
    });
}

static void test_json_helpers(testing & t) {
    t.test("json_is_array_of_numbers", [](testing & t) {
        t.assert_true("ints",         json_is_array_of_numbers(json::array({1, 2, 3})));
        t.assert_true("empty array",  json_is_array_of_numbers(json::array()));
        t.assert_true("float",        !json_is_array_of_numbers(json::array({1, 2.5})));
        t.assert_true("string",       !json_is_array_of_numbers(json::array({1, "a"})));
        t.assert_true("not an array", !json_is_array_of_numbers(json(1)));
    });

    t.test("json_is_array_of_mixed_numbers_strings", [](testing & t) {
        t.assert_true("mixed",        json_is_array_of_mixed_numbers_strings(json::array({"a", 1})));
        t.assert_true("numbers only", !json_is_array_of_mixed_numbers_strings(json::array({1, 2})));
        t.assert_true("strings only", !json_is_array_of_mixed_numbers_strings(json::array({"a", "b"})));
        t.assert_true("empty",        !json_is_array_of_mixed_numbers_strings(json::array()));
    });

    t.test("json_is_array_and_contains_numbers", [](testing & t) {
        t.assert_true("contains",     json_is_array_and_contains_numbers(json::array({"a", 1})));
        t.assert_true("strings only", !json_is_array_and_contains_numbers(json::array({"a"})));
        t.assert_true("not an array", !json_is_array_and_contains_numbers(json(1)));
    });

    t.test("json_get_nested_values", [](testing & t) {
        json js = {{"a", {{"b", {{"c", 1}}}}}, {"x", 2}};
        json res = json_get_nested_values({"a/b/c", "x", "a/b", "a/missing", "x/y"}, js);
        t.assert_equal("nested",  1, res.at("a/b/c").get<int>());
        t.assert_equal("top",     2, res.at("x").get<int>());
        t.assert_true("object",   res.at("a/b") == json{{"c", 1}});
        t.assert_true("missing",  !res.contains("a/missing"));
        t.assert_true("not obj",  !res.contains("x/y"));
        t.assert_equal("count", (size_t) 3, res.size());
    });
}

//
// server_prompt
//

static void test_server_prompt_reuse(testing & t) {
    // 110 text tokens, the position of a token is its index
    auto make_prompt = [](std::vector<std::array<llama_pos, 2>> checkpoints) {
        llama_tokens toks(110);
        for (size_t i = 0; i < toks.size(); i++) {
            toks[i] = 100 + (llama_token) i;
        }

        server_prompt res;
        res.tokens = server_tokens(toks, false);
        for (const auto & range : checkpoints) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->pos_min  = range[0];
            ckpt->pos_max  = range[1];
            ckpt->n_tokens = range[1] + 1;
            res.checkpoints.push_back(std::move(ckpt));
        }
        return res;
    };

    t.test("recurrent", [&](testing & t) {
        // a recurrent state holds one position: the live state is at 109, n_swa is 0
        const auto prompt = make_prompt({{95, 95}, {99, 99}, {105, 105}});
        const llama_pos pos_min = 109;

        auto res = prompt.get_reuse(110, true, 0, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        res = prompt.get_reuse(110, false, 0, pos_min);
        t.assert_true("same prompt, last checkpoint", res.ckpt && res.ckpt->pos_max == 105);
        t.assert_equal("same prompt, n_past", 106, res.n_past);
        t.assert_equal("same prompt, pos_next", 106, res.pos_next);

        // the closest checkpoint before the new tokens is used, the one after them is not
        res = prompt.get_reuse(104, true, 0, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt && res.ckpt->pos_max == 99);
        t.assert_equal("cut at 104, n_past", 100, res.n_past);
        t.assert_equal("cut at 104, pos_next", 100, res.pos_next);

        // the state at 99 already holds the token at 99, it cannot be used to process it again
        res = prompt.get_reuse(99, true, 0, pos_min);
        t.assert_true("cut at 99, checkpoint", res.ckpt && res.ckpt->pos_max == 95);
        t.assert_equal("cut at 99, n_past", 96, res.n_past);

        res = prompt.get_reuse(50, true, 0, pos_min);
        t.assert_true("cut at 50, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 50, n_past", 0, res.n_past);
        t.assert_equal("cut at 50, pos_next", 0, res.pos_next);
    });

    t.test("swa", [&](testing & t) {
        // n_swa is 8: the live state starts at 102, the checkpoint holds the positions 92 to 99
        const auto prompt = make_prompt({{92, 99}});
        const llama_pos pos_min = 102;

        auto res = prompt.get_reuse(110, true, 8, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        // the token at 104 needs the positions 97 to 103, the live state starts too late for a cut at 104
        res = prompt.get_reuse(104, true, 8, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt != nullptr);
        t.assert_equal("cut at 104, n_past", 99, res.n_past);
        t.assert_equal("cut at 104, pos_next", 99, res.pos_next);

        res = prompt.get_reuse(95, true, 8, pos_min);
        t.assert_true("cut at 95, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 95, n_past", 0, res.n_past);
    });

    t.test("swa, prompt shorter than n_swa", [&](testing & t) {
        // n_swa is 128: nothing was evicted, the live state starts at 0
        const auto prompt = make_prompt({{0, 50}});
        const llama_pos pos_min = 0;

        auto res = prompt.get_reuse(110, false, 128, pos_min);
        t.assert_true("same prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("same prompt, n_past", 110, res.n_past);

        res = prompt.get_reuse(104, true, 128, pos_min);
        t.assert_true("cut at 104, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 104, n_past", 104, res.n_past);
    });
}

static void test_lora_helpers(testing & t) {
    // only pointer identity is used, never dereferenced
    auto * p0 = reinterpret_cast<llama_adapter_lora *>(0x10);
    auto * p1 = reinterpret_cast<llama_adapter_lora *>(0x20);

    auto make = [](llama_adapter_lora * ptr, float scale) {
        common_adapter_lora_info info;
        info.scale = scale;
        info.ptr   = ptr;
        return info;
    };

    t.test("parse_lora_request", [](testing & t) {
        auto res = parse_lora_request(json::array({
            json{{"id", 0}, {"scale", 0.5}},
            json{{"id", 2}, {"scale", 1.0}},
            json{{"id", 0}, {"scale", 0.25}}, // last one wins
        }));
        t.assert_equal("count", (size_t) 2, res.size());
        t.assert_equal("id 0", 0.25f, res.at(0));
        t.assert_equal("id 2", 1.0f,  res.at(2));

        auto defaults = parse_lora_request(json::array({json::object()}));
        t.assert_equal("default id/scale", 0.0f, defaults.at(-1));
    });

    t.test("are_lora_equal", [&](testing & t) {
        t.assert_true("both empty",   are_lora_equal({}, {}));
        t.assert_true("same",         are_lora_equal({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("diff scale",   !are_lora_equal({make(p0, 1.0f)}, {make(p0, 0.5f)}));
        t.assert_true("diff ptr",     !are_lora_equal({make(p0, 1.0f)}, {make(p1, 1.0f)}));
        t.assert_true("diff size",    !are_lora_equal({make(p0, 1.0f)}, {}));
    });

    t.test("lora_should_clear_cache", [&](testing & t) {
        // the adapter pointer is only read when the configs differ
        t.assert_true("both empty", !lora_should_clear_cache({}, {}));
        t.assert_true("same",       !lora_should_clear_cache({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("to no lora", lora_should_clear_cache({make(p0, 0.0f)}, {}));
    });

    t.test("lora_get_enabled_ids", [&](testing & t) {
        auto ids = lora_get_enabled_ids({make(p0, 0.0f), make(p1, 0.5f), make(p0, -1.0f), make(p1, 2.0f)});
        t.assert_true("ids", ids == std::vector<size_t>({1, 2, 3})); // fork (modelai): a negative scale is applied too
    });
}

//
// server_pipe
//

static void test_server_pipe(testing & t) {
    auto stop_now = []() { return true; };

    t.test("drain then eof", [](testing & t) {
        server_pipe<int> p;
        t.assert_true("write 1", p.write(1));
        t.assert_true("write 2", p.write(2));
        p.close_write();

        int v = 0;
        t.assert_true("read 1", p.read(v, nullptr) && v == 1);
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("broken pipe", [](testing & t) {
        server_pipe<int> p;
        p.close_read();
        t.assert_true("write fails", !p.write(1));
    });

    t.test("max_size drops oldest", [](testing & t) {
        server_pipe<int> p;
        p.max_size = 2;
        p.write(1);
        p.write(2);
        p.write(3);
        p.close_write();

        int v = 0;
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("read 3", p.read(v, nullptr) && v == 3);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("queued data wins over should_stop", [&](testing & t) {
        server_pipe<int> p;
        p.write(1);
        int v = 0;
        t.assert_true("read", p.read(v, stop_now) && v == 1);
    });

    t.test("should_stop closes the pipe", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now));
        t.assert_true("write fails", !p.write(1));
    });

    t.test("should_stop as deadline keeps the pipe open", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now, /* close_on_stop */ false));
        t.assert_true("write ok", p.write(1));
        t.assert_true("read again", p.read(v, nullptr) && v == 1);
    });

    t.test("cross thread", [](testing & t) {
        constexpr int n = 1000;
        server_pipe<int> p;
        std::thread producer([&]() {
            for (int i = 0; i < n; i++) {
                int x = i;
                p.write(std::move(x));
            }
            p.close_write();
        });

        int v = 0;
        int count = 0;
        bool in_order = true;
        while (p.read(v, nullptr)) {
            in_order &= v == count;
            count++;
        }
        producer.join();

        t.assert_equal("count", n, count);
        t.assert_true("in order", in_order);
    });
}

//
// server_response
//

static void test_server_response_terminate(testing & t) {
    auto is_unavailable = [](const server_task_result_ptr & res) {
        const auto * err = dynamic_cast<const server_task_result_error *>(res.get());
        return err != nullptr && err->err_type == ERROR_TYPE_UNAVAILABLE;
    };
    auto post_completion = [](server_response_reader & rd) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = rd.get_new_id();
        rd.post_task(std::move(task));
    };
    auto stop_now = []() { return true; };

    server_queue    queue_tasks;
    server_response queue_results;

    // task loop is not running, so no result will ever be sent
    server_response_reader rd(queue_tasks, queue_results, 1);
    post_completion(rd);
    queue_results.terminate();
    t.assert_true("waiting reader gets an error", is_unavailable(rd.next(stop_now)));

    server_response_reader rd_late(queue_tasks, queue_results, 1);
    post_completion(rd_late);
    t.assert_true("reader added later gets an error", is_unavailable(rd_late.next(stop_now)));
}

static void test_server_queue_deferred_order(testing & t) {
    server_queue queue;

    std::vector<int> order;
    int n_updates = 0;

    queue.on_new_task([&](server_task && task, bool) {
        if (n_updates < 2) {
            queue.defer(std::move(task));
        } else {
            order.push_back(task.id);
        }
        return true;
    });

    queue.on_update_slots([&]() {
        n_updates++;
        if (n_updates <= 2) {
            queue.pop_deferred_tasks(0);
            queue.pop_deferred_tasks(1);
        } else {
            queue.terminate();
        }
    });

    for (int id = 0; id < 5; id++) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id      = id;
        task.id_slot = id == 3 ? 0 : -1;
        queue.post(std::move(task));
    }

    queue.start_loop();

    t.assert_true("the task of the released slot first, the others in order", order == std::vector<int>({ 3, 0, 1, 2, 4 }));
}

// fork (modelai): one slot, and always a younger task that asks for it
static void test_server_queue_deferred_limit(testing & t) {
    for (const int id_slot : { -1, 7 }) {
        server_queue queue;

        std::vector<int> order;
        bool is_free = false;

        queue.on_new_task([&](server_task && task, bool) {
            if (is_free) {
                is_free = false;
                order.push_back(task.id);
            } else {
                queue.defer(std::move(task));
            }
            return true;
        });

        queue.on_update_slots([&]() {
            if (order.size() == 8) {
                queue.terminate();
                return;
            }
            is_free = true;
            queue.pop_deferred_tasks(0);
        });

        for (int id = 0; id < 8; id++) {
            server_task task(SERVER_TASK_TYPE_COMPLETION);
            task.id      = id;
            task.id_slot = id == 1 ? id_slot : 0;
            queue.post(std::move(task));
        }

        queue.start_loop();

        // task 0 is older and asks for the slot too
        t.assert_true("a task that waits is passed a limited number of times", order == std::vector<int>({ 0, 2, 3, 4, 5, 1, 6, 7 }));
    }
}

//
// server_decision_escape_special_tokens
//

// "<|name|>" with U+00A6 in place of "|"
static std::string escaped(const std::string & name) {
    return "<\xC2\xA6" + name + "\xC2\xA6>";
}

static void test_decision_escape(testing & t) {
    t.test("cases", [](testing & t) {
        const std::vector<std::pair<std::string, std::string>> cases = {
            { "",                 ""                               },
            { "no tokens",        "no tokens"                      },
            { "<|im_start|>user", escaped("im_start") + "user"     },
            { "<|a_1|><|B|>",     escaped("a_1") + escaped("B")    },
            { "<|<|a|>",          "<|" + escaped("a")              },
            { "<|a|>|>",          escaped("a") + "|>"              },
            { "<||>",             "<||>"                           },
            { "<|a b|>",          "<|a b|>"                        },
            { "<|a|b|>",          "<|a|b|>"                        },
            { "<|caf\xC3\xA9|>",  "<|caf\xC3\xA9|>"                },
            { "<|abc",            "<|abc"                          },
        };
        for (const auto & [text, expected] : cases) {
            t.assert_equal(text, expected, server_decision_escape_special_tokens(text));
        }
    });

    // every string of up to 6 chars from "<|>a-" gives the text of the regex
    t.test("same as std::regex", [](testing & t) {
        static const std::regex re_special("<\\|([A-Za-z0-9_]+)\\|>");
        const std::string chars = "<|>a-";
        size_t n_strings = 0;
        size_t n_diff    = 0;
        for (size_t len = 0; len <= 6; len++) {
            size_t n = 1;
            for (size_t k = 0; k < len; k++) {
                n *= chars.size();
            }
            for (size_t idx = 0; idx < n; idx++) {
                std::string text;
                for (size_t k = 0, v = idx; k < len; k++, v /= chars.size()) {
                    text += chars[v % chars.size()];
                }
                if (server_decision_escape_special_tokens(text) != std::regex_replace(text, re_special, "<\xC2\xA6$1\xC2\xA6>")) {
                    n_diff++;
                }
                n_strings++;
            }
        }
        t.assert_equal("strings that differ, of " + std::to_string(n_strings), (size_t) 0, n_diff);
    });

    // std::regex overflowed the stack on these
    t.test("long input", [](testing & t) {
        const std::string name(1000000, 'a');
        t.assert_true("not closed", server_decision_escape_special_tokens("<|" + name) == "<|" + name);
        t.assert_true("closed", server_decision_escape_special_tokens("<|" + name + "|>") == escaped(name));
    });
}

static void test_rerank_template(testing & t) {
    struct test_case {
        const char * name;
        std::string tmpl;
        std::string query;
        std::string doc;
        std::string expected;
    };
    const test_case cases[] = {
        {"plain inputs", "Q: {query}\nD: {document}", "query", "doc", "Q: query\nD: doc"},
        {"document placeholder in query", "Q: {query}\nD: {document}", "Explain {document}.", "doc", "Q: Explain {document}.\nD: doc"},
        {"query placeholder in query", "{query}|{document}", "{query}", "doc", "{query}|doc"},
        {"placeholders in both inputs", "{query}|{document}", "{query} {document}", "{query} {document}", "{query} {document}|{query} {document}"},
        {"repeated placeholders", "{query}|{document}|{query}|{document}", "{document}", "doc", "{document}|doc|{document}|doc"},
        {"adjacent reversed placeholders", "{document}{query}", "query", "doc", "docquery"},
        {"query only", "{query}", "{document}", "doc", "{document}"},
        {"document only", "{document}", "query", "{query}", "{query}"},
        {"no placeholders", "fixed", "{document}", "{query}", "fixed"},
        {"unknown and incomplete placeholders", "{unknown}|{query}|{document}|{query", "query", "doc", "{unknown}|query|doc|{query"},
        {"nested braces", "{{query}}|{{document}}", "query", "doc", "{query}|{doc}"},
        {"placeholder formed at boundary", "{query}ument}", "{doc", "doc", "{document}"},
        {"empty inputs", "Q: {query}\nD: {document}", "", "", "Q: \nD: "},
        {"empty template", "", "query", "doc", ""},
    };
    for (const auto & test : cases) {
        t.assert_equal(test.name, test.expected, format_rerank_template(test.tmpl, test.query, test.doc));
    }
}

//
// server_decision_context::format_answer, 2 class scores (minicpm-ocr-jev)
//

static void test_decision_class_scores(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    const server_decision_question choice = {"q", SERVER_DECISION_QUESTION_CHOICE, json(), {{"0", json()}, {"1", json()}}};
    const server_decision_question noul   = {"q", SERVER_DECISION_QUESTION_NOUL,   json(), {{"false", json()}, {"true", json()}}};

    const std::vector<std::pair<float, float>> cases = {
        {0.0f, 0.0f}, {-1.5f, 2.25f}, {3.0f, -0.5f}, {80.0f, -80.0f}, {1000.0f, 1001.0f},
    };
    for (const auto & [z0, z1] : cases) {
        const double p1  = 1.0 / (1.0 + std::exp((double) z0 - (double) z1));
        const json   a   = ctx.format_answer(choice, {{z0, z1}});
        const double ap0 = a.at("probabilities").at("0").get<double>();
        const double ap1 = a.at("probabilities").at("1").get<double>();
        t.assert_true("p1", std::fabs(ap1 - p1) <= 1e-6);
        t.assert_true("sum", std::fabs(ap0 + ap1 - 1.0) <= 1e-9);
        // a tie picks the first class
        t.assert_equal("choice", std::string(z1 > z0 ? "1" : "0"), a.at("choice").get<std::string>());
        t.assert_true("confidence", std::fabs(a.at("confidence").get<double>() - (2.0 * std::max(ap0, ap1) - 1.0)) <= 1e-9);

        const json n = ctx.format_answer(noul, {{z0, z1}});
        t.assert_true("noul is p1", n.at("noul").get<double>() == ap1);
    }

    for (const float bad : {std::nanf(""), INFINITY}) {
        bool thrown = false;
        try {
            ctx.format_answer(choice, {{bad, 0.0f}});
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("nan or +inf", thrown);
    }
}

//
// server_decision_context::parse_questions / parse_state, the request checks of minicpm-ocr-jev
//

static void test_decision_ocr_jev_validation(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    // only base64-decoded, the image itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";

    const json choice = {
        {"type",     "choice"},
        {"criteria", json{{"0", nullptr}, {"1", nullptr}}},
    };
    const auto questions_of = [](const json & question) {
        return json{{"state", "some OCR text"}, {"questions", json{{"q", question}}}};
    };
    const auto files_of = [&](size_t n) {
        json files = json::array();
        for (size_t i = 0; i < n; i++) {
            files.push_back(image);
        }
        return json{{"state", "some OCR text"}, {"files", files}};
    };

    const auto reject_questions = [&](const char * name, const json & body, const std::string & expected) {
        std::string error;
        try {
            ctx.parse_questions(body, false);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };
    const auto reject_state = [&](const char * name, const json & body, const std::string & expected) {
        std::vector<raw_buffer> files;
        std::string error;
        try {
            ctx.parse_state(body, files);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };

    reject_state("state is text", {{"state", 42}}, "\"state\" must be the OCR text");

    // one fixed question, no instructions
    reject_questions("one question", {{"state", "x"}, {"questions", json{{"a", choice}, {"b", choice}}}},
        "answers exactly one question");
    reject_questions("no instructions",
        questions_of(json{{"type", "choice"}, {"instructions", "judge it"}, {"criteria", json{{"0", nullptr}, {"1", nullptr}}}}),
        "\"instructions\" is not used by this model");

    // the classes are fixed, so are the criteria
    reject_questions("criteria are the classes",
        questions_of(json{{"type", "choice"}, {"criteria", json{{"yes", nullptr}, {"no", nullptr}}}}),
        "\"criteria\" must be {\"0\": null, \"1\": null}");
    reject_questions("noul without criteria",
        questions_of(json{{"type", "noul"}, {"criteria", json{{"false", "no"}, {"true", "yes"}}}}),
        "\"criteria\" is not supported for a noul question");
    reject_questions("choice or noul only",
        questions_of(json{{"type", "score"}, {"criteria", json::array({"low", "high"})}}),
        "only choice and noul questions are supported");

    // the prompt has the original image, then the one rendered from the OCR text
    reject_state("two images", files_of(1), "this model needs exactly 2 images");
    reject_state("two images, three given", files_of(3), "this model needs exactly 2 images");
}

// server_decision_context::parse_state: "images" and "audio" are aliases of "files"
//

static void test_decision_media_fields(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_CLEF_OMNI;

    // only base64-decoded, the media itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";
    const std::string audio = "data:audio/wav;base64,AQID";

    std::vector<raw_buffer> files;
    ctx.parse_state({{"state", "x"}, {"audio", json::array({audio})}}, files);
    t.assert_equal("audio is read", (size_t) 1, files.size());
    t.assert_true("audio content", files[0] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"files", json::array({image})}, {"images", json::array({image})}, {"audio", json::array({audio})}}, files);
    t.assert_equal("all fields are read", (size_t) 3, files.size());
    t.assert_true("audio after files and images", files[2] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"audio", nullptr}}, files);
    t.assert_true("null audio", files.empty());

    std::string error;
    try {
        ctx.parse_state({{"state", "x"}, {"audio", audio}}, files);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("audio must be an array: " + error, error.find("\"audio\" must be an array") != std::string::npos);
}

// server_decision_context::parse_questions / split_sets of lfm3-d1
//

static void test_decision_d1_number_range(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_LFM3_D1;

    const auto parse = [&](const json & range, const json & step) {
        json question = {{"type", "number"}, {"instructions", "How many?"}, {"range", range}};
        if (!step.is_null()) {
            question["step"] = step;
        }
        return ctx.parse_questions({{"state", "x"}, {"questions", json{{"q", question}}}}, false).at(0).n_values;
    };
    t.assert_equal("one value per step", (size_t) 21, parse(json::array({0, 20}), 1));
    t.assert_equal("no step", (size_t) 128, parse(json::array({0, 20}), nullptr));
    // more steps than a size_t can hold
    t.assert_equal("1e20 steps", (size_t) 128, parse(json::array({0, 1e20}), 1));
    t.assert_equal("1e300 steps", (size_t) 128, parse(json::array({0, 1e300}), 1));

    const auto rejects = [&](const char * name, const json & range, const json & step) {
        bool thrown = false;
        try {
            parse(range, step);
        } catch (const std::invalid_argument &) {
            thrown = true;
        }
        t.assert_true(name, thrown);
    };
    rejects("the width of the range overflows", json::array({-1.7e308, 1.7e308}), nullptr);
    rejects("no step fits in the range", json::array({0, 1e-300}), 1e300);
}

static void test_decision_d1_split_sets(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_LFM3_D1;

    const std::vector<server_decision_question> questions(5);
    const std::vector<size_t> n_tokens = { 100, 50, 50, 50, 200, 50 }; // the state, then each question
    const auto split = [&](size_t n_ubatch, size_t set_size = 0) {
        server_decision_params params;
        params.set_size = set_size;
        return ctx.split_sets(questions, params, n_tokens, n_ubatch);
    };
    using ends = std::vector<size_t>;
    t.assert_true("all in one set",               split(500)    == ends({ 5 }));
    t.assert_true("largest size that fits",       split(499)    == ends({ 4, 5 }));
    t.assert_true("every set must fit",           split(350)    == ends({ 3, 5 }));
    t.assert_true("a question too large alone",   split(250)    == ends({ 1, 2, 3, 4, 5 }));
    t.assert_true("set_size of the request kept", split(250, 5) == ends({ 5 }));

    std::vector<server_task> tasks(2);
    tasks[0].decision.attn_scope = { 0, 0, 0, 1, 1, 2 };
    tasks[1].decision.attn_scope = { 0, 0, 0, 1, 1, 1 };
    t.assert_true("tokens of the sets", server_decision_set_tokens(tasks) == std::vector<size_t>({ 3, 2, 1, 3 }));
}

// server_decision_context: the recursive functions stop at RECURSIVE_LIMIT
//

static void test_decision_depth(testing & t) {
    const auto prepare = [](size_t depth) {
        server_decision_context ctx;
        ctx.type = COMMON_DECISION_TYPE_H2O_LIGHTNING; // the state goes through decision_py_dump
        std::string error;
        try {
            ctx.prepare_state(json::parse(std::string(depth, '[') + std::string(depth, ']')));
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        return error;
    };
    t.test("state at the limit", [&](testing & t) {
        const std::string error = prepare(128);
        t.assert_true("accepted: " + error, error.empty());
    });
    t.test("deep state", [&](testing & t) {
        const std::string error = prepare(1000);
        t.assert_true("rejected as nested: " + error, error.find("nested more than 128 levels deep") != std::string::npos);
    });
}

//
// server_decision_context: the joint head reads media grouped by kind (images, then audio, then video)
//

static std::vector<uint8_t> make_wav_16khz(size_t n_samples) {
    std::vector<uint8_t> b(44 + 2 * n_samples, 0);
    const auto put32 = [&](size_t o, uint32_t v) { b[o] = v; b[o + 1] = v >> 8; b[o + 2] = v >> 16; b[o + 3] = v >> 24; };
    const auto put16 = [&](size_t o, uint16_t v) { b[o] = v; b[o + 1] = v >> 8; };
    memcpy(b.data(),      "RIFF", 4);
    put32(4,  36 + (uint32_t) (2 * n_samples));
    memcpy(b.data() +  8, "WAVEfmt ", 8);
    put32(16, 16);             // fmt chunk size
    put16(20, 1);              // PCM
    put16(22, 1);              // channels
    put32(24, 16000);          // sample rate
    put32(28, 16000 * 2);      // byte rate
    put16(32, 2);              // block align
    put16(34, 16);             // bits per sample
    memcpy(b.data() + 36, "data", 4);
    put32(40, (uint32_t) (2 * n_samples));
    return b;
}

static void test_decision_media_order(testing & t) {
    const mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();

    const std::vector<uint8_t> png = { // a 1x1 grayscale PNG
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x3a, 0x7e, 0x9b,
        0x55, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x01, 0x48, 0xaf, 0xa4, 0x71, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
        0x42, 0x60, 0x82,
    };
    const raw_buffer image   = png;
    const raw_buffer audio_a = make_wav_16khz(16);
    const raw_buffer audio_b = make_wav_16khz(32);

    // the detector recognizes the buffers, so the test exercises the real grouping
    mtmd_helper_media_meta meta;
    t.assert_true("image detected", mtmd_helper_get_media_meta(image.data(),   image.size(),   opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_IMAGE);
    t.assert_true("audio detected", mtmd_helper_get_media_meta(audio_a.data(), audio_a.size(), opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_AUDIO);

    // images come first even when the request lists audio first
    const std::vector<raw_buffer> grouped = decision_order_media({audio_a, image}, opt);
    t.assert_equal("count", (size_t) 2, grouped.size());
    t.assert_true("image first", grouped[0] == image);
    t.assert_true("audio last",  grouped[1] == audio_a);

    // the order within a kind is kept
    const std::vector<raw_buffer> stable = decision_order_media({audio_b, image, audio_a}, opt);
    t.assert_equal("stable count", (size_t) 3, stable.size());
    t.assert_true("stable image first", stable[0] == image);
    t.assert_true("stable audio order", stable[1] == audio_b && stable[2] == audio_a);

    // a decoder that reads any buffer as a video, the built-in one needs ffmpeg
    static int decoder_state = 0;
    mtmd_helper_video_decoder decoder = {};
    decoder.open = [](void *, const char *, const unsigned char *, size_t, mtmd_helper_video_stream_info * info) -> void * {
        *info = {16, 16, 2.0f, 4, 2.0f, 0, 0};
        return &decoder_state;
    };
    decoder.read_frame = [](void *, unsigned char *, uint32_t, uint32_t) { return false; };
    decoder.close      = [](void *) {};

    mtmd_helper_init_opt opt_video = opt;
    opt_video.video_params.decoder = &decoder;

    const raw_buffer video = {'v', 'i', 'd', 'e', 'o'};
    t.assert_true("video detected", mtmd_helper_get_media_meta(video.data(), video.size(), opt_video, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_VIDEO);

    const std::vector<raw_buffer> with_video = decision_order_media({video, audio_a, image}, opt_video);
    t.assert_true("video last", with_video.size() == 3 && with_video[0] == image && with_video[1] == audio_a && with_video[2] == video);

    // cloudflare-clef-omni
    std::string error;
    try {
        decision_order_media({image, video}, opt_video, false);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("video rejected: " + error, error.find("video input is not supported") != std::string::npos);
    t.assert_equal("no video, nothing rejected", (size_t) 2, decision_order_media({audio_a, image}, opt_video, false).size());
}

// DRY sequence breakers
//

static void test_dry_sequence_breakers(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["dry_sequence_breakers"] = json::array({"ab", "ab", "cd", "ab"});
        const auto params = eval(data);
        const std::vector<std::string> expected = {"ab", "cd"};
        t.assert_true("duplicates removed, order kept", params.sampling.dry_sequence_breakers == expected);
    }

    {
        std::vector<std::string> many;
        for (int i = 0; i <= LLAMA_DRY_MAX_SEQ_BREAKERS; ++i) {
            many.push_back("b" + std::to_string(i));
        }
        json data;
        data["dry_sequence_breakers"] = many;

        bool thrown = false;
        try {
            eval(data);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("more than the cap is rejected", thrown);
    }
}

static void test_stop_strings(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["stop"] = "";
        t.assert_true("empty string is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({""});
        t.assert_true("empty string in array is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({"", "zzz"});
        const std::vector<std::string> expected = {"zzz"};
        t.assert_true("only non-empty strings are kept", eval(data).antiprompt == expected);
    }

    {
        params_base.antiprompt = {"User:"};
        json data;
        data["stop"] = json::array({""});
        const std::vector<std::string> expected = {"User:"};
        t.assert_true("falls back to CLI defaults", eval(data).antiprompt == expected);
    }
}

//
// glob_match
//

static void test_glob_match(testing & t) {
    t.test("patterns", [](testing & t) {
        t.assert_true("literal", glob_match("src/main.cpp", "src/main.cpp"));
        t.assert_true("star", glob_match("src/*.cpp", "src/main.cpp"));
        t.assert_true("star stops at /", !glob_match("*.cpp", "src/main.cpp"));
        t.assert_true("double star", glob_match("**/*.cpp", "a/b/c/main.cpp"));
        t.assert_true("double star at end", glob_match("src/**", "src/a/b"));
        t.assert_true("question mark", glob_match("ma?n.cpp", "main.cpp"));
        t.assert_true("question mark not /", !glob_match("a?b", "a/b"));
        t.assert_true("class", glob_match("[a-c]x", "bx"));
        t.assert_true("negated class", !glob_match("[!a-c]x", "bx"));
        t.assert_true("unclosed class", glob_match("[ab", "[ab"));
        t.assert_true("mismatch", !glob_match("main.cpp", "main.c"));
    });
    t.test("long input", [](testing & t) {
        const std::string path(100000, 'a');
        t.assert_true("long literal", glob_match(path, path));
        t.assert_true("long path", glob_match("**", path));
        t.assert_true("too many wildcards", !glob_match(std::string(1000, '*'), "a"));
    });
}

//
// OpenAI speech API
//

static void test_speech_convert(testing & t) {
    const json base = {{"model", "tts"}, {"input", "Hello"}, {"voice", "alba"}};

    auto with = [&](const char * key, const json & value) {
        json body = base;
        body[key] = value;
        return body;
    };
    auto rejected = [&](const char * key, const json & value) {
        try {
            convert_speech_to_tts(with(key, value));
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };

    // defaults
    json out = convert_speech_to_tts(base);
    t.assert_equal("input kept",        std::string("Hello"), out.at("input").get<std::string>());
    t.assert_equal("voice kept",        std::string("alba"),  out.at("voice").get<std::string>());
    t.assert_equal("default format",    std::string("wav"),   out.at("response_format").get<std::string>());
    t.assert_true ("no stream",         !out.contains("stream"));

    // response_format
    out = convert_speech_to_tts(with("response_format", "wav"));
    t.assert_equal("wav",               std::string("wav"),   out.at("response_format").get<std::string>());
    out = convert_speech_to_tts(with("response_format", "pcm"));
    t.assert_equal("pcm is 16-bit",     std::string("pcm16"), out.at("response_format").get<std::string>());
    for (const char * format : {"mp3", "opus", "aac", "flac", "pcm16"}) {
        t.assert_true(std::string("rejects ") + format, rejected("response_format", format));
    }

    // custom voice
    out = convert_speech_to_tts(with("voice", json{{"id", "voice_1234"}}));
    t.assert_equal("voice object",      std::string("voice_1234"), out.at("voice").get<std::string>());

    // stream_format
    out = convert_speech_to_tts(with("stream_format", "audio"));
    t.assert_true ("audio streams",     out.at("stream").get<bool>());
    t.assert_true ("rejects sse",       rejected("stream_format", "sse"));

    // speed is forwarded, the model decides whether it is supported
    out = convert_speech_to_tts(with("speed", 1.5));
    t.assert_equal("speed forwarded",   1.5, out.at("speed").get<double>());

    // instructions are ignored
    t.assert_true ("instructions",      !rejected("instructions", "whisper"));
}

static void test_anthropic_text_content(testing & t) {
    auto convert = [](const char * role, const json & content) {
        return server_chat_convert_anthropic_to_oai({
            {"messages", json::array({{{"role", role}, {"content", content}}})}
        }).at("messages");
    };
    const json cache_control = {{"type", "ephemeral"}, {"ttl", "1h"}};

    t.test("single_text", [&](testing & t) {
        for (const char * role : {"system", "user", "assistant"}) {
            for (const char * text : {"# Environment\nKeep this prefix unchanged.", ""}) {
                json block = {{"type", "text"}, {"text", text}};
                const json expected = convert(role, text);
                t.assert_equal("plain block", expected.dump(), convert(role, json::array({block})).dump());
                block["cache_control"] = cache_control;
                t.assert_equal("cached block", expected.dump(), convert(role, json::array({block})).dump());
            }
        }
    });

    t.test("system_parameter", [&](testing & t) {
        json body = {{"system", "Environment"}, {"messages", json::array({{{"role", "user"}, {"content", "Hello"}}})}};
        const json expected = server_chat_convert_anthropic_to_oai(body);
        body["system"] = json::array({{{"type", "text"}, {"text", "Environment"}, {"cache_control", cache_control}}});
        t.assert_equal("system block", expected.dump(), server_chat_convert_anthropic_to_oai(body).dump());
    });

    t.test("multipart_text", [&](testing & t) {
        const json expected = json::array({
            {{"type", "text"}, {"text", "First"}},
            {{"type", "text"}, {"text", "Second"}}
        });
        json content = expected;
        content[0]["cache_control"] = cache_control;
        content[1]["cache_control"] = cache_control;
        const json messages = convert("user", content);
        t.assert_equal("parts preserved without metadata", expected.dump(), messages.at(0).at("content").dump());
    });

    t.test("image", [&](testing & t) {
        const json image = {{"type", "image"}, {"source", {{"type", "url"}, {"url", "https://example.com/image.png"}}}};
        const json expected_image = {{"type", "image_url"}, {"image_url", {{"url", "https://example.com/image.png"}}}};
        const json text = {{"type", "text"}, {"text", "Describe this"}};
        json cached_text = text;
        cached_text["cache_control"] = cache_control;
        const json messages = convert("user", json::array({cached_text, image}));
        t.assert_equal("text and image preserved", json::array({text, expected_image}).dump(), messages.at(0).at("content").dump());
        const json image_only = convert("user", json::array({image}));
        t.assert_equal("single image stays an array", json::array({expected_image}).dump(), image_only.at(0).at("content").dump());
    });

    t.test("thinking_and_tool_use", [&](testing & t) {
        const json messages = convert("assistant", json::array({
            {{"type", "thinking"}, {"thinking", "Check the weather"}},
            {{"type", "text"}, {"text", "Looking it up"}, {"cache_control", cache_control}},
            {{"type", "tool_use"}, {"id", "call_1"}, {"name", "weather"}, {"input", {{"city", "Chicago"}}}}
        }));
        const json expected = json::array({{
            {"role", "assistant"},
            {"content", "Looking it up"},
            {"reasoning_content", "Check the weather"},
            {"tool_calls", json::array({{
                {"id", "call_1"}, {"type", "function"},
                {"function", {{"name", "weather"}, {"arguments", "{\"city\":\"Chicago\"}"}}}
            }})}
        }});
        t.assert_equal("one assistant message", expected.size(), messages.size());
        for (const char * field : {"role", "content", "reasoning_content", "tool_calls"}) {
            t.assert_equal(field, expected.at(0).at(field).dump(), messages.at(0).at(field).dump());
        }
    });
}

static void test_pcm_f32_to_s16(testing & t) {
    auto sample = [](const std::string & bytes, size_t i) {
        int16_t v;
        memcpy(&v, bytes.data() + i * sizeof(v), sizeof(v));
        return (int) v;
    };

    const std::vector<float> samples = {0.0f, 1.0f, -1.0f, 0.5f, 2.0f, -2.0f};
    const std::string bytes = pcm_f32_to_s16(samples.data(), samples.size());
    t.assert_equal("size",           (size_t) 12, bytes.size());
    t.assert_equal("zero",           0,      sample(bytes, 0));
    t.assert_equal("max",            32767,  sample(bytes, 1));
    t.assert_equal("min",            -32767, sample(bytes, 2));
    t.assert_equal("rounds",         16384,  sample(bytes, 3));
    t.assert_equal("clamps above",   32767,  sample(bytes, 4));
    t.assert_equal("clamps below",   -32767, sample(bytes, 5));
    t.assert_true ("empty",          pcm_f32_to_s16(nullptr, 0).empty());
}

static void test_responses_tool_output_items(testing & t, stop_type stop, size_t expected_arguments_done) {
    server_task_result_cmpl_final result{};
    result.oaicompat_msg.role              = "assistant";
    result.oaicompat_msg.reasoning_content = "Choose the tools.";
    result.oaicompat_msg.content           = "Checking.";
    const char * clock_args = stop == STOP_TYPE_LIMIT_TOKEN ? "{\"zone\":" : "{}";
    result.oaicompat_msg.tool_calls = {
        {"weather", "{\"city\":\"Paris\"}", "weather_id"},
        {"clock",   clock_args,             "clock_id"},
    };
    result.stop = stop;

    const json events = result.to_json_oaicompat_resp_stream();
    const json & terminal = events.at(events.size() - 1);
    const char * terminal_type = stop == STOP_TYPE_LIMIT_TOKEN ? "response.incomplete" : "response.completed";
    t.assert_true("response ends last", terminal.at("event") == terminal_type);
    const json & output = terminal.at("data").at("response").at("output");

    size_t count = 0;
    size_t arguments_done = 0;
    for (size_t i = 0; i < events.size(); ++i) {
        const auto & event = events[i];
        if (event.at("event") == "response.function_call_arguments.done") {
            ++arguments_done;
        }
        if (event.at("event") != "response.output_item.done") {
            continue;
        }
        const json & data = event.at("data");
        const json & item = data.at("item");
        if (item.at("type") != "function_call") {
            continue;
        }
        const auto & call = result.oaicompat_msg.tool_calls.at(count);
        const size_t index = 2 + count; // Reasoning and text already occupy two output slots.
        // The index is in the whole response, not just the list of tool calls.
        t.assert_equal("index", index, data.at("output_index").get<size_t>());
        // Associate each call with its own item and argument payload, in call order.
        t.assert_true("item id", item.at("id") == "fc_" + call.id);
        t.assert_true("arguments", item.at("arguments") == call.arguments);
        // The event and terminal response must describe the same item at that index.
        t.assert_true("same final item", item == output.at(index));
        const bool call_completed = count < expected_arguments_done;
        t.assert_true("tool item status", item.at("status") == (call_completed ? "completed" : "incomplete"));
        const bool has_arguments_done = i > 0 && events.at(i - 1).at("event") == "response.function_call_arguments.done";
        if (call_completed && t.assert_true("arguments done before item done", has_arguments_done)) {
            const auto & args = events.at(i - 1).at("data");
            t.assert_true("arguments event type", args.at("type") == "response.function_call_arguments.done");
            t.assert_true("arguments item id", args.at("item_id") == item.at("id"));
            t.assert_true("arguments output index", args.at("output_index") == data.at("output_index"));
            t.assert_true("final arguments", args.at("arguments") == call.arguments);
        }
        ++count;
    }
    // A truncated call still has an output item, but no arguments.done event.
    t.assert_equal("one done event per tool call", result.oaicompat_msg.tool_calls.size(), count);
    t.assert_equal("one arguments done per completed call", expected_arguments_done, arguments_done);
}

static void test_responses_truncated_item_status(testing & t) {
    for (const std::string last_type : {"reasoning", "message", "function_call"}) {
        t.test(last_type, [&](testing & t) {
            server_task_result_cmpl_final result{};
            result.stop = STOP_TYPE_LIMIT_TOKEN;
            result.oaicompat_msg.role = "assistant";
            if (last_type == "reasoning" || last_type == "function_call") {
                result.oaicompat_msg.reasoning_content = "Thinking.";
            }
            if (last_type != "reasoning") {
                result.oaicompat_msg.content = "Checking.";
            }
            if (last_type == "function_call") {
                result.oaicompat_msg.tool_calls = {{"clock", "{\"zone\":", "clock_id"}};
            }

            const auto response = result.to_json_oaicompat_resp();
            const auto events = result.to_json_oaicompat_resp_stream();
            const auto & terminal = events.back();
            const auto & output = response.at("output");
            const auto & streamed = terminal.at("data").at("response").at("output");
            const std::vector<std::string> types = last_type == "function_call"
                ? std::vector<std::string>{"reasoning", "message", "function_call"}
                : std::vector<std::string>{last_type};
            t.assert_true("JSON incomplete", response.at("status") == "incomplete");
            t.assert_true("SSE incomplete", terminal.at("event") == "response.incomplete");
            t.assert_equal("JSON item count", types.size(), output.size());
            t.assert_equal("SSE item count", types.size(), streamed.size());
            for (size_t i = 0; i < types.size(); ++i) {
                const char * status = i + 1 == types.size() ? "incomplete" : "completed";
                t.assert_true("JSON item type", output.at(i).at("type") == types[i]);
                t.assert_true("SSE item type", streamed.at(i).at("type") == types[i]);
                t.assert_true("JSON item status", output.at(i).at("status") == status);
                t.assert_true("SSE item status", streamed.at(i).at("status") == status);
            }
        });
    }
}

static void test_responses_time_limit(testing & t) {
    server_task_result_cmpl_final result{};
    result.stop = STOP_TYPE_LIMIT_TIME;

    // Verify the wire mapping without depending on a real-time deadline during generation.
    const auto   response = result.to_json_oaicompat_resp();
    const auto   events   = result.to_json_oaicompat_resp_stream();
    const auto & terminal = events.back();
    const auto & streamed = terminal.at("data").at("response");
    t.assert_true("JSON incomplete", response.at("status") == "incomplete");
    t.assert_true("JSON time limit", response.at("incomplete_details").at("reason") == "time_limit");
    t.assert_true("SSE incomplete event", terminal.at("event") == "response.incomplete");
    t.assert_true("SSE matching status", streamed.at("status") == response.at("status"));
    t.assert_true("SSE matching reason", streamed.at("incomplete_details") == response.at("incomplete_details"));
}

static void test_server_slot_sched_paused(testing & t) {
    server_prompt prompt;
    server_slot_sched sched;

    // slot 0 is idle, slot 1 runs a request, slot 2 runs a request that can be paused
    std::vector<server_slot_info> slots(3);
    for (int i = 0; i < 3; i++) {
        slots[i].id = i;
        slots[i].prompt = &prompt;
        slots[i].is_processing = i > 0;
    }

    server_task task(SERVER_TASK_TYPE_COMPLETION);

    t.test("idle slot", [&](testing & t) {
        t.assert_equal("a new request takes the idle slot", 0, sched.select(slots, task, {}, nullptr).id_slot);
    });

    // a new request would take the cells that the paused request needs to resume
    t.test("paused request", [&](testing & t) {
        slots[2].is_paused = true;
        t.assert_equal("a new request waits", -1, sched.select(slots, task, {}, nullptr).id_slot);

        task.id_slot = 0;
        t.assert_equal("a new request for a given slot waits", -1, sched.select(slots, task, {}, nullptr).id_slot);
        task.id_slot = -1;

        slots[2].is_paused = false;
        t.assert_equal("the request resumed, a new request takes the idle slot", 0, sched.select(slots, task, {}, nullptr).id_slot);
    });
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("server_tokens",                   test_server_tokens);
    t.test("server_slot_sched",               test_server_slot_sched);
    t.test("server_prompt_cache_disk",        test_server_prompt_cache_disk);
    t.test("hash_chat_messages",              test_hash_chat_messages);
    t.test("server_prompt_chat",              test_server_prompt_chat);
    t.test("server_prompt_compaction",        test_server_prompt_compaction);
    t.test("server_prompt_cache_compacted",   test_server_prompt_cache_compacted);
    t.test("server_prompt_cache_disk_compacted", test_server_prompt_cache_disk_compacted);
    t.test("server_prompt_cache_alora",       test_server_prompt_cache_alora);
    t.test("server_prompt_cache_disk_alora",  test_server_prompt_cache_disk_alora);
    t.test("utf8",                            test_utf8);
    t.test("sse",                             test_sse);
    t.test("json_helpers",                    test_json_helpers);
    t.test("lora_helpers",                    test_lora_helpers);
    t.test("server_prompt_reuse",             test_server_prompt_reuse);
    t.test("server_slot_sched_paused",        test_server_slot_sched_paused);
    t.test("server_pipe",                     test_server_pipe);
    t.test("server_response_terminate",       test_server_response_terminate);
    t.test("server_queue_deferred_order",     test_server_queue_deferred_order);
    t.test("server_queue_deferred_limit",     test_server_queue_deferred_limit);
    t.test("decision_escape",                 test_decision_escape);
    t.test("rerank_template",                 test_rerank_template);
    t.test("decision_class_scores",           test_decision_class_scores);
    t.test("decision_ocr_jev_validation",     test_decision_ocr_jev_validation);
    t.test("decision_media_fields",           test_decision_media_fields);
    t.test("decision_d1_number_range",        test_decision_d1_number_range);
    t.test("decision_d1_split_sets",          test_decision_d1_split_sets);
    t.test("decision_depth",                  test_decision_depth);
    t.test("decision_media_order",            test_decision_media_order);
    t.test("glob_match",                      test_glob_match);
    t.test("dry_sequence_breakers",           test_dry_sequence_breakers);
    t.test("stop_strings",                    test_stop_strings);
    t.test("speech_convert",                  test_speech_convert);
    t.test("anthropic_text_content",          test_anthropic_text_content);
    t.test("pcm_f32_to_s16",                  test_pcm_f32_to_s16);
    t.test("responses_tool_output_items",     [](testing & t) { test_responses_tool_output_items(t, STOP_TYPE_EOS, 2); });
    t.test("responses_truncated_tool",        [](testing & t) { test_responses_tool_output_items(t, STOP_TYPE_LIMIT_TOKEN, 1); });
    t.test("responses_truncated_item_status", test_responses_truncated_item_status);
    t.test("responses_time_limit",            test_responses_time_limit);

    return t.summary();
}
