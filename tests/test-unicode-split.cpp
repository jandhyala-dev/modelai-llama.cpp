// fork (modelai): Qwen3.5 pre-tokenization of combining marks (#21919). A long run of them once missed
// the hand-written splitter and overflowed the stack of std::regex.

#include "../src/llama-vocab-regex.h"
#include "../src/llama-vocab.h"
#include "../src/unicode.h"
#include "testing.h"

#include <iostream>
#include <string>
#include <vector>

// the pieces of the text, split the way the tokenizer does it
static std::vector<std::string> split_qwen35(const std::string & text) {
    return llama_vocab_regex_split(text, llama_vocab_get_bpe_pre(LLAMA_VOCAB_PRE_TYPE_QWEN35).regexes, /* byte_encode */ false);
}

// the length of each piece in codepoints, from the regex engine instead of the hand-written splitter
static std::vector<size_t> split_qwen35_slow(const std::string & text) {
    const auto pre  = llama_vocab_get_bpe_pre(LLAMA_VOCAB_PRE_TYPE_QWEN35);
    const auto cpts = unicode_cpts_from_utf8(text);

    std::vector<size_t> sizes = { cpts.size() };
    for (const auto & regex : pre.regexes) {
        sizes = regex.split_slow(cpts, sizes);
    }
    return sizes;
}

static void test_qwen35_combining_marks(testing & t) {
    const std::string text = "Cafe\xCC\x81 12";

    const auto tokens = split_qwen35(text);
    t.assert_equal("token count", 4u, tokens.size());
    if (tokens.size() == 4u) {
        t.assert_equal("combining mark stays attached to the word", std::string("Cafe\xCC\x81"), tokens[0]);
        t.assert_equal("space token", std::string(" "), tokens[1]);
        t.assert_equal("first digit token", std::string("1"), tokens[2]);
        t.assert_equal("second digit token", std::string("2"), tokens[3]);
    }

    t.assert_true("the regex engine gives the same pieces", split_qwen35_slow(text) == std::vector<size_t>({ 5, 1, 1, 1 }));
}

static void test_qwen35_long_combining_mark_run(testing & t) {
    const size_t n_pairs = 4096;

    std::string text;
    text.reserve(3 * n_pairs);
    for (size_t i = 0; i < n_pairs; ++i) {
        text += "a\xCC\x81";
    }

    const auto tokens = split_qwen35(text);
    t.assert_equal("long combining-mark run stays in one token", 1u, tokens.size());
    if (!tokens.empty()) {
        t.assert_equal("token length matches input length", text.size(), tokens[0].size());
    }

    t.assert_true("the regex engine keeps the run in one token too", split_qwen35_slow(text) == std::vector<size_t>({ 2 * n_pairs }));
}

int main(int argc, char ** argv) {
    testing t(std::cout);
    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("qwen35_combining_marks", test_qwen35_combining_marks);
    t.test("qwen35_long_combining_mark_run", test_qwen35_long_combining_mark_run);
    return t.summary();
}
