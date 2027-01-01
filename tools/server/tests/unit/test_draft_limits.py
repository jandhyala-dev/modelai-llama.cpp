"""Drafts (speculative decoding) next to everything that limits them: a small batch, other conversations, a full cache, and
a memory of the draft model that cannot do what the one of the main model does. A draft is only a help: an answer is the
same with and without it, and no request fails because of one."""
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from itertools import takewhile

import pytest
from utils import *

from unit.test_compact_slots import generated_model
from unit.test_systemone import TEST_QUESTIONS, TEST_STATE, assert_answers_close, get_img_url

server = ServerPreset.stories15m_moe()

MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org-dev/tiny-llamas/resolve/main/stories15M-q4_0.gguf"

# The answers are clear: each token is ahead of the second choice by 0.1 or more (log-probability). The rounding in a batch of
# another size is below 0.01. Texts for models with random weights come from clear_answers().
PROMPTS = ["Anna liked to", "A kind lady", "Sue and Tom", "Ben wanted to", "At the zoo", "Once upon a time", "One morning", "The sun was"]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.stories15m_moe()
    server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
    server.spec_type = "draft-simple"
    server.spec_draft_n_max = 16
    server.cache_ram = 0
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    server.stop()
    os.remove(server.log_path)


def n_logged(text: str) -> int:
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        return f.read().count(text)


def logged(text: str, seconds: float = 10) -> bool:
    """The server writes its log in a thread of its own, so a line can come after the answer."""
    deadline = time.time() + seconds
    while True:
        if n_logged(text) > 0:
            return True
        if time.time() > deadline:
            return False
        time.sleep(0.02)


def steps(**patterns: str) -> list[dict[str, set[int]]]:
    """Stops the server and reads its log: for each step, which is a batch, the slots with a line that has one of these texts. This
    is the order of the server, it does not depend on the speed of this client."""
    server.stop()
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        parts = f.read().split("posting NEXT_RESPONSE")
    return [{name: {int(id) for id in re.findall(rf" id +(\d+) \| .*{text}", part)} for name, text in patterns.items()} for part in parts]


def use_generated_models(model: str, draft: str | None):
    """Random weights and 128 tokens in the vocabulary."""
    server.model_hf_repo = server.model_hf_file = None
    server.model_file = generated_model(f"{model}.gguf")
    server.model_draft = generated_model(f"{draft}.gguf") if draft else None


def start():
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200 and res.body["total_slots"] == server.n_slots


def complete(prompt, **kwargs) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": 32, "temperature": 0.0, "ignore_eos": True, "return_tokens": True, **kwargs})
    assert res.status_code == 200, res.body
    return res.body


def complete_all(prompts: list, **kwargs) -> list[dict]:
    """One request for each prompt, all at the same time."""
    return parallel_function_calls([(lambda prompt: complete(prompt, **kwargs), (prompt,)) for prompt in prompts])


def without_drafts(prompts: list, **kwargs) -> list[list[int]]:
    """The answers of a server with one slot and a large batch."""
    draft, server.model_draft = server.model_draft, None
    spec_type, server.spec_type = server.spec_type, None
    start()
    tokens = [complete(prompt, **kwargs)["tokens"] for prompt in prompts]
    server.stop()
    server.model_draft, server.spec_type = draft, spec_type
    return tokens


def is_clear(token: dict) -> bool:
    """A model with random weights can think that two tokens are equally good, and then the rounding decides. It changes the
    log-probabilities of such a model by up to 0.0003."""
    first, second = token["top_logprobs"][:2]
    return first["logprob"] - second["logprob"] > 0.002


def clear_answers(n: int, get_prompt, n_predict: int) -> tuple[list[list[int]], list[list[int]]]:
    """Prompts with answers in which every token is clear, and these answers."""
    draft, server.model_draft = server.model_draft, None
    spec_type, server.spec_type = server.spec_type, None
    start()
    prompts, answers = [], []
    for i in range(200):
        res = complete(get_prompt(i), n_predict=n_predict, n_probs=2)
        if all(is_clear(token) for token in res["completion_probabilities"]):
            prompts.append(get_prompt(i))
            answers.append(res["tokens"])
            if len(prompts) == n:
                break
    server.stop()
    server.model_draft, server.spec_type = draft, spec_type
    assert len(prompts) == n
    return prompts, answers


@pytest.mark.parametrize("drafts", [True, False])
@pytest.mark.parametrize("n_slots,n_batch", [(1, 9), (4, 33), (8, 9), (8, 5), (2, 1)])
def test_small_batch(n_slots: int, n_batch: int, drafts: bool):
    """A batch has to hold a token of each conversation, the drafts share what is left. With fewer tokens than
    conversations it holds the tokens of all of them, and no draft."""
    prompts = PROMPTS[:n_slots]
    expected = without_drafts(prompts)
    if not drafts:
        server.model_draft = server.spec_type = None
    server.n_slots, server.n_ctx = n_slots, 256 * n_slots
    server.n_batch = server.n_ubatch = n_batch
    start()
    answers = complete_all(prompts)
    assert [answer["tokens"] for answer in answers] == expected
    if drafts and n_batch > n_slots:
        assert sum(answer["timings"].get("draft_n", 0) for answer in answers) > 0


@pytest.mark.parametrize("n_batch", [1, 2, 5, 17])
def test_small_batch_mtp(n_batch: int):
    """A recurrent state can go back by some tokens if they were in one ubatch. A draft that is longer needs a checkpoint."""
    global server
    log_path, server = server.log_path, ServerPreset.small_test()
    server.log_path = log_path
    prompt = "<|im_start|>user\nCount to ten.<|im_end|>\n<|im_start|>assistant\n"
    expected = without_drafts([prompt])[0]
    server.spec_type = "draft-mtp"
    server.spec_draft_n_max = 16
    server.n_batch = server.n_ubatch = n_batch
    server.n_slots, server.n_ctx = 1, 512
    start()
    answer = complete(prompt)
    assert answer["tokens"] == expected
    assert (answer["timings"].get("draft_n", 0) > 0) == (n_batch > 1)


def test_many_slots_sample_in_the_backend():
    """N-gram drafts have up to 64 tokens, and the graph has a sampler for each of them in each slot: 32 * 65. Between their results
    lie 346 gaps, and the planner of the memory had room for 256."""
    expected = without_drafts(PROMPTS)
    server.model_draft = None
    server.spec_type = "ngram-mod"
    server.backend_sampling = True
    server.temperature = 0.8  # the graph has the samplers of the server's options, with 0 they are short. The requests have their own
    server.n_slots, server.n_ctx = 32, 32 * 256
    start()
    assert [answer["tokens"] for answer in complete_all(PROMPTS * 4)] == expected * 4


@pytest.mark.parametrize("pooling", ["last", "none"])
def test_backend_sampling_with_a_pooling_type(pooling: str):
    """A server for embeddings writes text too. With drafts, the backend samples more than one token of a conversation."""
    expected = without_drafts(PROMPTS[:1])[0]
    server.pooling = pooling
    server.backend_sampling = True
    start()
    answer = complete(PROMPTS[0])
    assert answer["tokens"] == expected
    assert answer["timings"]["draft_n"] > 0


@pytest.mark.parametrize("model,n_waiting", [("mamba2-dense", 1), ("jamba-dense", 60)])
def test_slot_waits_for_the_next_batch(model: str, n_waiting: int):
    """A recurrent state goes back to the start of a draft that is only right in part, and the right part is decoded
    again. It keeps its length, so a conversation has to wait when the answers of another request start at that moment. It waits for
    one batch: the part that is decoded again goes first, and as long as somebody waits there are no new drafts.
    In another order, one of about 12 waits is longer than that."""
    use_generated_models(model, None)
    server.spec_type = "ngram-mod"
    server.spec_synth_len = 3  # accepts a part of the drafts
    server.n_slots, server.n_ctx = 8, 8 * 256
    server.n_batch = server.n_ubatch = 8
    start()

    def stream(prompt: list[int], n_cmpl: int, n_predict: int):
        res = server.make_stream_request("POST", "/completion", data={
            "prompt": prompt, "n_cmpl": n_cmpl, "n_predict": n_predict, "temperature": 0.0, "ignore_eos": True, "stream": True})
        next(res)  # the answers have their slots
        return res

    for i in range(30):
        # a batch has the answers of one request in the order of their slots, so the long ones get the last two
        first = stream([5, 9, 11], 6, 200)
        long = stream([5 + (7 * j + i) % 13 for j in range(60)], 2, 180)
        first.close()
        done = threading.Event()

        def read_long():
            try:
                assert list(long)[-1]["stop"] is True
            finally:
                done.set()

        def short_answers():
            n = 0
            while not done.is_set():
                complete([5 + n % 90, 9, 11], n_predict=4, n_cmpl=6, cache_prompt=False)
                n += 1

        parallel_function_calls([(read_long, ()), (short_answers, ())])
        if n_logged("waiting for the next one") >= n_waiting:
            break
    waiting = [step["waiting"] for step in steps(waiting="waiting for the next one")]
    assert any(waiting), "no conversation had to wait, the test shows nothing"
    assert not any(a & b for a, b in zip(waiting, waiting[1:])), "a conversation waited for more than one batch"


def test_prompt_next_to_long_drafts():
    """The drafts of an answer can fill every batch. A new request gets its share of them and does not wait for the end: its 100
    tokens need 13 batches with 8 of the 17 places."""
    server.n_slots, server.n_ctx = 2, 2 * 1024
    server.n_batch = server.n_ubatch = 17
    server.spec_draft_n_max = 40
    server.enable_ctx_shift = True  # so the answer has no end
    start()
    stream = server.make_stream_request("POST", "/completion", data={
        "prompt": PROMPTS[0], "id_slot": 0, "n_predict": -1, "temperature": 0.0, "ignore_eos": True, "stream": True})
    next(stream)
    res = server.make_request("POST", "/completion", data={
        "prompt": [10 + i % 50 for i in range(100)], "id_slot": 1, "n_predict": 1}, timeout=60)
    assert res.status_code == 200, res.body
    stream.close()

    log = steps(new="processing task", token="n_gen = 1,")
    start_, end = (next(i for i, step in enumerate(log) if 1 in step[name]) for name in ("new", "token"))
    assert end - start_ <= 14


@pytest.mark.parametrize("draft", ["mamba2-dense", "plamo2-dense", "qwen35-dense"])
def test_recurrent_draft_model(draft: str):
    """The state of the draft model cannot drop the tokens that the main model does not accept."""
    use_generated_models("llama-dense", draft)
    server.n_slots, server.n_ctx = 2, 2 * 256
    prompts, expected = clear_answers(2, lambda k: [5 + (i * (k + 3)) % 110 for i in range(60)], n_predict=32)
    start()
    answers = complete_all(prompts)
    assert [answer["tokens"] for answer in answers] == expected
    assert all(answer["timings"]["draft_n"] > 0 for answer in answers)

    # a later request cuts the end of the text off, the draft model starts anew
    answers = complete_all([prompt[:40] + [7] * 5 for prompt in prompts])
    assert all(answer["timings"]["draft_n"] > 0 for answer in answers)

    # a part of the drafts is accepted
    server.stop()
    server.spec_synth_len = 3
    start()
    answers = complete_all(prompts, n_predict=100)
    assert all(answer["timings"]["draft_n_accepted"] > 0 for answer in answers)
    assert logged("restoring speculative checkpoint")


@pytest.mark.parametrize("draft", ["mamba2-dense", "qwen35-dense"])
def test_context_shift_with_a_draft_model_that_cannot_follow(draft: str):
    """The positions of an M-RoPE model cannot move. The main model goes on and the draft model starts anew."""
    use_generated_models("llama-dense", draft)
    server.n_ctx = 256
    server.enable_ctx_shift = True
    start()
    answer = complete([5 + (i * 7) % 110 for i in range(200)], n_predict=150)
    assert answer["tokens_predicted"] == 150
    assert answer["truncated"] is True
    assert answer["timings"]["draft_n"] > 0


def draft_with_itself(kind: str):
    """A draft model that is the main model: nearly every token is accepted. The kinds of memory: one that can drop any tokens, one that
    needs a checkpoint for that, and one that can go back by a few steps, once."""
    global server
    if kind == "mtp":
        log_path, server = server.log_path, ServerPreset.small_test()
        server.log_path, server.debug = log_path, True
        server.model_draft, server.spec_type, server.spec_draft_n_max = None, "draft-mtp", 3
    elif kind == "recurrent":
        use_generated_models("qwen35-dense", "qwen35-dense")
    else:
        server.model_draft, server.model_draft_hf_repo = None, server.model_hf_repo
    server.cache_ram = 0
    server.n_slots = 1


@contextmanager
def no_drafts():
    names = ("model_draft", "model_draft_hf_repo", "spec_type")
    saved = {name: getattr(server, name) for name in names}
    for name in names:
        setattr(server, name, None)
    yield
    for name, value in saved.items():
        setattr(server, name, value)


@pytest.mark.parametrize("kind", ["cells", "recurrent"])
def test_answer_at_the_end_of_the_context(kind: str):
    """The last draft ends where the context ends. An answer must not stop at its first token."""
    draft_with_itself(kind)
    server.n_ctx, server.n_predict = 256, None
    lengths = range(150, 160)

    def answers() -> tuple[list[int], int]:
        start()
        res = [complete([3 + (i * 7) % 110 for i in range(n)], n_predict=-1) for n in lengths]
        server.stop()
        assert all(answer["truncated"] and answer["tokens_cached"] == 255 for answer in res)
        return [answer["tokens_predicted"] for answer in res], sum(answer["timings"].get("draft_n_accepted", 0) for answer in res)

    with no_drafts():
        expected, _ = answers()
    assert expected == [256 - n for n in lengths]
    found, n_accepted = answers()
    assert found == expected
    assert n_accepted > 500


@pytest.mark.parametrize("compacted", [False, True])
@pytest.mark.parametrize("kind", ["cells", "recurrent", "mtp"])
def test_slot_after_a_stop_inside_a_draft(kind: str, compacted: bool):
    """An answer can end in front of tokens of a draft that are accepted already. They are not part of the conversation. If they stay in
    the slot, the next turn does not go on from there, and the compaction of this slot is for nothing."""
    draft_with_itself(kind)
    server.endpoint_compact = True
    server.n_ctx = 256

    def get_prompt(seed: int) -> list[int]:
        if kind != "mtp":
            return [3 + (i * 7 + seed * (i % 5)) % 110 for i in range(40)]
        text = f"<|im_start|>user\nTell me a long story about {['a cat', 'a dog', 'a red ball', 'two girls'][seed % 4]} in a big house with a garden.<|im_end|>\n"
        return server.make_request("POST", "/tokenize", data={"content": text + "<|im_start|>assistant\n", "parse_special": True}).body["tokens"]

    def find_stops() -> list[tuple[list[int], str]]:
        """places in the answers where a text is the first of its kind. A model with random weights can repeat itself early, and gives
        other answers in every build"""
        start()
        res = []
        for seed in range(20):
            tokens = get_prompt(seed)
            answer = complete(tokens, n_predict=40, n_probs=2)
            content = "".join(token["token"] for token in takewhile(is_clear, answer["completion_probabilities"]))
            assert answer["content"].startswith(content)
            res += [(tokens, content[i:i + 2]) for i in range(4, len(content) - 1) if content.find(content[i:i + 2]) == i][:12 if kind == "mtp" else 4]
            if len(res) >= 12:
                break
        server.stop()
        return res[:12]

    def conversations(stops: list[tuple[list[int], str]]) -> list[dict]:
        start()
        res = []
        for tokens, stop in stops:
            first = complete(tokens, n_predict=40, stop=[stop], cache_prompt=False)
            assert first["stop_type"] == "word"
            if compacted:
                # a hybrid model keeps more: only a part of its layers has cells
                answer = server.make_request("POST", "/compact", data={"id_slot": 0, "method": "select", "ratio": 2.0 if kind == "cells" else 8.0})
                assert answer.status_code == 200 and answer.body["applied"], answer.body
            second = complete(tokens + first["tokens"][:-1] + [9, 30, 77], n_predict=4, n_probs=3)
            # the last token of the answer is not in the slot
            text = len(tokens) + first["tokens_predicted"] - 1
            res.append({"text": text, "kept": first["tokens_cached"], "used": second["timings"]["cache_n"], "probs": second["completion_probabilities"],
                        "accepted": first["timings"].get("draft_n_accepted", 0)})
        server.stop()
        return res

    with no_drafts():
        stops = find_stops()
        assert len(stops) == 12
        expected = conversations(stops)
    found = conversations(stops)
    assert all(a["text"] == a["kept"] == a["used"] for a in expected)
    assert sum(b["accepted"] for b in found) > 10
    # a checkpoint is from the time before the draft
    n_missing = server.spec_draft_n_max + 1 if kind == "recurrent" else 0
    for a, b in zip(expected, found):
        assert b["text"] == a["text"]
        assert a["kept"] - n_missing <= b["kept"] <= a["kept"]
        assert b["used"] == b["kept"]
        if not (compacted and n_missing):  # other tokens are compacted then
            for x, y in zip(a["probs"], b["probs"]):
                assert abs(x["logprob"] - y["logprob"]) < 0.05
                if not is_clear(x):
                    break
                assert x["id"] == y["id"]


@pytest.mark.parametrize("post_sampling", [True, False])
def test_probabilities_with_drafts(post_sampling: bool):
    """Of a whole draft the sampler only has the probabilities of the last token, so a request that asks for them gets none."""
    draft_with_itself("cells")
    name, top = ("prob", "top_probs") if post_sampling else ("logprob", "top_logprobs")

    def answer() -> tuple[list[dict], int]:
        start()
        res = complete(PROMPTS[0], n_probs=4, post_sampling_probs=post_sampling, temperature=0.8, seed=1)
        server.stop()
        return res["completion_probabilities"], res["timings"].get("draft_n", 0)

    with no_drafts():
        expected, _ = answer()
    found, n_draft = answer()
    assert (n_draft == 0) == post_sampling
    assert len(found) == len(expected) == 32
    assert min(token[name] for token in expected) < (0.7 if post_sampling else -0.3), "nothing to compare"
    for a, b in zip(expected, found):
        assert a["id"] == b["id"]
        assert abs(a[name] - b[name]) < 0.02
        assert len(a[top]) == len(b[top]) > 0


def test_full_cache():
    """The answers of a request fill the cache nearly to the end, and it cannot be paused: the last tokens come without drafts."""
    n_ctx, n_cmpl, n_tokens = 256, 2, 40
    prompt = [300 + i for i in range(n_ctx - n_cmpl * n_tokens - 2)]
    server.model_draft, draft = None, server.model_draft
    server.spec_type, spec_type = None, server.spec_type
    start()
    expected = complete(prompt, n_predict=n_tokens)["content"]
    server.stop()

    # nobody says how long the answer gets, so there can be drafts behind its end
    server.model_draft, server.spec_type = draft, spec_type
    server.n_slots, server.n_ctx, server.kv_unified = n_cmpl, n_ctx, True
    start()
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": -1, "stop": [expected[-12:]], "n_cmpl": n_cmpl, "temperature": 0.0, "ignore_eos": True})
    assert res.status_code == 200, res.body
    assert [answer["content"] for answer in res.body] == [expected[:-12]] * n_cmpl
    assert all(answer["timings"]["draft_n"] > 0 for answer in res.body)
    assert logged("the KV cache is full, dropping")


def test_prompt_next_to_dropped_drafts():
    """The cache is full, and the batch that loses its drafts has the end of another prompt behind them."""
    draft, server.model_draft = server.model_draft, None
    spec_type, server.spec_type = server.spec_type, None
    start()
    prompt = server.make_request("POST", "/tokenize", data={"content": "One day, a boy named Tim", "add_special": True}).body["tokens"]
    text = prompt + complete(prompt, n_predict=230)["tokens"]
    expected = complete(PROMPTS[4])["tokens"]
    server.stop()

    server.model_draft, server.spec_type = draft, spec_type
    server.n_slots, server.n_ctx, server.kv_unified = 2, 256, True
    server.n_batch = server.n_ubatch = 64
    start()
    for n in range(200, 228, 2):
        res = server.make_request("POST", "/completion", data={
            "prompt": [PROMPTS[4], text[:n]], "n_predict": 32, "temperature": 0.0, "ignore_eos": True, "return_tokens": True})
        assert res.status_code == 200, res.body
        assert res.body[0]["tokens"] == expected
        assert res.body[1]["tokens"][:8] == text[n:n + 8]
    log = steps(dropped="the KV cache is full, dropping", first="n_gen = 1,")
    assert any(step["first"] and step["dropped"] - step["first"] for step in log), "no prompt ended in such a batch"


def test_full_cache_of_the_draft_model():
    """A recurrent main model needs no cells, so it goes on when the cache of its draft model is full."""
    use_generated_models("mamba2-dense", "llama-dense")
    server.n_slots, server.n_ctx, server.kv_unified = 4, 256, True
    prompts, expected = clear_answers(4, lambda k: [5 + (i * (k + 15)) % 110 for i in range(150)], n_predict=16)
    start()
    answers = complete_all(prompts, n_predict=16)
    assert [answer["tokens"] for answer in answers] == expected
    assert logged("with the draft context, it starts anew")


@pytest.mark.parametrize("spec_type", ["ngram-mod", "draft-simple"])
def test_picture_in_the_batch(spec_type: str):
    """Without causal attention, a picture and the text around it are in one batch. The drafts do not need a draft model."""
    global server
    log_path = server.log_path
    server = ServerPreset.tinydecision("pplx-decider")
    server.override_kv = "qwen35.attention.causal=bool:false"
    server.log_path = log_path

    def decide() -> dict:
        start()
        res = server.make_request("POST", "/v1/systemone", data={
            "state": TEST_STATE, "questions": TEST_QUESTIONS, "images": [get_img_url("IMG_BASE64_URI_0")]})
        assert res.status_code == 200, res.body
        server.stop()
        return res.body["answers"]

    want = decide()
    server.spec_type = spec_type
    if spec_type == "draft-simple":
        server.model_draft_hf_repo = server.model_hf_repo
    answers = decide()
    for name in TEST_QUESTIONS:
        assert_answers_close(answers[name], want[name], 1e-5)
