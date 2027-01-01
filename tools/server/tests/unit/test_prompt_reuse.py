"""The next turn of a chat computes only what is new (fork).

tinygemma3 has a sliding window of 4096 tokens. A chat that is shorter has all of its tokens in the slot, and none of them
may be computed again. Before, the server went back to a checkpoint and computed the last reply again with every turn."""

import base64
import random
import struct
import zlib

import pytest
from unit.test_compact_slots import generated_model
from utils import *

server = ServerPreset.tinygemma3()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinygemma3()
    server.n_ctx = 2048
    server.kv_unified = True
    server.temperature = 0.0
    server.server_slots = True


def make_prompt(seed: int, n: int) -> list[int]:
    return [10 + (i * seed + i // 7) % 200 for i in range(n)]


def make_image(square: bytes = b"\xff\0\0") -> str:
    """64 x 64 pixels, a red square on blue"""
    rows = b"".join(b"\0" + b"".join(square if 16 <= x < 48 and 16 <= y < 48 else b"\0\0\xff" for x in range(64)) for y in range(64))
    chunk = lambda name, data: struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def complete(prompt: list[int], id_slot: int = 0, n_predict: int = 50, **data) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "id_slot": id_slot, "n_predict": n_predict, "ignore_eos": True, "return_tokens": True, "cache_prompt": True, **data,
    })
    assert res.status_code == 200, res.body
    return res.body


@pytest.mark.parametrize("preset", ["tinygemma3", "tinyllama2"])
def test_next_turn_of_a_short_chat(preset: str):
    global server
    if preset != "tinygemma3":
        server = getattr(ServerPreset, preset)()
        server.n_ctx = 2048
        server.kv_unified = True
        server.temperature = 0.0
    server.start()
    prompt, n_cached = make_prompt(3, 300), 0
    for turn in range(3):
        res = complete(prompt)
        assert res["timings"]["cache_n"] == n_cached
        # the same text when everything is computed
        assert complete(prompt, id_slot=1, cache_prompt=False)["tokens"] == res["tokens"]
        # the last token of the reply is not in the slot
        n_cached = len(prompt) + len(res["tokens"]) - 1
        prompt = prompt + res["tokens"] + make_prompt(5 + turn, 20)
    # the same prompt again: one token has to be computed for its logits
    complete(prompt, n_predict=0)
    assert complete(prompt, n_predict=1)["timings"]["cache_n"] == len(prompt) - 1


def test_next_turn_after_a_compaction():
    global server
    server.endpoint_compact = True
    server.start()
    prompt = make_prompt(3, 300)
    prompt += complete(prompt)["tokens"]
    res = server.make_request("POST", "/compact", data={"id_slot": 0, "target_tokens": 60})
    assert res.status_code == 200 and res.body["applied"], res.body
    assert complete(prompt + make_prompt(5, 20))["timings"]["cache_n"] == len(prompt) - 1


def test_next_turn_of_a_chat_with_an_image():
    global server
    server.start()
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": make_image()}}, {"type": "text", "text": "What is this?"}]}]

    def chat() -> dict:
        res = server.make_request("POST", "/v1/chat/completions", data={"messages": messages, "id_slot": 0, "max_tokens": 8, "cache_prompt": True})
        assert res.status_code == 200, res.body
        return res.body

    first = chat()
    n_first = first["timings"]["prompt_n"]
    messages += [{"role": "assistant", "content": "A red square."}, {"role": "user", "content": "And the color around it?"}]
    second = chat()
    assert first["timings"]["cache_n"] == 0
    # the first prompt with its image is the start of the second one
    assert n_first > 256
    assert second["timings"]["cache_n"] >= n_first


@pytest.mark.parametrize("model", ["mamba2-dense", "jamba-dense", "nemotron_h-dense"])
def test_removed_text_does_not_come_back(model: str):
    """A recurrent state has read the text that n_cache_reuse takes out of the middle of a prompt, so it cannot be used.
    Upstream's test_completion_cache_reuse covers a hybrid model, this one also a model without any attention."""
    global server
    server = ServerPreset.tinyllama2()
    server.model_hf_repo = server.model_hf_file = None
    server.model_file = generated_model(f"{model}.gguf")
    server.n_ctx = 256
    server.n_slots = 1
    server.n_batch = server.n_ubatch = 64  # makes a checkpoint of the first prompt behind the text that is removed
    server.cache_ram = 0  # else the state of the first run comes back
    server.temperature = 0.0
    server.start()
    start, removed, rest = ([5 + (i * k) % 120 for i in range(n)] for n, k in ((20, 3), (24, 7), (80, 11)))
    expected = complete(start + rest, n_predict=4, n_probs=5, cache_prompt=False)
    complete(start + removed + rest, n_predict=1)
    actual = complete(start + rest, n_predict=4, n_probs=5, n_cache_reuse=8)
    assert actual["timings"]["cache_n"] <= len(start)
    assert actual["completion_probabilities"] == expected["completion_probabilities"]


@pytest.mark.parametrize("n_same,moved,n_cached", [
    (60,  slice(70,  292), 0),
    (270, slice(285, 301), 0),
    (280, slice(290, 306), 279), # this checkpoint is not behind the new place, its last token is computed again
])
def test_checkpoint_of_a_text_that_moved(n_same: int, moved: slice, n_cached: int):
    """With cache reuse, a part of the old text moves to its new place. A checkpoint that was made behind that place holds the tokens
    that were there before: the model would read them in its sliding window."""
    global server
    server.n_slots = 1
    server.n_ctx = server.n_batch = server.n_ubatch = 1024 # the cache of the window is as large as the other one, else nothing can move
    server.no_mmproj = True
    server.cache_ram = 0
    server.override_kv = "gemma3.attention.sliding_window=int:64"
    server.start()

    rnd = random.Random(1)
    text = [rnd.randrange(1000, 8000) for _ in range(1100)]

    prompts = [text[:400]]
    prompts.append(prompts[-1][:60] + prompts[-1][180:] + text[400:420]) # there is a checkpoint after 280 of the 300 tokens
    prompts.append(prompts[-1] + text[420:1020])                         # the window is at the end of this text now
    prompts.append(prompts[-1][:n_same] + prompts[-1][moved] + text[1020:1040])

    def answer_last(**kwargs) -> dict:
        complete(prompts[0], n_predict=1, cache_prompt=False)
        for prompt in prompts[1:-1]:
            complete(prompt, n_predict=1, n_cache_reuse=16)
        res = complete(prompts[-1], n_predict=1, n_probs=5, **kwargs)
        assert res["timings"]["cache_n"] == n_cached
        return res["completion_probabilities"][0]

    # nothing that has moved is left, so the last request computes the same tokens as one that does not look for moved parts
    actual   = answer_last(n_cache_reuse=16)
    expected = answer_last()
    assert [t["id"] for t in actual["top_logprobs"]] == [t["id"] for t in expected["top_logprobs"]]
    assert [t["logprob"] for t in actual["top_logprobs"]] == pytest.approx([t["logprob"] for t in expected["top_logprobs"]], abs=1e-3)
