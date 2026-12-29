"""The answers to one request (n_cmpl > 1) read the same KV cells for their prompt.

When the first of them ends, its slot takes new requests while the other one still generates. Whatever happens to that slot
then must leave the other answer alone. A shift is the hard case: it changes the cells in place, for every slot that reads them.
"""
import math
import os
import tempfile
from typing import Any, Callable, NamedTuple

import pytest

from utils import *

server = ServerPreset.tinyllama2()

STORY = (
    "Once upon a time, there was a little girl named Lily. She loved to play outside in the park with her friends. "
    "One day she saw a big red ball near the tree. She wanted to play with it, but it belonged to a small boy named Tom. "
    "Tom was sad because he had lost his toy car in the grass. Lily helped him to look for it and they found it under a bench. "
)

N_LONGER = 120     # the second answer goes on for at least this long after the end of the first one
MAX_NOISE = 0.005  # of a probability, when the second answer is computed in other batches (seen: 0.003, with a wrong shift 0.006 to 0.2)
TAG_WAIT = "the context shift waits for a slot that reads the same cells"


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.n_ctx = 2048
    server.n_batch = 64
    server.n_ubatch = 64
    server.kv_unified = True
    server.cache_ram = 0  # a prompt that comes back from the RAM cache gets cells of its own
    server.server_slots = True
    yield


class Run(NamedTuple):
    first: list[dict]       # each token of the first answer, with the most probable ones at its place
    second: list[dict]
    id_slot: int            # the slot of the first answer, the other one of the two has the second
    after_first: Any        # what after_first() gave
    second_was_busy: bool   # the second answer still generated when after_first() was done


def completion(**kwargs) -> dict:
    res = server.make_request("POST", "/completion", data={"temperature": 0.0, "cache_prompt": True, **kwargs})
    assert res.status_code == 200, res.body
    return res.body


def is_busy(id_slot: int) -> bool:
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    return next(slot for slot in res.body if slot["id"] == id_slot)["is_processing"]


def two_answers(prompt: list[int], seed: int, n_predict: int, after_first: Callable[[int], Any] | None = None) -> Run:
    """Two answers to one prompt. after_first() gets the slot of the first one as soon as that has ended."""
    probs: dict[int, list] = {0: [], 1: []}
    id_slot, result, busy = -1, None, False
    for data in server.make_stream_request("POST", "/completion", data={
        "prompt": prompt, "n_cmpl": 2, "seed": seed, "n_predict": n_predict, "stop": ['"'],
        "temperature": 1.0, "ignore_eos": True, "n_probs": 5, "cache_prompt": True, "stream": True,
    }):
        assert "error" not in data, data
        i = data["index"]
        probs[i] += data.get("completion_probabilities", [])
        assert len(probs[i]) == data["tokens_predicted"], "a token has no probabilities"
        if data["stop"] and i == 0:
            id_slot = data["id_slot"]
            if after_first is not None:
                result = after_first(id_slot)
                busy = is_busy(1 - id_slot)
    return Run(probs[0], probs[1], id_slot, result, busy)


def find_seed(prompt: list[int], n_predict: int) -> tuple[int, Run]:
    """A request whose first answer ends long before the second one, without anything in between."""
    for seed in range(1, 61):
        run = two_answers(prompt, seed, n_predict)
        if len(run.second) - len(run.first) >= N_LONGER:
            return seed, run
    raise AssertionError("no seed gives answers of different lengths")


def max_prob_diff(actual: list[dict], expected: list[dict]) -> float:
    """Up to the first token that differs, both answers have seen the same text, also at the place of that token."""
    res = 0.0
    for a, b in zip(actual, expected):
        probs = {top["id"]: math.exp(top["logprob"]) for top in b["top_logprobs"]}
        res = max([res] + [abs(math.exp(top["logprob"]) - probs[top["id"]]) for top in a["top_logprobs"] if top["id"] in probs])
        if a["id"] != b["id"]:
            break
    return res


def run_while_second_generates(prompt: list[int], seed: int, n_predict: int, after_first: Callable[[int], Any]) -> Run:
    for _ in range(10):
        run = two_answers(prompt, seed, n_predict, after_first)
        if run.second_was_busy:
            return run
    raise AssertionError("the second answer always ended too early")


def test_cache_reuse_leaves_the_other_answer_alone():
    """n_cache_reuse moves cells of the cached prompt. It must not do that while another answer reads them."""
    global server
    server.start()
    prompt = server.make_request("POST", "/tokenize", data={"content": STORY, "add_special": True}).body["tokens"]
    seed, undisturbed = find_seed(prompt, 300)

    # the cached prompt without 20 of its tokens: a shift brings the rest to its new place
    def without(start: int) -> list[int]:
        return prompt[:start] + prompt[start + 20:]

    def next_request(start: int, id_slot: int) -> int:
        return completion(prompt=without(start), id_slot=id_slot, n_predict=1, n_cache_reuse=8)["timings"]["cache_n"]

    run = run_while_second_generates(prompt, seed, 300, lambda id_slot: next_request(30, id_slot))
    assert run.after_first == 30  # only what both prompts begin with
    assert max_prob_diff(run.second, undisturbed.second) < MAX_NOISE

    # nothing reads the cells any more
    completion(prompt=prompt, id_slot=run.id_slot, n_predict=1)
    assert next_request(40, run.id_slot) == len(prompt) - 20 - 1


def test_context_shift_waits_for_the_other_answer():
    """A context shift moves cells too, and the slot cannot go on without it. It goes on when the other answer has ended."""
    global server
    server.override_kv = "llama.context_length=int:512"
    server.enable_ctx_shift = True
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    server.start()
    prompt = server.make_request("POST", "/tokenize", data={"content": STORY * 2, "add_special": True}).body["tokens"][:300]
    seed, undisturbed = find_seed(prompt, 200)

    # the slot has room for 512 tokens: the prompt and 200 more leave 12 for the answer, the shift frees 32
    more = [300 + (i * 7) % 200 for i in range(200)]
    state = {}

    def next_request(id_slot: int) -> dict:
        body = completion(prompt=prompt + more, id_slot=id_slot, n_predict=60, n_keep=8, n_discard=32, ignore_eos=True)
        state["second_was_busy"] = is_busy(1 - id_slot)
        return body

    for _ in range(10):
        run = two_answers(prompt, seed, 200, next_request)
        with open(server.log_path, errors="replace") as log:
            if TAG_WAIT in log.read():
                break
    else:
        raise AssertionError("the second answer always ended before the shift")

    assert not state["second_was_busy"], "the slot did not wait for the end of the other answer"
    assert run.after_first["truncated"] is True
    assert run.after_first["tokens_predicted"] == 60
    assert max_prob_diff(run.second, undisturbed.second) < MAX_NOISE


@pytest.mark.parametrize("action", ["compact", "erase"])
def test_slot_action_leaves_the_other_answer_alone(action: str):
    """The cells that a compaction or an erase frees stay with the other answer."""
    global server
    server.endpoint_compact = action == "compact"
    server.slot_save_path = tempfile.gettempdir()
    server.start()
    prompt = server.make_request("POST", "/tokenize", data={"content": STORY * 2, "add_special": True}).body["tokens"]
    seed, undisturbed = find_seed(prompt, 300)

    def act(id_slot: int) -> ServerResponse:
        if action == "compact":
            return server.make_request("POST", "/compact", data={"id_slot": id_slot, "method": "select", "ratio": 4.0})
        return server.make_request("POST", f"/slots/{id_slot}?action=erase")

    run = run_while_second_generates(prompt, seed, 300, act)
    assert run.after_first.status_code == 200, run.after_first.body
    assert max_prob_diff(run.second, undisturbed.second) < MAX_NOISE


def test_each_answer_samples_its_first_token():
    """The answers begin with the same logits. The backend samples one token from them, and that would be the first of every answer."""
    global server
    server.n_slots = 4
    server.start()

    def answers(backend_sampling: bool) -> list[list[int]]:
        res = server.make_request("POST", "/completion", data={
            "prompt": STORY + "They found a", "n_cmpl": 4, "n_predict": 8, "seed": 42, "temperature": 1.5, "min_p": 0.0, "top_p": 1.0,
            "ignore_eos": True, "cache_prompt": False, "return_tokens": True, "backend_sampling": backend_sampling,
        })
        assert res.status_code == 200, res.body
        return [answer["tokens"] for answer in res.body]

    expected = answers(backend_sampling=False)
    assert len({tokens[0] for tokens in expected}) > 1, "the answers of this seed must not begin with the same token"
    assert answers(backend_sampling=True) == expected
