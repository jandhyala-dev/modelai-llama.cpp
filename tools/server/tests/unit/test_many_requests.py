"""Many requests at once on a KV cache that is too small for all of them (fork).

A test with one or two requests never sees the server decode a batch in parts, pause a request, or give the slot of a finished
answer away while another answer still reads its cells. Here all of that happens all the time. No request may end with an error
that is not its own fault, and every answer has to be the one that the same text gets alone."""
import math
import os
import random
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from utils import *

server = ServerPreset.tinyllama2()

N_CLIENTS  = 8
N_REQUESTS = 25     # of each client
MAX_NOISE  = 0.05   # of a probability, between a token computed in one batch with others and alone (seen on Metal: 0.011)

# the server cannot pause a request for several answers, so two of them could need more cells than there are
one_at_a_time = threading.Lock()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 4
    server.kv_unified = True
    server.n_ctx = 512  # for all slots
    server.override_kv = "llama.context_length=int:256"  # for each slot
    server.n_batch = server.n_ubatch = 64
    server.n_threads = 2  # faster than more of them for batches this small, and much faster when something else runs too
    server.server_slots = True
    server.slot_save_path = tempfile.gettempdir()
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    server.stop()
    os.remove(server.log_path)


def run_clients(client) -> list:
    """client(rng) for each client, with numbers of its own that are the same in every run"""
    with ThreadPoolExecutor(N_CLIENTS) as pool:
        futures = [pool.submit(client, random.Random(k)) for k in range(N_CLIENTS)]
        return [result for future in futures for result in future.result()]


def make_prompt(rng: random.Random, n_max: int) -> list[int]:
    """starts like the prompts of the others and goes on with tokens of its own"""
    same = [300 + (i * 7) % 200 for i in range(rng.randrange(20, n_max - 20))]
    return same + [300 + rng.randrange(200) for _ in range(rng.randrange(0, n_max - len(same)))]


def request(path: str, data: dict) -> ServerResponse:
    if data.get("n_cmpl", 1) > 1:
        with one_at_a_time:
            return server.make_request("POST", path, data=data)
    return server.make_request("POST", path, data=data)


def text_of(kind: int, n_tokens: int) -> list[int]:
    """texts of different kinds have different starts"""
    return [300 + (kind * 40 + i * 7) % 200 for i in range(n_tokens)]


def fill_slot(id_slot: int, text: list[int]):
    """leaves the text of an earlier request in the slot"""
    res = server.make_request("POST", "/completion", data={"id_slot": id_slot, "prompt": text, "n_predict": 1, "cache_prompt": True})
    assert res.status_code == 200, res.body


def answer_alone(prompt: list[int], n_predict: int) -> str:
    """the answer of an empty server, which is empty again after it"""
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "ignore_eos": True})
    assert res.status_code == 200, res.body
    assert res.body["timings"]["cache_n"] == 0
    assert server.make_request("POST", f"/slots/{res.body['id_slot']}?action=erase", data={}).status_code == 200
    return res.body["content"]


def is_busy(id_slot: int) -> bool:
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    return next(slot for slot in res.body if slot["id"] == id_slot)["is_processing"]


def read_log() -> str:
    with open(server.log_path, errors="replace") as f:
        return f.read()


def use_drafts():
    """The drafts of all slots do not fit into a batch, and both models have a cache that is too small."""
    server.model_draft_hf_repo = server.model_hf_repo
    server.spec_type = "draft-simple"
    server.spec_draft_n_max = 32


def check_that_it_was_crowded(drafts: bool):
    log = read_log()
    # else the test says nothing
    assert drafts or log.count("retrying with smaller batch size") > 0, "no batch was decoded in parts"
    assert log.count("resuming the request") > 0, "no request was paused"


@pytest.mark.parametrize("drafts", [False, True])
@pytest.mark.parametrize("ctx_shift", [False, True])
def test_no_request_fails(ctx_shift: bool, drafts: bool):
    global server
    server.enable_ctx_shift = ctx_shift
    server.endpoint_compact = True
    if drafts:
        use_drafts()
    server.start()

    def client(rng: random.Random) -> list:
        failed = []
        for _ in range(N_REQUESTS // 2 if drafts else N_REQUESTS):
            kind = rng.choice(["answers", "answers", "answer", "answer", "reuse", "compact", "erase", "leave"])
            path, allowed = "/completion", [200]
            data = {"prompt": make_prompt(rng, 240), "n_predict": rng.randrange(5, 90), "cache_prompt": True, "seed": rng.randrange(1000)}
            if kind == "answers":  # they cannot be longer than the context, --context-shift does not work for them
                data.update(prompt=make_prompt(rng, 160), n_cmpl=rng.choice([2, 3]), stop=["."])  # up to 430 cells
            elif kind == "answer":
                data.update(ignore_eos=True, n_discard=rng.choice([0, 16]))
            elif kind == "reuse":
                del data["prompt"][10:10 + rng.randrange(5, 40)]
                data.update(n_cache_reuse=8, n_predict=4)
            elif kind == "compact":
                path, allowed = "/compact", [200, 400]  # 400: the slot is empty
                data = {"id_slot": rng.randrange(4), "ratio": 2.0}
            elif kind == "erase":
                path, data = f"/slots/{rng.randrange(4)}?action=erase", {}
            elif kind == "leave":  # the client is gone in the middle of the answer
                data.update(ignore_eos=True, stream=True)
                stream = server.make_stream_request("POST", path, data=data)
                for _ in range(rng.randrange(1, 20)):
                    next(stream, None)
                stream.close()
                continue
            res = request(path, data)
            if res.status_code not in allowed:
                failed.append((kind, res.status_code, res.body))
        return failed

    assert run_clients(client) == []
    check_that_it_was_crowded(drafts)


@pytest.mark.parametrize("drafts", [False, True])
def test_every_answer_is_right(drafts: bool):
    """Without the operations that are not exact by design: /compact, n_cache_reuse and the context shift."""
    global server
    if drafts:
        use_drafts()
    server.start()

    def client(rng: random.Random) -> list:
        answers, chat = [], []
        for _ in range(N_REQUESTS // 2 if drafts else N_REQUESTS):
            if rng.random() < 0.5:   # some answers to one prompt
                prompt, n_cmpl = make_prompt(rng, 190), rng.choice([1, 2, 3])  # up to 370 cells
            else:                    # the next turn of a chat, sometimes with a part of the last one taken back
                chat = chat[:len(chat) - rng.choice([0, 0, 1, 15])] if 20 < len(chat) < 180 else make_prompt(rng, 100)
                prompt, n_cmpl = chat + [300 + rng.randrange(200) for _ in range(rng.randrange(1, 15))], 1
            res = request("/completion", {
                "prompt": prompt, "n_cmpl": n_cmpl, "n_predict": rng.randrange(1, 60), "ignore_eos": True, "cache_prompt": True,
                "seed": rng.randrange(1000), "temperature": 1.0, "n_probs": 5, "return_tokens": True})
            assert res.status_code == 200, res.body
            bodies = res.body if isinstance(res.body, list) else [res.body]
            answers += [(prompt, body) for body in bodies]
            chat = prompt + bodies[0]["tokens"]
        return answers

    def probs(body: dict, i: int) -> dict[int, float]:
        return {p["id"]: math.exp(p["logprob"]) for p in body["completion_probabilities"][i]["top_logprobs"]}

    answers = run_clients(client)
    check_that_it_was_crowded(drafts)
    assert any(body["timings"].get("draft_n", 0) > 0 for _, body in answers) == drafts

    for prompt, body in answers:
        i = len(body["completion_probabilities"]) - 1
        text = prompt + body["tokens"][:i]
        res = server.make_request("POST", "/completion", data={"prompt": text, "n_predict": 1, "n_probs": 5, "cache_prompt": False})
        assert res.status_code == 200, res.body
        got, expected = probs(body, i), probs(res.body, 0)
        off = max(abs(got[t] - expected[t]) for t in got.keys() & expected.keys())
        assert off < MAX_NOISE, f"{len(prompt)} tokens, answer token {i}, {body['timings']['cache_n']} from the cache"


@pytest.mark.parametrize("n_running", [0, 1])
def test_old_text_in_the_slots_of_the_other_answers(n_running: int):
    """All answers but the first one wait until the prompt is done and then go on from it. The text that is still in their slots
    is of no use to anybody: the prompt gets its cells, and a request that runs is not paused for it."""
    global server
    server.cache_ram = 0  # else the slots are empty by then
    prompt, n_cmpl = text_of(0, 150), 4 - n_running

    def run() -> bool:
        """tells if the request in slot 1 was there all the time"""
        server.stop()
        server.start()
        expected = answer_alone(prompt, 8)
        for id_slot in range(1 + n_running, 4):
            fill_slot(id_slot, text_of(id_slot, 130 + 50 * n_running))
        data = {"id_slot": 1, "prompt": text_of(9, 40), "n_predict": 150, "ignore_eos": True, "stream": True}
        streams = [server.make_stream_request("POST", "/completion", data=data) for _ in range(n_running)]
        for stream in streams:
            next(stream)  # it runs

        res = server.make_request("POST", "/completion", data={
            "id_slot": 0, "prompt": prompt, "n_cmpl": n_cmpl, "n_predict": 8, "temperature": 0.0, "ignore_eos": True})
        was_there = n_running == 0 or is_busy(1)
        assert res.status_code == 200, res.body
        assert [answer["content"] for answer in res.body] == [expected] * n_cmpl
        for stream in streams:
            assert list(stream)[-1]["timings"]["predicted_n"] == 150
        assert "KV cache is full" not in read_log()
        return was_there

    # once is enough, unless this client is too slow
    assert any(run() for _ in range(10)), "the request in slot 1 always ended first"


def test_request_that_cannot_start_takes_no_text():
    """The same slots, but none of the answers can start. The text of the earlier requests is still there."""
    global server
    server.cache_ram = 0
    server.start()
    chats = {id_slot: text_of(id_slot, 60) for id_slot in range(4)}
    for id_slot, text in chats.items():
        fill_slot(id_slot, text)

    res = server.make_request("POST", "/completion", data={"prompt": text_of(9, 60), "n_cmpl": 3, "n_predict": 8, "grammar": "root ::= ("})
    assert res.status_code == 400, res.body

    for id_slot, text in chats.items():
        res = server.make_request("POST", "/completion", data={"id_slot": id_slot, "prompt": text + [300], "n_predict": 1, "cache_prompt": True})
        assert res.status_code == 200, res.body
        assert res.body["timings"]["cache_n"] == 60, f"slot {id_slot}"


@pytest.mark.parametrize("same_start", [False, True])
def test_old_text_of_requests_that_wait(same_start: bool):
    """The request that needs the cells has two answers, so it cannot be paused. The others came after it and wait for their turn,
    or for one of them to compute the start that they share. Until then, their slots only have the text of earlier requests."""
    global server
    server.n_slots = 5
    server.n_ctx = 1024
    server.override_kv = None
    server.cache_ram = 0
    server.n_batch = server.n_ubatch = 5  # the first prompt fills the batches for a while, the others have to wait
    server.n_gpu_layer = 0  # on the CPU, requests with the same start wait for each other
    server.no_op_offload = True
    server.start()
    prompt = text_of(0, 420)
    others = [text_of(1 if same_start else kind, 280) + text_of(5 + kind, 20) for kind in (1, 2, 3)]
    expected = [answer_alone(text, 8) for text in (prompt, *others)]
    params = {"n_predict": 8, "temperature": 0.0, "ignore_eos": True, "cache_prompt": True}

    def run_all() -> str:
        # 740 of the 1024 cells. The first prompt needs more than the rest and the 100 of slot 2
        fill_slot(2, others[0][:100])
        fill_slot(3, others[1][:20] + text_of(9, 300))
        fill_slot(4, others[2][:20] + text_of(10, 300))
        n_log = len(read_log())
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(server.make_request, "POST", "/completion", {"id_slot": 0, "prompt": prompt, "n_cmpl": 2, **params})
            while not first.done() and not is_busy(0):
                pass
            # the server gets the prompts of one call together: the first one goes to slot 2, which has the start of it
            rest = server.make_request("POST", "/completion", data={"prompt": others, **params})
        assert first.result().status_code == 200, first.result().body
        assert rest.status_code == 200, rest.body
        assert [answer["content"] for answer in first.result().body + rest.body] == [expected[0]] + expected
        return read_log()[n_log:]

    for _ in range(10):  # once is enough, unless the others come too late
        log = run_all()
        if log.count("has not started, dropping") == 2:
            break
    assert log.count("has not started, dropping") == 2, "the text of the waiting requests was not needed"
    assert log.count("to process the first 280 tokens of the prompt") == (2 if same_start else 0)


@pytest.mark.parametrize("spec_type", [None, "ngram-simple"])
def test_slots_without_a_request_are_cleared_first(spec_type: str | None):
    """No request is paused here. The text of a slot without a request is given up before the one that a waiting request goes on from.
    With drafts, a batch is not decoded in parts, so this happens at another place in the code."""
    global server
    server.n_slots = 3
    server.override_kv = None
    server.cache_ram = 0
    server.spec_type = spec_type
    server.no_kv_unified_preempt = True
    server.start()
    prompts = [text_of(0, 300), text_of(1, 100)]
    expected = [answer_alone(prompt, 8) for prompt in prompts]

    # 280 of the 512 cells. The first prompt needs 300, and fills the batches until it is done
    fill_slot(1, text_of(9, 200))
    fill_slot(2, prompts[1][:80])
    n_log = len(read_log())
    res = server.make_request("POST", "/completion", data={
        "prompt": prompts, "n_predict": 8, "temperature": 0.0, "ignore_eos": True, "cache_prompt": True})
    assert res.status_code == 200, res.body
    assert [answer["content"] for answer in res.body] == expected
    assert res.body[1]["timings"]["cache_n"] == 80
    log = read_log()[n_log:]
    assert "purging slot 1 with" in log, "the text of the slot without a request was not needed"
    assert "has not started, dropping" not in log
