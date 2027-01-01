"""No request may wait without end: requests that cannot share a batch, prompts behind longer ones, tasks behind requests for a
fixed slot, and requests for several answers get their turn while the others go on. The others here are a chat without an end,
or clients that send one request after the other, so a request that needs a pause never gets an answer. What it waited for is
counted in the log of the server, in steps and in requests. That does not depend on the speed of the machine."""
import itertools
import os
import re
import tempfile
import threading
from contextlib import ExitStack, contextmanager

import pytest
from utils import *

from unit.test_lora import LORA_FILE_URL
from unit.test_realtime import get_transcripts, recv, recv_all, send, send_audio
from unit.test_systemone import TEST_QUESTIONS, assert_answers_close
from websockets.sync.client import connect

server = ServerPreset.stories15m_moe()

# server-context.cpp and server-queue.h
N_BATCHES_TURN = 4
N_PASSED_MAX = 4

# on a server without turns the request never gets an answer
TIMEOUT = 60


@pytest.fixture(autouse=True)
def create_server():
    use(ServerPreset.stories15m_moe())
    yield
    server.stop()
    os.remove(server.log_path)


def use(preset: ServerProcess, **options):
    global server
    log_path = server.log_path if server.log_path and os.path.exists(server.log_path) else None
    server = preset
    server.n_slots = 2
    server.n_predict = None
    server.temperature = 0.0
    server.enable_ctx_shift = True  # a chat without an end
    server.debug = True
    server.server_metrics = True
    if log_path is None:
        fd, log_path = tempfile.mkstemp(suffix=".log")
        os.close(fd)
    server.log_path = log_path
    for name, value in options.items():
        setattr(server, name, value)


def request(path: str, **data) -> dict:
    res = server.make_request("POST", path, data=data, timeout=TIMEOUT)
    assert res.status_code == 200, res.body
    return res.body


def complete(prompt, **kwargs) -> dict:
    return request("/completion", **{"prompt": prompt, "n_predict": 16, "ignore_eos": True, "return_tokens": True, **kwargs})


@contextmanager
def endless_chat(prompt: str = "Once upon a time", **kwargs):
    """A chat that goes on until the block is left. It writes already when the block begins."""
    data = {"prompt": prompt, "n_predict": -1, "ignore_eos": True, "stream": True, "return_tokens": True, **kwargs}
    with requests.post(server.make_url("/completion"), json=data, stream=True, timeout=TIMEOUT) as res:
        assert res.status_code == 200
        tokens: list[int] = []

        def read(n: int) -> list[int]:
            """its first n tokens"""
            while len(tokens) < n:
                line = next(lines)
                if line.startswith(b"data: "):
                    tokens.extend(json.loads(line[6:])["tokens"])
            return tokens[:n]

        lines = res.iter_lines()
        read(1)
        yield read


def get_metric(name: str) -> int:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    return int(float(re.search(rf"^llamacpp:{name} (\S+)", res.body, re.M)[1]))


def wait_until(condition, message: str):
    deadline = time.time() + TIMEOUT
    while not condition():
        assert time.time() < deadline, message
        time.sleep(0.01)


def read_log() -> list[str]:
    """Stops the server and returns the log of each of its steps. A step has one batch at most."""
    server.stop()
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        return f.read().split("posting NEXT_RESPONSE")


def find(log: list[str], text: str) -> list[tuple[int, int, int]]:
    """(step, slot, task) of each line with this text"""
    return [(step, int(slot), int(task)) for step, part in enumerate(log)
            for slot, task in re.findall(rf" id +(\d+) \| task (-?\d+) \| {text}", part)]


def started_tasks(log: list[str]) -> list[int]:
    return [task for _, _, task in find(log, "processing task")]


def get_waits(n_tasks: int) -> list[int]:
    """For each of the last requests, the largest number of steps to the next token or to its end. The first one goes on longer than
    the others."""
    log = read_log()
    starts = {task: step for step, _, task in find(log, "processing task")}
    ends = {task: step for step, _, task in find(log, "stop processing")}
    tokens = find(log, "n_gen = ")
    tasks = list(starts)[-n_tasks:]
    assert all(ends.get(task, len(log)) <= ends.get(tasks[0], len(log)) for task in tasks), "the first request was done before the others"
    waits = []
    for task in tasks:
        steps = [starts[task]] + [step for step, _, id in tokens if id == task] + [ends.get(task, len(log))]
        waits.append(max(b - a for a, b in zip(steps, steps[1:])))
    return waits


def check_turns(waits: list[int], n_kinds: int = 2):
    """Requests of so many kinds that cannot be in the same batch."""
    assert max(waits) <= N_BATCHES_TURN + n_kinds - 1, waits
    # if they were in the same batches, nobody would wait
    assert max(waits) >= N_BATCHES_TURN, waits


def test_embedding_next_to_a_chat():
    use(server, server_embeddings=True, pooling="last")
    server.start()

    def embed(text: str) -> list[float]:
        return request("/v1/embeddings", input=text)["data"][0]["embedding"]

    def diff(a: list[float], b: list[float]) -> float:
        return max(abs(x - y) for x, y in zip(a, b))

    want, other = embed("The cat sat on the mat"), embed("One morning a boy went out")
    assert diff(want, other) > 0.05
    with endless_chat():
        for _ in range(3):
            assert diff(embed("The cat sat on the mat"), want) < 0.001
    check_turns(get_waits(4))


def test_embedding_next_to_full_batches():
    """Prompts that fill every batch to the end leave no room, but the turn comes all the same."""
    use(server, server_embeddings=True, pooling="last", n_batch=16, cache_ram=0)
    server.start()
    want = request("/v1/embeddings", input="The cat sat")["data"][0]["embedding"]
    numbers = itertools.count(100)
    with clients(2, lambda i: complete([next(numbers), *range(200, 440)], n_predict=1, id_slot=0, cache_prompt=False)):
        for _ in range(3):
            got = request("/v1/embeddings", input="The cat sat", id_slot=1)["data"][0]["embedding"]
            assert max(abs(x - y) for x, y in zip(got, want)) < 0.001
    log = read_log()
    ends = {task: step for step, _, task in find(log, "stop processing")}
    waits = [ends[task] - step for step, slot, task in find(log, "processing task") if slot == 1]
    assert len(waits) == 3
    check_turns(waits)


def test_request_that_fails_at_its_turn():
    """The batch is for its kind, and then it has nothing for it: the next one can have it."""
    use(server, server_embeddings=True, pooling="mean", n_slots=3, n_batch=64, n_ubatch=64)
    server.start()
    want = request("/v1/embeddings", input="The cat sat")["data"][0]["embedding"]
    with endless_chat() as chat:
        with ThreadPoolExecutor(1) as pool:
            for _ in range(3):
                too_long = pool.submit(server.make_request, "POST", "/v1/embeddings", data={"input": [200] * 100}, timeout=TIMEOUT)
                got = request("/v1/embeddings", input="The cat sat")["data"][0]["embedding"]
                assert max(abs(x - y) for x, y in zip(got, want)) < 0.001
                res = too_long.result()
                assert res.status_code != 200 and "too large" in res.body["error"]["message"], res.body
        chat(100)


def test_infill_next_to_a_chat():
    use(ServerPreset.tinyllama_infill())
    server.start()
    data = {"input_prefix": "#include <cstdio>\nint main() {\n", "prompt": "    int n_threads = ", "input_suffix": "}\n", "n_predict": 16, "ignore_eos": True}
    want = request("/infill", **data)["content"]
    with endless_chat():
        assert request("/infill", **data)["content"] == want
    waits = get_waits(2)
    check_turns(waits)
    # both get as many batches as the other, for 16 tokens
    log = read_log()
    (start, _, task) = find(log, "processing task")[-1]
    (end, _, _), = [item for item in find(log, "stop processing") if item[2] == task]
    assert end - start <= 2 * 16 + N_BATCHES_TURN


@pytest.mark.parametrize("n_kinds", [3, 8])
def test_chats_with_different_adapters(n_kinds: int):
    """All but one go on without an end, and each has the text that it has alone. More kinds than N_BATCHES_TURN + 1 are overdue all
    the time, so the one that waits longest has to be next."""
    use(server, lora_files=[download_file(LORA_FILE_URL)], n_slots=n_kinds)
    server.start()
    prompt, n = "Look in thy glass", 40
    loras = [[{"id": 0, "scale": i / (n_kinds - 1)}] for i in range(n_kinds)]
    texts = [complete(prompt, n_predict=n, lora=lora)["tokens"] for lora in loras]
    assert len({tuple(text) for text in texts}) > n_kinds // 2
    with ExitStack() as stack:
        chats = [stack.enter_context(endless_chat(prompt, lora=lora)) for lora in loras[:-1]]
        last = complete(prompt, n_predict=n, lora=loras[-1])["tokens"]
        assert [chat(n) for chat in chats] + [last] == texts
    check_turns(get_waits(n_kinds), n_kinds)


@pytest.mark.parametrize("n_questions", [1, 3])
def test_decisions_next_to_a_chat(n_questions: int):
    """The questions of a request share the start of their prompt, and would like to have a slot each. Only one is free."""
    preset = ServerPreset.tinydecision("granite-switch")  # makes decisions and text
    use(preset)
    server.start()

    def decide() -> dict:
        return request("/v1/systemone", state="I was charged twice for my order. " * 20, questions=dict(list(TEST_QUESTIONS.items())[:n_questions]))["answers"]

    want = decide()
    with endless_chat():
        answers = decide()
    assert answers.keys() == want.keys() and len(want) == n_questions
    for name in want:
        assert_answers_close(answers[name], want[name], 1e-4)
    check_turns(get_waits(1 + n_questions))


#
# live audio
#


def transcribe(seconds: float) -> list[str]:
    with connect(server.make_url("/v1/realtime?intent=transcription").replace("http://", "ws://", 1), max_size=None) as ws:
        recv(ws)
        send_audio(ws, make_pcm16(seconds))
        send(ws, "input_audio_buffer.commit", final=True)
        return [text for _, text in get_transcripts(recv_all(ws))]


def use_live_audio():
    use(ServerPreset.tinylfm3omni(), jinja=True, reasoning="off", n_ctx=4096)
    server.start()


def test_live_audio_next_to_a_chat():
    use_live_audio()
    want = transcribe(1.0)
    assert len(want) == 1 and want[0]
    with endless_chat():
        assert transcribe(1.0) == want
    check_turns(get_waits(2))


def test_chat_next_to_live_audio_that_is_behind():
    """Live audio goes first, because it has to keep up with the speaker. But a recording that comes all at once has enough work
    for a long time."""
    use_live_audio()
    want = complete("Once upon a time", id_slot=1)["tokens"]  # the audio takes the empty slot, which comes first
    with ThreadPoolExecutor(1) as pool:
        audio = pool.submit(transcribe, 20.0)
        wait_until(lambda: get_metric("requests_processing") == 1, "the live audio does not start")
        assert complete("Once upon a time", id_slot=1)["tokens"] == want
        audio.result()
    stream, chat = get_waits(2)  # most steps of the stream read audio and give no token
    assert chat <= N_BATCHES_TURN + 1


#
# one kind of request
#


@contextmanager
def clients(n: int, work):
    """They send one request after the other until the block is left."""
    stop = threading.Event()

    def run(i: int):
        while not stop.is_set():
            work(i)

    with ThreadPoolExecutor(n) as pool:
        running = [pool.submit(run, i) for i in range(n)]
        try:
            wait_until(lambda: get_metric("requests_deferred") == n - 1 or any(client.done() for client in running), "the requests do not wait for the slot")
            yield
        finally:
            stop.set()
            for client in running:
                client.result()


def test_prompts_in_the_order_of_their_requests():
    """A prompt that needs many batches, next to clients that send such a prompt again and again to a slot that comes first."""
    use(server, n_slots=3, n_ctx=3 * 256, n_batch=16, cache_ram=0)
    server.start()
    prompts = [[10 + i, *range(100, 340)] for i in range(4)]
    with clients(2, lambda i: complete(prompts[i], n_predict=1, id_slot=0, cache_prompt=False)):
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda i: complete(prompts[2 + i], n_predict=1, id_slot=1 + i, cache_prompt=False), range(2)))
    log = read_log()
    ends = [task for _, _, task in find(log, "stop processing")]
    tasks = [task for _, slot, task in find(log, "processing task") if slot > 0]
    assert len(tasks) == 2
    # those that came later and were done first
    assert [[id for id in ends[:ends.index(task)] if id > task] for task in tasks] == [[], []]


@pytest.mark.parametrize("waiting", ["any slot", "slot number that wraps around", "save", "compact"])
@pytest.mark.parametrize("n_slots", [1, 2])
def test_task_behind_requests_for_a_fixed_slot(waiting: str, n_slots: int, tmp_path):
    """A slot that gets free goes to a request that asks for this one. With enough of them, no other task would get it."""
    if waiting == "any slot" and n_slots > 1:
        pytest.skip("it takes the other slot")
    use(server, n_slots=n_slots, slot_save_path=str(tmp_path), endpoint_compact=True)
    server.start()
    n_clients, n_tasks = 3, 4

    def run_task():
        if waiting == "save":
            request("/slots/0?action=save", filename="slot.bin")
        elif waiting == "compact":
            assert request("/compact", id_slot=0, ratio=2.0, method="select")["applied"]
        else:
            complete("The sun was", n_predict=8, **({} if waiting == "any slot" else {"id_slot": 4 * n_slots}))

    # always another text: one that is compacted already would stay so
    numbers = itertools.count(100)
    with clients(n_clients, lambda i: complete([next(numbers), *range(200, 230)], n_predict=8, id_slot=0)):
        for _ in range(n_tasks):
            run_task()

    # The numbers of the tasks that had to wait, in the order in which they left the queue for the last time. A number is given to a
    # task just before it comes into the queue, so those of two clients can be the other way round
    text = "\n".join(read_log())
    waited = {int(id) for id in re.findall(r"defer task, id = (\d+)", text)}
    last = {int(id): n for n, id in enumerate(re.findall(r"processing task, id = (\d+)", text))}
    started = sorted(waited, key=lambda id: last[id])
    assert len(started) > n_tasks
    n_passed = [sum(before > id for before in started[:n]) for n, id in enumerate(started)]
    assert max(n_passed) <= N_PASSED_MAX + n_clients, n_passed


#
# several answers to one request
#


@pytest.mark.parametrize("n_answers", [2, 3])
def test_several_answers_next_to_a_chat(n_answers: int):
    """Three answers would need the slot of the chat too. They start in the free slots, the last one when a slot is free again."""
    use(server, n_slots=3)
    server.start()
    want = complete("The sun was")["tokens"]
    with endless_chat():
        answers = complete("The sun was", n_cmpl=n_answers)
    assert [answer["index"] for answer in answers] == list(range(n_answers))
    assert [answer["tokens"] for answer in answers] == [want] * n_answers
    log = read_log()
    chat, *others = started_tasks(log)[1:]
    assert len(others) == n_answers
    assert chat not in [task for _, _, task in find(log, "stop processing")], "the chat was done before the others"


def test_cancelled_request_with_an_answer_that_waits():
    use(server, n_slots=3)
    server.start()
    want = complete("The sun was")["tokens"]
    with endless_chat() as chat:
        with requests.post(server.make_url("/completion"), stream=True, timeout=TIMEOUT, json={
                "prompt": "Anna liked to", "n_predict": -1, "ignore_eos": True, "stream": True, "n_cmpl": 3}) as res:
            assert res.status_code == 200
            wait_until(lambda: (get_metric("requests_processing"), get_metric("requests_deferred")) == (3, 1), "the third answer does not wait")
        # the client is gone: none of the three goes on
        wait_until(lambda: (get_metric("requests_processing"), get_metric("requests_deferred")) == (1, 0), "an answer for nobody goes on")
        assert complete("The sun was")["tokens"] == want
        assert get_metric("requests_processing") == 1
        chat(100)
