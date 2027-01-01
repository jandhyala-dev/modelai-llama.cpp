"""A compacted slot next to the server features that copy, pause or save the state of a slot."""
import math
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from utils import *

server = ServerPreset.tinyllama2()

N_SAME = 256  # tokens shared by the prompts, the least that a busy slot shares with another request
N_OWN  = 40   # tokens of each prompt after the shared part


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.n_ctx = 2048
    server.temperature = 0.0
    server.kv_unified = True
    server.no_cache_idle_slots = True  # an idle slot keeps its cells
    server.server_slots = True
    server.server_metrics = True
    server.endpoint_compact = True
    server.slot_save_path = tempfile.gettempdir()  # for the slot actions
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    server.stop()
    os.remove(server.log_path)


# the vocabulary has 512 tokens, the first N_SAME tokens do not depend on the seed
def make_prompt(seed: int, n_own: int = N_OWN) -> list[int]:
    same = [10 + (i * 7) % 200 for i in range(N_SAME)]
    own  = [300 + (i * seed + seed) % 200 for i in range(n_own)]
    return same + own


def complete(prompt, **kwargs):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "cache_prompt": True,
        "return_tokens": True,
        "ignore_eos": True,
        "n_predict": 24,
        **kwargs,
    })
    assert res.status_code == 200, res.body
    return res.body


def compact(id_slot: int, ratio: float = 4.0, **kwargs):
    res = server.make_request("POST", "/compact", data={"id_slot": id_slot, "method": "select", "ratio": ratio, **kwargs})
    assert res.status_code == 200, res.body
    assert res.body["compacted_tokens"] > 0
    assert res.body["reclaimed"] is True


def n_compacted(id_slot: int) -> int:
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    return next(slot for slot in res.body if slot["id"] == id_slot)["kv"]["active_n_kv_compacted"]


def get_metric(name: str) -> float:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    for line in res.body.splitlines():
        if line.startswith(f"llamacpp:{name} "):
            return float(line.split(" ")[1])
    raise AssertionError(f"metric not found: {name}")


def read_log() -> str:
    """Everything that the server has logged up to now. It writes the log in a thread of its own, so the last lines can come
    later. The error of a request for a slot that does not exist is logged after all of them."""
    def read() -> str:
        with open(server.log_path, encoding="utf-8", errors="replace") as f:
            return f.read()

    n_errors = read().count("Invalid slot ID")
    assert server.make_request("POST", "/slots/99?action=erase").status_code == 400
    for _ in range(200):
        log = read()
        if log.count("Invalid slot ID") > n_errors:
            return log
        time.sleep(0.05)
    raise AssertionError("the server does not write its log")


@pytest.mark.parametrize("compacted", [False, True])
def test_busy_compacted_slot_keeps_its_prefix(compacted: bool):
    """A busy slot shares the start of its prompt with a new request, but not when that start is
    compacted: the new request did not ask for a lossy context."""
    global server
    # sharing needs flash attention, which the test model only has on the CPU
    server.n_gpu_layer = 0
    server.no_op_offload = True
    server.start()
    assert "prompt sharing between slots is enabled" in read_log()

    prompt = make_prompt(3)
    branch = make_prompt(5)
    reference = complete(branch, id_slot=1, cache_prompt=False)["tokens"]
    complete([1], id_slot=1, cache_prompt=False, n_predict=0)

    complete(prompt, id_slot=0, n_predict=0)
    if compacted:
        compact(0)

    # the prompts of one request are given to the slots before the first batch: the first one continues
    # in slot 0, the second one finds slot 0 busy
    res = complete([prompt + [7, 8, 9], branch])
    assert [r["id_slot"] for r in res] == [0, 1]
    assert res[0]["timings"]["cache_n"] == len(prompt)
    assert res[1]["timings"]["cache_n"] == (0 if compacted else N_SAME)
    assert res[1]["tokens"] == reference
    assert n_compacted(1) == 0
    assert (n_compacted(0) > 0) == compacted


def test_n_cmpl_on_a_compacted_slot():
    """All completions of one request continue from the same compacted prompt."""
    global server
    server.start()
    prompt = make_prompt(3)

    def compacted_slot_0():
        complete([1], id_slot=1, cache_prompt=False, n_predict=0)
        complete(prompt, id_slot=0, cache_prompt=False, n_predict=0)
        compact(0)

    compacted_slot_0()
    reference = complete(prompt + [7, 8, 9], id_slot=0)["tokens"]
    # the replaced tokens matter for this prompt, otherwise the checks below prove nothing
    assert reference != complete(prompt + [7, 8, 9], id_slot=1, cache_prompt=False)["tokens"]

    compacted_slot_0()
    res = complete(prompt + [7, 8, 9], n_cmpl=2)
    assert sorted(r["id_slot"] for r in res) == [0, 1]
    for r in res:
        assert r["tokens"] == reference
    assert n_compacted(0) > 0


def test_compact_a_slot_that_is_still_copied():
    """With one stream per slot, the cells of a second completion are copied by the first decode after the prompt.
    If the first completion ends with its first token, a waiting compaction of its slot runs before that decode."""
    global server
    server.kv_unified = False
    server.n_batch = 8  # a slow prompt, the compaction has to arrive before its end
    server.start()
    prompt = make_prompt(3, n_own=440)

    # end of text gets a probability of 25% for the first token
    eos = 2
    res = complete(prompt, n_predict=1, n_probs=512, ignore_eos=False)
    p = math.exp(next(t["logprob"] for t in res["completion_probabilities"][0]["top_logprobs"] if t["id"] == eos))
    bias = math.log((1 - p) / p / 3)

    def complete_twice(seed: int):
        res = complete(prompt, id_slot=0, n_cmpl=2, n_predict=6, seed=seed, temperature=1.0, ignore_eos=False,
                       logit_bias=[[eos, bias]], cache_prompt=False)
        return [r["tokens"] for r in sorted(res, key=lambda r: r["index"])]

    for seed in [186, *range(200)]:  # the first one works today, the others are for a change of the sampling
        reference = complete_twice(seed)
        if [len(tokens) for tokens in reference] == [1, 6]:
            break
    else:
        pytest.fail("no seed ends only the first completion with its first token")

    for _ in range(10):
        n_log = len(read_log())
        with ThreadPoolExecutor(1) as pool:
            running = pool.submit(complete_twice, seed)
            while not running.done() and not any(slot["is_processing"] for slot in server.make_request("GET", "/slots").body):
                pass
            compact(0, live_suffix_tokens=64)  # the reclaim moves the live suffix to the first cells
            assert running.result() == reference
        if "defer compact task" in read_log()[n_log:]:
            break  # once is enough, unless the compaction comes too late
    else:
        pytest.fail("the compaction never waited for the slot")


def test_preempted_compacted_slot_recomputes_its_prompt():
    """A compacted slot that is paused for lack of cells processes its whole prompt again and finishes."""
    global server
    server.n_ctx = 512
    server.start()

    prompt = make_prompt(3, n_own=0)
    complete(prompt, id_slot=0, n_predict=0)
    compact(0)

    # both requests fit on their own but not together: 200 + 180 cells in slot 1, 3 + 180 in slot 0
    # (its first 256 tokens are compacted). The newest request is paused, the one in slot 0
    other = [300 + (i * 11) % 200 for i in range(200)]
    res = complete([other, prompt + [7, 8, 9]], n_predict=180)
    assert [r["id_slot"] for r in res] == [1, 0]
    for r in res:
        assert r["timings"]["predicted_n"] == 180
    assert get_metric("kv_preemptions_total") > 0
    assert n_compacted(0) == 0


@pytest.mark.parametrize("compacted", [False, True])
def test_compaction_makes_room_for_a_chat_that_runs_next_to_it(compacted: bool):
    """The cache has room for one of two chats. The next turn of the first one has to wait until the second one is done, and
    then computes its whole prompt. After a compaction it runs next to the second one, and computes only its new tokens."""
    global server
    server.n_batch = 256
    server.n_predict = -1
    server.no_cache_idle_slots = False  # the default: an idle chat moves to the memory of the host when another one starts

    first = make_prompt(3, n_own=1144)                  # 1400 of the 2048 cells
    other = [300 + (i * 11) % 200 for i in range(700)]  # 700, and 1200 more, so that it still writes when the next turn comes

    def run() -> tuple[int, list[tuple[str, str]]]:
        """the computed tokens of the next turn, and the starts and ends of the requests in the order of the server"""
        server.stop()
        server.start()
        complete(first, id_slot=0, n_predict=0)
        if compacted:
            compact(0, live_suffix_tokens=16)
        n_log = len(read_log())

        running = server.make_stream_request("POST", "/completion", data={
            "prompt": other, "id_slot": 1, "n_predict": 1200, "ignore_eos": True, "stream": True})
        next(running)  # the second chat has its prompt in the cache and writes its answer
        timings = complete(first + [7, 8, 9], id_slot=0, n_predict=8)["timings"]
        assert timings["predicted_n"] == 8
        assert list(running)[-1]["timings"]["predicted_n"] == 1200
        return timings["prompt_n"], re.findall(r"id +(\d+) \| .*(processing task|stop processing)", read_log()[n_log:])

    for _ in range(10):
        n_computed, events = run()
        if events.index(("0", "processing task")) < events.index(("1", "stop processing")):
            break  # once is enough, unless the next turn comes too late
    else:
        pytest.fail("the second chat had always ended before the next turn of the first one came")
    assert n_computed == (3 if compacted else len(first) + 3)
    assert [id for id, what in events if what == "stop processing"] == (["0", "1"] if compacted else ["1", "0"])


def test_compacted_slot_in_the_disk_cache():
    """The saved state of a compacted slot is restored after a restart and gives the same answer."""
    global server
    cache_dir = tempfile.mkdtemp(prefix="llama_cache_disk_")
    try:
        server.n_slots = 1
        server.cache_disk = cache_dir
        server.cache_disk_min_tokens = 0
        prompt = make_prompt(3)

        server.start()
        full = complete(prompt + [7, 8, 9], cache_prompt=False)["tokens"]
        complete(prompt, cache_prompt=False, n_predict=0)
        compact(0)
        reference = complete(prompt + [7, 8, 9])["tokens"]
        assert reference != full
        complete(prompt, cache_prompt=False, n_predict=0)
        compact(0)
        server.stop()  # saves the idle slot
        assert len(os.listdir(cache_dir)) > 0

        server.start()
        res = complete(prompt + [7, 8, 9])
        assert get_metric("prompt_cache_disk_loads_total") == 1
        assert res["timings"]["cache_n"] == len(prompt)
        assert n_compacted(0) > 0
        assert res["tokens"] == reference
    finally:
        server.stop()
        shutil.rmtree(cache_dir, ignore_errors=True)


@pytest.mark.parametrize("feature", ["context shift", "cache reuse"])
def test_moved_compacted_tokens(feature: str):
    # both features remove a part of the context and move the tokens after it, also the compacted ones
    # (their values are compared with a cache without compaction in test-kv-compact-shared-cache)
    global server
    server.n_slots = 1
    server.n_ctx = 512
    server.enable_ctx_shift = feature == "context shift"
    server.start()
    prompt = make_prompt(1)
    if feature == "context shift":
        complete(prompt, n_predict=1)
        compact(0)
        res = complete(prompt, n_predict=300, n_discard=16, n_probs=1)
        assert res["truncated"] is True
        assert res["tokens_predicted"] == 300
    else:
        # the next turn has the answer without its first 20 tokens (its reasoning, for example): the ones after them move by -20
        answer = complete(prompt, n_predict=121)["tokens"][:-1]
        compact(0, p0=len(prompt) + 30)
        res = complete(prompt + answer[20:] + [7, 8, 9], n_cache_reuse=64, n_probs=1)
        assert res["timings"]["cache_n"] == len(prompt) + len(answer) - 20
    assert all(p["logprob"] is not None for p in res["completion_probabilities"])
    assert n_compacted(0) > 0
    assert "applying K-shift to compacted tokens" in read_log()


def max_diff(a, b) -> float:
    """The largest difference of the log probabilities of all generated tokens. A token that only one of the two lists has counts with
    the last value of the other one: at the end of a list two tokens with nearly the same probability can change places."""
    a, b = ([{t["id"]: t["logprob"] for t in token["top_logprobs"]} for token in res["completion_probabilities"]] for res in (a, b))
    assert len(a) == len(b) > 0
    return max(abs(x.get(id, min(x.values())) - y.get(id, min(y.values()))) for x, y in zip(a, b) for id in x.keys() | y.keys())


def run_next_to_compacted_chat(compacted_chat, prompt: list[int], work, n_work: int, same: float):
    """Runs work(0) to work(n_work - 1) in slot 1, each time next to a compacted chat in slot 0. The request comes while the chat
    writes an answer, and gets a batch of its own in between: the server does not mix the two kinds. After that the chat still has
    all of its text, and the same question gets the same answer. The order of the cells can be another one, so the log
    probabilities of equal answers differ, by less than this."""
    def ask(n_predict: int = 20, **kwargs):
        res = complete(prompt + [7, 8, 9], **{"id_slot": 0, "n_predict": n_predict, "n_probs": 4, **kwargs})
        res["completion_probabilities"] = res["completion_probabilities"][:20]
        return res

    compacted_chat()
    alone = ask()
    assert alone["timings"]["cache_n"] == len(prompt)
    # the replaced tokens matter for this answer, otherwise the checks below prove nothing
    assert max_diff(ask(id_slot=1, cache_prompt=False), alone) > 20 * same

    for n in range(n_work):
        for _ in range(10):
            compacted_chat()
            with ThreadPoolExecutor(1) as pool:
                running = pool.submit(ask, 100)
                while not running.done() and get_metric("requests_processing") == 0:
                    pass
                work(n)
            res = running.result()
            assert max_diff(res, alone) < same
            # a slot is free as soon as its request is done, before the client has the answer. So a request that comes late can
            # take the slot of the chat, and the state there has another name then
            slot = next(slot for slot in server.make_request("GET", "/slots").body if slot["id"] == 0)
            if slot["slot_revision"] == res["modelai"]["slot_revision"]:
                break
        else:
            pytest.fail("the request always came too late and took the slot of the chat")
        assert slot["kv"]["logical_tokens"] == res["tokens_cached"]
        assert n_replaced() == len(prompt)
        again = ask()
        assert again["timings"]["cache_n"] == len(prompt) + 2  # the last token is computed again
        assert max_diff(again, alone) < same


def n_replaced() -> int:
    """The replaced positions of slot 0. Each of its other positions has a cell: a token that is nowhere would be missing, and
    neither a client nor the server would know."""
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    kv = res.body[0]["kv"]
    assert kv["cells"] + kv["active_n_kv_compacted"] == kv["logical_tokens"], kv
    return kv["active_n_kv_compacted"]


def slot_action(action: str, filename: str):
    res = server.make_request("POST", f"/slots/0?action={action}", data={"filename": filename})
    assert res.status_code == 200, res.body


@pytest.mark.parametrize("live_suffix", [0, 40])
def test_moved_text_without_a_kept_token(live_suffix: int, tmp_path):
    """The next turn has the answer without its first 120 tokens. A compaction kept only some of these, and cache reuse removes
    them: nothing is left of the tokens behind them, so they are computed."""
    global server
    server.n_slots = 1
    server.slot_save_path = str(tmp_path)
    server.start()

    prompt = make_prompt(1)
    answer = complete(prompt, n_predict=201, temperature=2.0, seed=3)["tokens"][:-1]
    slot_action("save", "complete.bin")
    next_turn = prompt + answer[120:] + [7, 8, 9]
    want = complete(next_turn, cache_prompt=False, n_predict=8, n_probs=4)

    slot_action("restore", "complete.bin")
    compact(0, p0=len(prompt), live_suffix_tokens=live_suffix)
    assert n_replaced() == len(answer) - live_suffix
    res = complete(next_turn, n_cache_reuse=64, n_predict=8, n_probs=4)
    assert n_replaced() == 0
    assert res["timings"]["cache_n"] == len(prompt)
    assert max_diff(res, want) < 5e-2


def test_moved_text_that_is_there_twice():
    """The message of the user repeats a part of the system prompt, and moves with the next turn. The compaction has dropped the
    first of the two, so cache reuse takes the second one."""
    global server
    server.n_slots = 1
    server.jinja = True
    server.chat_template_file = "../../../models/templates/mistralai-Mistral-Nemo-Instruct-2407.jinja" # the system prompt is in the last message
    server.start()

    words = [["big", "dog", "sun", "the", "old", "red", "cat", "ran"][(i * i + i // 8) % 8] for i in range(160)]
    parts = [" ".join(words[i:i + 40]) for i in range(0, 160, 40)]
    repeated = parts[2]
    messages = [{"role": "system", "content": "\n\n".join(parts)}, {"role": "user", "content": repeated}]

    def chat() -> dict:
        res = server.make_request("POST", "/v1/chat/completions", data={"messages": messages, "max_tokens": 8, "n_cache_reuse": 16})
        assert res.status_code == 200, res.body
        return res.body

    n_repeated = len(server.make_request("POST", "/tokenize", data={"content": repeated}).body["tokens"])
    answer = chat()["choices"][0]["message"]["content"]
    compact(0, live_suffix_tokens=n_repeated + 20)
    messages += [{"role": "assistant", "content": answer}, {"role": "user", "content": "the end"}]
    assert chat()["timings"]["cache_n"] >= n_repeated


@pytest.mark.parametrize("method,n_keep,n_discard,n_shifts,n_tokens,n_left", [
    ("select",  0,  20, 1, 492, 259),  # some of the kept tokens stay
    ("select",  0,  20, 3, 273,   0),  # the third shift takes the last of them, only dropped ones are left behind it
    ("select",  0, 100, 1, 233,   0),  # so does the first one here
    ("select", 30, 100, 1, 412, 160),  # some stay before the shift
    ("solver", 24, 470, 1,  37,   0),  # none of them, only dropped ones before the shift
])
def test_context_shift_takes_the_dropped_tokens_with_the_last_kept_one(
        method: str, n_keep: int, n_discard: int, n_shifts: int, n_tokens: int, n_left: int, monkeypatch):
    """A compaction of [20, 280) keeps 33 tokens. If the shift takes the last of them, it takes all of the dropped ones, too."""
    global server
    monkeypatch.setenv("LLAMA_COMPACT_ALLOWED_METHODS", method)
    server.n_slots = 1
    server.n_ctx = 512
    server.enable_ctx_shift = True
    server.start()

    prompt = make_prompt(1)[:20]
    prompt += complete(prompt, n_predict=281, temperature=1.0, seed=3)["tokens"][:-1]
    compact(0, ratio=8, p0=20, live_suffix_tokens=20, method=method)
    assert n_replaced() == 260

    n_predict = 512 - 300 + (n_shifts - 1)*n_discard
    res = complete(prompt + [7], n_predict=n_predict, n_keep=n_keep, n_discard=n_discard)
    assert res["truncated"] is True
    assert read_log().count("slot context shift") == n_shifts
    assert n_replaced() == n_left
    assert server.make_request("GET", "/slots").body[0]["kv"]["logical_tokens"] == n_tokens


@pytest.mark.parametrize("model,n_same,p0,n_left", [
    ("tinyllama2",    12, 100, 100),  # the common text ends between p0 and the first kept token
    ("tinylfm3omni",  90,  90,  68),  # the checkpoint (96) that a hybrid model goes back to is there, the one before it (68) will do
    ("tinylfm3omni",  90,  60,   0),  # and here there is none before the range
])
@pytest.mark.parametrize("method", ["solver", "chunked"])
def test_dropped_tokens_before_the_first_kept_one(method: str, model: str, n_same: int, p0: int, n_left: int, tmp_path, monkeypatch):
    """`select` keeps the first tokens of its range, these methods can drop them. If the text that a request can reuse ends there,
    it has dropped tokens and no kept one, so only the text before the range can be used."""
    global server
    monkeypatch.setenv("LLAMA_COMPACT_ALLOWED_METHODS", method)
    preset = getattr(ServerPreset, model)()
    server.model_hf_repo, server.model_hf_file = preset.model_hf_repo, preset.model_hf_file
    server.n_slots = 1
    server.slot_save_path = str(tmp_path)
    server.start()

    prompt = [10 + (i * 7) % 200 for i in range(100)]
    answer = complete(prompt, n_predict=201, temperature=1.0, seed=3)["tokens"][:-1]
    slot_action("save", "complete.bin")
    next_turn = prompt + answer[:n_same] + [5, 6, 7]
    want = complete(next_turn, cache_prompt=False, n_predict=8, n_probs=4)

    slot_action("restore", "complete.bin")
    res = server.make_request("POST", "/compact", data={"id_slot": 0, "method": method, "ratio": 8, "p0": p0})
    assert res.status_code == 200, res.body
    assert n_replaced() == 300 - p0
    res = complete(next_turn, n_predict=8, n_probs=4)
    assert n_replaced() == 0
    assert res["timings"]["cache_n"] == n_left
    assert max_diff(res, want) < 5e-2


@pytest.mark.parametrize("n_cache_reuse", [0, 4])
def test_last_kept_token_is_evaluated_again(n_cache_reuse: int, tmp_path, monkeypatch):
    """The slot has the whole prompt, so only its last token is evaluated. It is the only one that the compaction kept."""
    global server
    monkeypatch.setenv("LLAMA_COMPACT_ALLOWED_METHODS", "solver")
    server.n_slots = 1
    server.slot_save_path = str(tmp_path)
    server.start()

    prompt = make_prompt(1)
    answer = complete(prompt, n_predict=201, temperature=1.0, seed=3)["tokens"][:-1]
    compact(0, ratio=8, p0=len(prompt), method="solver")
    slot_action("save", "compacted.bin")

    def n_replaced_after(n_same: int, tokens: list[int]) -> int:
        slot_action("restore", "compacted.bin")
        complete(prompt + answer[:n_same] + tokens, n_cache_reuse=n_cache_reuse, n_predict=0)
        return n_replaced()

    # the first kept token is the last one of this part
    n_first = next(n for n in range(1, len(answer)) if n_replaced_after(n, [5, 6, 7]) > 0)
    assert n_first > 5
    assert n_replaced_after(n_first + 1, []) == n_first
    assert n_replaced_after(n_first, []) == 0


def draft_state_size(data: bytes) -> int:
    """the size of the state of the draft context in the file of a slot"""
    begin = data.index(b"SDFT") + 8
    return int.from_bytes(data[begin:begin + 8], "little")


def old_slot_file(whole: bytes, compacted: bytes) -> bytes:
    """A file of an older version, which did not free the cells of the draft model: the draft part of the whole text."""
    def draft_part(data: bytes) -> slice:
        begin = data.index(b"SDFT")
        end = begin + 8
        for _ in range(2):  # the state of the draft context and the one of the speculative decoding
            end += 8 + int.from_bytes(data[end:end + 8], "little")
        return slice(begin, end)

    return compacted[:draft_part(compacted).start] + whole[draft_part(whole)] + compacted[draft_part(compacted).stop:]


@pytest.mark.parametrize("p0,live_suffix_tokens", [(0, 0), (50, 0), (0, 40), (50, 40)])
@pytest.mark.parametrize("file", [None, "new", "old"])
def test_draft_model_of_a_compacted_slot(p0: int, live_suffix_tokens: int, file: str | None, tmp_path):
    """A compaction frees the cells of the draft model, too: else the next conversation finds its cache full. What the draft
    model keeps has no gap, whatever comes next: the rest of the conversation, or a cut in the text that was replaced."""
    global server
    server.model_draft_hf_repo = server.model_hf_repo
    server.spec_type = "draft-simple"
    server.slot_save_path = str(tmp_path)
    server.n_ctx = 512
    server.cache_ram = 0
    server.start()

    def slot_action(action: str, filename: str) -> bytes:
        res = server.make_request("POST", f"/slots/0?action={action}", data={"filename": filename})
        assert res.status_code == 200, res.body
        return (tmp_path / filename).read_bytes()

    first, second = make_prompt(3, 400 - N_SAME), [450 - i % 90 for i in range(360)]
    complete(first, id_slot=0, n_predict=0)
    whole = slot_action("save", "whole.bin")
    compact(0, p0=p0, live_suffix_tokens=live_suffix_tokens)
    if file is not None:
        compacted = slot_action("save", "compacted.bin")
        # the draft model keeps the live suffix, and nothing else
        share = draft_state_size(compacted) / draft_state_size(whole)
        assert share == pytest.approx(live_suffix_tokens / len(first), abs=0.01)
        if file == "old":
            (tmp_path / "compacted.bin").write_bytes(old_slot_file(whole, compacted))
            assert len(compacted) < len((tmp_path / "compacted.bin").read_bytes())
        slot_action("restore", "compacted.bin")

    # 360 tokens need more than the 112 cells that the first text leaves
    assert complete(second, id_slot=1, n_predict=8)["timings"]["draft_n"] > 0
    complete([1], id_slot=1, cache_prompt=False, n_predict=0)

    res = complete(first + [7, 8, 9], id_slot=0, n_predict=8)
    assert res["timings"]["cache_n"] == len(first)
    assert res["timings"]["draft_n"] > 0
    assert n_compacted(0) > 0

    # the end of the replaced text
    res = complete(first[:399 - live_suffix_tokens] + [7, 8, 9], id_slot=0, n_predict=8)
    assert res["timings"]["draft_n"] > 0

    log = read_log()
    assert "the draft context" not in log
    assert "failed to decode draft batch" not in log


def generated_model(name: str) -> str:
    """A model that ctest generates with random weights (test-llama-archs), next to the server binary."""
    binary = os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")
    path = os.path.join(os.path.dirname(os.path.abspath(binary)), "..", "tests", "test-models", name)
    if not os.path.exists(path):
        pytest.skip(f"{name} is not generated, run ctest first")
    return path


def test_hybrid_slot_counts_positions(tmp_path):
    """The recurrent part of a hybrid model keeps only the last position: the slot still has all of its positions in
    use. A ratio is divided by the share of the attention layers, so a small one changes nothing and says so."""
    global server
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = generated_model("qwen35-dense.gguf")
    server.n_slots = 1
    server.n_ctx = 256
    server.n_gpu_layer = 0
    server.slot_save_path = str(tmp_path)
    server.start()

    def kv():
        res = server.make_request("GET", "/slots")
        assert res.status_code == 200
        return res.body[0]["kv"]

    assert (kv()["logical_tokens"], kv()["active_n_kv"], kv()["seq_pos_max"]) == (0, 0, -1)

    n = 120
    res = server.make_request("POST", "/completion", data={
        "prompt": [10 + i % 20 for i in range(n)], "id_slot": 0, "cache_prompt": True, "n_predict": 0})
    assert res.status_code == 200, res.body
    before = kv()
    assert (before["logical_tokens"], before["active_n_kv"], before["seq_pos_max"]) == (n, n, n - 1)
    assert (before["cells"], before["compacted_tokens"], before["active_n_kv_compacted"]) == (n, 0, 0)

    # two layers, one of them attention: ratio 2 asks for all tokens, ratio 4 for half of them
    res = server.make_request("POST", "/compact", data={"id_slot": 0, "method": "select", "ratio": 2.0})
    assert res.status_code == 200, res.body
    assert (res.body["applied"], res.body["outcome"], res.body["reclaimed"]) == (False, "hybrid_noop", False)
    assert (res.body["original_tokens"], res.body["compacted_tokens"]) == (n, n)
    assert (res.body["logical_tokens_before"], res.body["logical_tokens_after"]) == (n, n)
    assert res.body["hybrid"]["skipped_noop"] is True
    assert kv() == before

    res = server.make_request("POST", "/compact", data={"id_slot": 0, "method": "select", "ratio": 4.0})
    assert res.status_code == 200, res.body
    assert (res.body["applied"], res.body["outcome"], res.body["reclaimed"]) == (True, "applied", True)
    assert (res.body["original_tokens"], res.body["compacted_tokens"]) == (n, n // 2)
    assert (res.body["logical_tokens_before"], res.body["logical_tokens_after"]) == (n, n)
    assert (res.body["cells_before"], res.body["cells_after"]) == (n, 0)
    after = kv()
    assert (after["logical_tokens"], after["active_n_kv"], after["seq_pos_max"]) == (n, n, n - 1)
    assert (after["cells"], after["compacted_tokens"], after["active_n_kv_compacted"]) == (0, n // 2, n)

    res = server.make_request("POST", "/slots/0?action=save", data={"filename": "hybrid.bin"})
    assert res.status_code == 200 and res.body["n_saved"] == n
    res = server.make_request("POST", "/slots/0?action=erase")
    assert res.status_code == 200
    assert kv()["logical_tokens"] == 0
    res = server.make_request("POST", "/slots/0?action=restore", data={"filename": "hybrid.bin"})
    assert res.status_code == 200 and res.body["n_restored"] == n
    assert kv() == after


@pytest.mark.parametrize("pooling,n_gpu_layer", [("none", None), ("mean", None), ("cls", None), ("last", None), ("mean", 2)])
def test_embeddings_next_to_a_compacted_slot(pooling: str, n_gpu_layer: int | None):
    """An embedding request never reads the compacted tokens: not those of the slot next to it, which can share a cache with it,
    and not those of the chat that had its slot before. The chat goes on as if the embedding request was not there."""
    global server
    server.server_embeddings = True
    server.pooling = pooling
    if n_gpu_layer is not None:
        server.n_gpu_layer = n_gpu_layer
    server.n_batch = server.n_ubatch = 512
    server.cache_ram = 0  # so a chat only finds what is in its slot
    server.start()
    prompt = make_prompt(3)
    # some of them start with the prompt of the chat
    inputs = [{"content": prompt + [7, 8, 9]}, {"content": prompt}, {"content": make_prompt(5)}]
    if pooling != "none":
        inputs.append({"content": prompt, "pool_groups": [[[0, 40]], [[100, 200], [250, 290]]]})

    def embed(data):
        res = server.make_request("POST", "/embedding", data={**data, "embd_normalize": -1})
        assert res.status_code == 200, res.body
        return res.body[0]["embedding"]

    want = [embed(data) for data in inputs]

    def check(i: int):
        out = embed(inputs[i])
        assert len(out) == len(want[i])
        for a, b in zip(out, want[i]):
            assert max(abs(x - y) for x, y in zip(a, b)) < 0.01 * max(abs(y) for y in b)

    def compacted_chat():
        """slot 1 is used last, so the next request without a slot takes slot 0"""
        complete(prompt, id_slot=0, cache_prompt=False, n_predict=0)
        compact(0)
        complete([1], id_slot=1, cache_prompt=False, n_predict=0)

    # the chat has its slot: the embedding requests take the other one
    run_next_to_compacted_chat(compacted_chat, prompt, lambda n: check(n % len(inputs)), 2 * len(inputs), same=5e-2)

    # the chat is idle: the embedding request takes its slot, and the chat does not find anything of this request there
    for i in range(len(inputs)):
        compacted_chat()
        check(i)
        assert n_compacted(0) == 0
        assert complete(prompt + [7, 8, 9], id_slot=0, n_predict=0)["timings"]["cache_n"] == 0


@pytest.mark.parametrize("n_slots", [2, 3, 5])
def test_compaction_after_an_embedding_request(n_slots: int):
    """A compaction reserves the memory for the graphs that come after it. After an embedding request these are graphs for embeddings,
    and the mean needs the rows of all tokens. With a part of the model on the CPU, the small batches have graphs of their own. The
    number of tokens in a batch is not a multiple of 3 or 5 slots: such a server did not even start."""
    global server
    server.server_embeddings = True
    server.pooling = "mean"
    server.n_gpu_layer = 2
    server.n_slots = n_slots
    server.n_batch = server.n_ubatch = 512
    server.start()
    prompt = make_prompt(3)

    def embed():
        """in the slot that was not in use for the longest time, which is not the one of the chat"""
        res = server.make_request("POST", "/embedding", data={"content": [300 + i * 11 % 200 for i in range(200)], "embd_normalize": -1})
        assert res.status_code == 200, res.body
        return res.body[0]["embedding"][0]

    want = embed()
    complete(prompt, id_slot=0, n_predict=0)
    embed()
    compact(0)
    out = embed()
    assert len(out) == len(want)
    assert max(abs(x - y) for x, y in zip(out, want)) < 0.01 * max(abs(y) for y in want)
    res = complete(prompt + [7, 8, 9], id_slot=0)
    assert res["timings"]["cache_n"] == len(prompt)
    assert n_replaced() == len(prompt)


@pytest.mark.parametrize("keep_system", [False, True])
@pytest.mark.parametrize("model", ["small_test", "tinygemma3"])
def test_compacted_chat_comes_back_from_the_prompt_cache(model: str, keep_system: bool):
    """Two chats with the same long system prompt take turns in one slot, on a hybrid model and on one with a sliding window.
    The compacted tokens of the first chat are not for the second one, which computes its whole prompt. If the compaction leaves
    the system prompt as it is, the second chat goes on from there: more than half of the first chat stays in the slot, so only
    its last user message, which the second chat does not have, tells the server to save it. In both cases it comes back with
    its compacted tokens and goes on as if the other chat was never there."""
    global server
    preset = getattr(ServerPreset, model)()
    server.model_hf_repo = preset.model_hf_repo
    server.model_hf_file = preset.model_hf_file
    server.n_slots = 1
    server.n_ctx = 4096
    server.n_batch = server.n_ubatch = 512
    server.jinja = True
    server.start()
    system = "One day a little girl went to the park with her mom and saw a big red ball. " * 50
    first  = "The first story is about a happy dog. " + "The dog liked to run and jump and play in the sun all day long. " * 40
    second = "The other story is about a sad cat. " + "The cat did not want to go home and hid under the old green bed. " * 40

    def chat(*messages: str):
        res = server.make_request("POST", "/v1/chat/completions", data={
            "messages": [{"role": "system", "content": system}] +
                        [{"role": ["user", "assistant"][i % 2], "content": text} for i, text in enumerate(messages)],
            "max_tokens": 16,
            "ignore_eos": True,
            "logprobs": True,
        })
        assert res.status_code == 200, res.body
        choice = res.body["choices"][0]
        logprobs = [token["logprob"] for token in choice["logprobs"]["content"]]
        return choice["message"]["content"], logprobs, res.body["timings"]["cache_n"], n_compacted(0)

    def tokenize(user: str) -> list[int]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = server.make_request("POST", "/apply-template", data={"messages": messages}).body["prompt"]
        return server.make_request("POST", "/tokenize", data={"content": text, "parse_special": True}).body["tokens"]

    n_same = len(os.path.commonprefix([tokenize(first), tokenize(second)]))
    assert n_same > 900
    n_system = n_same if keep_system else 0

    def two_turns(compacted: bool, other: bool):
        assert server.make_request("POST", "/slots/0?action=erase").status_code == 200
        answer, _, n_cached, _ = chat(first)
        assert n_cached == 0
        if compacted:
            compact(0, p0=n_system)
        if other:
            _, _, n_cached, n_replaced = chat(second)
            assert n_replaced == 0
            log = read_log()
            if keep_system:
                # these models go back to a checkpoint
                assert 0 < n_cached <= n_system
                f_keep = float(re.findall(r"f_keep = ([0-9.]+)\n", log)[-1])
                assert 0.5 < f_keep < 0.8, "this chat is saved by another rule, or not at all"
            else:
                assert n_cached == 0
                assert "only the first 0 of its" in log
        return chat(first, answer, "And then?")

    def max_diff(a: list[float], b: list[float]) -> float:
        assert len(a) == len(b) == 16
        return max(abs(x - y) for x, y in zip(a, b))

    # the last one fills the prompt cache
    full  = two_turns(compacted=False, other=False)
    alone = two_turns(compacted=True,  other=False)
    again = two_turns(compacted=True,  other=True)
    assert alone[2] > 1500 and alone[3] > 1500 - n_system
    assert (again[0], again[2], again[3]) == (alone[0], alone[2], alone[3])
    assert max_diff(again[1], alone[1]) < 1e-3
    # the replaced tokens matter for this chat, otherwise the check above proves nothing
    assert max_diff(full[1], alone[1]) > 1e-2


def test_decisions_and_compacted_slots():
    """A decision is an answer about its whole prompt, not the next turn of a chat. It does not continue from compacted tokens,
    not even its own ones: those that are in its slot, those that come back from the prompt cache, and those of a chat in
    the slot next to it do not change the answer."""
    global server
    preset = ServerPreset.tinydecision("granite-switch")  # makes decisions and text
    server.model_hf_repo = preset.model_hf_repo
    server.model_hf_file = None
    server.n_ctx = 4096
    server.n_batch = server.n_ubatch = 1024
    server.cache_ram = 100  # not on by default for this kind of model
    server.start()

    def decide(ticket: str) -> tuple[list[float], int]:
        """the probabilities and the number of prompt tokens that were not computed"""
        n_cached = get_metric("prompt_tokens_cached_total")
        res = server.make_request("POST", "/v1/systemone", data={
            "state": ticket * 20,
            "questions": {"route": {"type": "choice", "instructions": "Which team should handle this?",
                                    "criteria": {"billing": "payments and refunds", "shipping": None, "technical": None}}},
        })
        assert res.status_code == 200, res.body
        return list(res.body["answers"]["route"]["probabilities"].values()), int(get_metric("prompt_tokens_cached_total") - n_cached)

    def slot_of_last_task() -> int:
        res = server.make_request("GET", "/slots")
        assert res.status_code == 200
        return max(res.body, key=lambda slot: slot.get("id_task", -1))["id"]

    def assert_same(result, want, n_cached: int = 0):
        assert max(abs(a - b) for a, b in zip(result[0], want[0])) < 1e-5
        assert result[1] == n_cached

    ticket = "I was charged twice for my order last week and nobody has replied. "
    want = decide(ticket)
    assert want[1] == 0
    n_shared = decide(ticket)[1]
    assert n_shared > 400, "a decision reuses its prompt if the slot is not compacted"

    # its own prompt, compacted
    id_slot = slot_of_last_task()
    compact(id_slot)
    assert_same(decide(ticket), want)
    assert slot_of_last_task() == id_slot and n_compacted(id_slot) == 0
    assert_same(decide(ticket), want, n_shared)

    # the same from the prompt cache: other prompts take both slots in between
    compact(id_slot)
    for i in range(2):
        complete(make_prompt(3 + 2 * i), id_slot=i, n_predict=0)
    assert "saving prompt with length" in read_log()
    assert_same(decide(ticket), want)
    assert n_compacted(slot_of_last_task()) == 0

    # a compacted chat is in the slot next to it
    prompt = make_prompt(3)

    def compacted_chat():
        complete(prompt, id_slot=0, cache_prompt=False, n_predict=0)
        compact(0)

    tickets = [ticket, "The app crashes every time I open the settings page. "]
    alone = [want[0], decide(tickets[1])[0]]

    def check(n: int):
        probs, _ = decide(tickets[n % 2])
        assert max(abs(a - b) for a, b in zip(probs, alone[n % 2])) < 1e-4

    run_next_to_compacted_chat(compacted_chat, prompt, check, 6, same=1e-4)


@pytest.mark.parametrize("model,reason", [("mamba2-dense", "no_kv_cache"), ("deepseek32-moe", "no_kv_cache"), ("deepseek2-moe", "k_only_cache")])
def test_model_that_cannot_be_compacted(model: str, reason: str):
    """It is no fault of the server (500, try again), the answer says that and why, and the conversation goes on."""
    global server
    server.model_hf_repo = server.model_hf_file = None
    server.model_file = generated_model(f"{model}.gguf")
    server.n_ctx, server.n_slots = 256, 1
    server.start()
    prompt = [5 + (i * 7) % 110 for i in range(100)]
    complete(prompt, n_predict=1)
    res = server.make_request("POST", "/compact", data={"id_slot": 0, "ratio": 2.0})
    assert res.status_code == 501, res.body
    assert res.body["error"]["type"] == "not_supported_error"
    assert res.body["error"]["message"] == f"Compaction not supported: {reason}"
    assert server.make_request("GET", "/props").body["modelai"]["capabilities"]["compacted_prefix"]["available"] is False
    assert complete(prompt + [7] * 10, n_predict=1)["timings"]["cache_n"] >= len(prompt)
