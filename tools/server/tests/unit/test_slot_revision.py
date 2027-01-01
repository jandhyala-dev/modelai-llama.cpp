"""slot_revision: the final result of a request names the state that it left in its slot. /compact and the slot actions (save,
restore, erase) take this name and act on exactly this state. If the slot has any other state, they answer 409 and change nothing.
Without a name they act on whatever the slot holds, so a client that comes late can compact, save or overwrite the conversation
of another one."""
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
from utils import *

server = ServerPreset.tinyllama2()

ACTIONS = ["compact", "save", "restore", "erase"]


@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.n_ctx = 2048
    server.temperature = 0.0
    server.no_cache_idle_slots = True  # an idle slot keeps its cells
    server.server_slots = True
    server.server_metrics = True
    server.endpoint_compact = True
    server.slot_save_path = str(tmp_path)
    yield
    server.stop()


# the prompts of different seeds have the same length and nothing in common
def make_prompt(seed: int, n: int = 128) -> list[int]:
    return [10 + seed] + [30 + (i * (2 * seed + 7) + seed) % 450 for i in range(n - 1)]


def complete(prompt, n_predict=8, **kwargs):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "cache_prompt": True, "return_tokens": True, "ignore_eos": True, "n_predict": n_predict, **kwargs})
    assert res.status_code == 200, res.body
    return res.body


def talk(prompt, id_slot: int, **kwargs) -> str:
    """A turn of a conversation, returns the name of the state that it leaves."""
    info = complete(prompt, id_slot=id_slot, **kwargs)["modelai"]
    assert info["id_slot"] == id_slot
    return info["slot_revision"]


def act(action: str, id_slot: int | str | None = None, timeout: float | None = None, **data):
    path = f"/slots/{id_slot}?action={action}"
    if action == "compact":
        path, data = "/compact", {"method": "select", "ratio": 2.0, **data}
        if id_slot is not None:
            data["id_slot"] = id_slot
    elif action in ("save", "restore"):
        data = {"filename": "conversation.bin", **data}
    return server.make_request("POST", path, data=data, **({} if timeout is None else {"timeout": timeout}))


def slots() -> list[dict]:
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    return res.body


def revision(id_slot: int) -> str:
    return slots()[id_slot]["slot_revision"]


def read_file(name: str) -> bytes:
    with open(os.path.join(server.slot_save_path, name), "rb") as f:
        return f.read()


def snapshot(id_slot: int):
    """Everything that a slot holds: its name, its numbers, and the bytes of its state."""
    res = act("save", id_slot, filename=f"snapshot-{id_slot}.bin")
    assert res.status_code == 200, res.body
    slot = slots()[id_slot]
    return slot["slot_revision"], slot["kv"], read_file(f"snapshot-{id_slot}.bin")


def assert_refused(res, *names: str):
    """names: revisions that the client must not learn from the answer"""
    assert res.status_code == 409, res.body
    assert res.body["error"]["code"] == 409
    assert res.body["error"]["type"] == "slot_revision_mismatch_error"
    for name in names:
        assert name not in json.dumps(res.body)


@pytest.mark.parametrize("kv_unified", [False, True])
@pytest.mark.parametrize("action", ACTIONS)
def test_the_conversation_of_another_client_is_not_touched(action: str, kv_unified: bool):
    """Another conversation with as many tokens takes the slot before the first client acts on it."""
    global server
    server.kv_unified = kv_unified
    server.start()
    first = talk(make_prompt(1), 0)
    if action == "restore":
        assert act("save", 0, filename="conversation.bin", slot_revision=first).status_code == 200
    second = talk(make_prompt(2), 0)
    other  = talk(make_prompt(3), 1)
    assert len({first, second, other}) == 3
    before = [snapshot(0), snapshot(1)]
    files  = sorted(os.listdir(server.slot_save_path))

    # the name that the first client has, and the name of the state in the other slot
    for name in (first, other):
        assert_refused(act(action, 0, slot_revision=name), second, *({first, other} - {name}))
    assert [snapshot(0), snapshot(1)] == before
    assert sorted(os.listdir(server.slot_save_path)) == files

    # the client whose conversation is there can act on it
    res = act(action, 0, slot_revision=second)
    assert res.status_code == 200, res.body
    assert res.body["id_slot"] == 0
    assert res.body["slot_revision"] == revision(0)
    assert (res.body["slot_revision"] == second) == (action == "save")
    if action == "compact":
        assert res.body["applied"] is True
    elif action == "save":
        assert read_file("conversation.bin") == before[0][2]
    else:
        assert snapshot(0)[1:] != before[0][1:]
    assert snapshot(1) == before[1]


def test_without_a_name_the_late_client_hits_the_other_conversation():
    """What the name is for. This is how these requests have always worked, and they still do."""
    global server
    server.start()
    talk(make_prompt(1), 0)
    second = talk(make_prompt(2), 0)
    res = act("compact", 0)
    assert res.status_code == 200 and res.body["applied"] is True
    assert revision(0) != second  # the client of the second conversation can tell
    assert_refused(act("compact", 0, slot_revision=second))


def test_the_same_prompt_again_is_another_state():
    """Same tokens, same length, same slot: the state in between can have been compacted, or can be of another client."""
    global server
    server.start()
    names = [talk(make_prompt(1), 0) for _ in range(3)]
    assert len(set(names)) == 3
    before = snapshot(0)
    for name in names[:2]:
        for action in ("compact", "save", "erase"):
            assert_refused(act(action, 0, slot_revision=name), names[2])
    assert snapshot(0) == before
    assert before[0] == names[2]


def test_compact_finds_the_slot_of_the_name():
    global server
    server.start()
    talk(make_prompt(1), 0)
    name = talk(make_prompt(2), 1)
    before = snapshot(0)

    # the wrong slot for the name, and a name that nothing has
    assert_refused(act("compact", 0, slot_revision=name))
    assert_refused(act("compact", slot_revision="0123456789abcdef-1"))
    # no slot has the number -1, and without a name it is not a question for one
    res = act("compact", -1)
    assert res.status_code == 400 and "Invalid slot ID" in res.body["error"]["message"]
    assert [snapshot(0), revision(1)] == [before, name]

    # slot 0 is the default without a name, not with one
    res = act("compact", slot_revision=name)
    assert res.status_code == 200, res.body
    assert (res.body["id_slot"], res.body["applied"]) == (1, True)
    assert slots()[1]["kv"]["active_n_kv_compacted"] > 0
    assert snapshot(0) == before

    res = act("compact")
    assert (res.status_code, res.body["id_slot"]) == (200, 0)


def test_every_change_gets_a_new_name():
    global server
    server.start()
    old = [revision(0), revision(1)]
    assert old[0] != old[1]

    def new_name(name: str):
        assert name == revision(0)
        assert name not in old
        for before in old:
            assert_refused(act("erase", 0, slot_revision=before), name)
        old.append(name)
        return name

    def ok(res, name: str | None = None):
        assert res.status_code == 200, res.body
        assert name is None or res.body["slot_revision"] == name, "the state is the same, its name is not"
        return res.body

    name = new_name(talk(make_prompt(1), 0))
    # nothing changes: a save, and a compaction that has nothing to do
    ok(act("save", 0, slot_revision=name), name)
    body = ok(act("compact", 0, slot_revision=name, target_tokens=4000), name)
    assert (body["applied"], body["outcome"]) == (False, "target_not_smaller")

    name = new_name(ok(act("compact", 0, slot_revision=name))["slot_revision"])
    body = ok(act("compact", 0, slot_revision=name), name)
    assert (body["applied"], body["outcome"]) == (False, "already_compacted")
    ok(act("save", 0, slot_revision=name, filename="compacted.bin"), name)

    name = new_name(talk(make_prompt(1) + [7, 8, 9], 0))
    name = new_name(ok(act("restore", 0, slot_revision=name, filename="compacted.bin"))["slot_revision"])
    assert slots()[0]["kv"]["active_n_kv_compacted"] > 0
    name = new_name(ok(act("erase", 0, slot_revision=name))["slot_revision"])
    # also of an empty slot
    name = new_name(ok(act("erase", 0, slot_revision=name))["slot_revision"])
    name = new_name(talk(make_prompt(1), 0, cache_prompt=False))

    # a restore that fails leaves an empty slot
    res = act("restore", 0, slot_revision=name, filename="missing.bin")
    assert res.status_code == 400
    assert slots()[0]["kv"]["logical_tokens"] == 0
    new_name(revision(0))


def test_a_compaction_that_fails_gets_a_new_name(monkeypatch):
    """Some methods decode, so a compaction that fails on its way can have changed the slot."""
    global server
    monkeypatch.setenv("LLAMA_COMPACT_ALLOWED_METHODS", "self_study")
    server.kv_unified = True
    server.n_ctx = 512
    server.start()
    # the prompts fill the cache, there is no cell for the text that self_study generates
    talk(make_prompt(2, 384), 0, n_predict=0)
    name = talk(make_prompt(1), 1, n_predict=0)
    res = act("compact", 1, slot_revision=name, method="self_study")
    assert res.status_code == 500, res.body
    assert_refused(act("save", 1, slot_revision=name))
    # a request that is refused before that changes nothing
    name = talk(make_prompt(1), 1, n_predict=0)
    for data in ({"method": "select"}, {"method": "self_study", "ratio": 0.5}, {"method": "self_study", "p0": 5000}):
        res = act("compact", 1, slot_revision=name, **data)
        assert res.status_code == 400, res.body
    assert act("save", 1, slot_revision=name).status_code == 200


def test_a_request_that_fails_at_its_start_gets_a_new_name():
    """It can have moved the conversation out of the slot before it failed."""
    global server
    server.n_slots = 1
    server.start()
    name = talk(make_prompt(1), 0)
    res = server.make_request("POST", "/completion", data={
        "prompt": make_prompt(2), "id_slot": 0, "n_predict": 4, "grammar": "root ::= undefined-rule"})
    assert res.status_code == 400, res.body
    for action in ("compact", "save", "erase"):
        assert_refused(act(action, 0, slot_revision=name))


@pytest.mark.parametrize("n_cmpl", [1, 2])
def test_a_request_that_fails_after_it_loaded_another_conversation(n_cmpl: int):
    """The prompt cache gives the slot the conversation that fits the request, then the request fails. With two answers the second one
    fails first, and the slot of the first one is never launched: only the load itself can give it a new name."""
    global server
    server.start()
    first = talk(make_prompt(1), 0)
    assert act("save", 0, filename="first.bin", slot_revision=first).status_code == 200
    second = talk(make_prompt(2), 0)  # the first conversation is in the prompt cache now
    assert act("save", 0, filename="second.bin", slot_revision=second).status_code == 200
    assert read_file("first.bin") != read_file("second.bin")

    res = server.make_request("POST", "/completion", data={
        "prompt": make_prompt(1) + [7, 8, 9], "id_slot": 0, "n_cmpl": n_cmpl, "n_predict": 4, "grammar": "root ::= undefined-rule"})
    assert res.status_code == 400, res.body
    before = snapshot(0)
    assert before[2] == read_file("first.bin"), "the slot does not hold the first conversation"

    for action in ACTIONS:
        for name in (first, second):
            assert_refused(act(action, 0, slot_revision=name), before[0])
    assert snapshot(0) == before


def test_a_restart_makes_all_names_invalid():
    global server
    server.start()
    names = [talk(make_prompt(1), 0), talk(make_prompt(2), 1)]
    server.stop()
    server.start()
    again = [talk(make_prompt(1), 0), talk(make_prompt(2), 1)]
    assert not set(names) & set(again), "the same requests in a new process"
    before = [snapshot(0), snapshot(1)]
    for id_slot in range(2):
        for action in ("compact", "save", "erase"):
            assert_refused(act(action, id_slot, slot_revision=names[id_slot]), again[id_slot])
    assert [snapshot(0), snapshot(1)] == before


def test_a_sleep_makes_all_names_invalid():
    """The sleeping server drops the slots and creates new ones when a request comes, here the one with the old name."""
    global server
    server.sleep_idle_seconds = 1
    server.start()
    names = [revision(0), revision(1), talk(make_prompt(1), 0), talk(make_prompt(2), 1)]
    for _ in range(100):
        if server.make_request("GET", "/props").body["is_sleeping"]:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the server does not sleep")
    assert_refused(act("save", 0, slot_revision=names[2]))
    assert not os.path.exists(os.path.join(server.slot_save_path, "conversation.bin"))
    now = [revision(0), revision(1)]
    assert len(set(names + now)) == 6


def test_an_idle_slot_that_moved_to_the_prompt_cache():
    """With a unified cache, a new request moves the idle slots to the prompt cache: a save would then write an empty state."""
    global server
    server.kv_unified = True
    server.no_cache_idle_slots = False
    server.start()
    name = talk(make_prompt(1), 0)
    talk(make_prompt(2), 1)
    assert slots()[0]["kv"]["logical_tokens"] == 0
    for action in ("compact", "save", "erase"):
        assert_refused(act(action, 0, slot_revision=name))
    assert not os.path.exists(os.path.join(server.slot_save_path, "conversation.bin"))

    # the next turn brings the conversation back, and has a name for it
    res = complete(make_prompt(1) + [7, 8, 9], id_slot=0)
    assert res["timings"]["cache_n"] > 0
    assert act("save", 0, slot_revision=res["modelai"]["slot_revision"]).body["n_saved"] == res["tokens_cached"]


# --- operations that wait for a running request


def get_metric(name: str) -> float:
    for line in server.make_request("GET", "/metrics").body.splitlines():
        if line.startswith(f"llamacpp:{name} "):
            return float(line.split(" ")[1])
    raise AssertionError(f"metric not found: {name}")


def wait_until(condition, what: str):
    end = time.time() + 20
    while not condition():
        assert time.time() < end, what
        time.sleep(0.002)


def is_processing(id_slot: int) -> bool:
    return slots()[id_slot]["is_processing"]


@contextmanager
def running_request(prompt: list[int], id_slot: int):
    """A request that writes until the end of the block, however slow this client is. The server needs --context-shift for it."""
    stream = server.make_stream_request("POST", "/completion", data={
        "prompt": prompt, "id_slot": id_slot, "n_predict": 10**9, "ignore_eos": True, "stream": True})
    assert not next(stream)["stop"]
    try:
        yield stream
    finally:
        stream.close()


@pytest.mark.parametrize("action", ACTIONS)
def test_an_old_name_is_refused_while_the_next_request_runs(action: str):
    """The answer does not wait for the end of the request that took the slot."""
    global server
    server.enable_ctx_shift = True
    server.start()
    name = talk(make_prompt(1), 0)
    assert act("save", 0, slot_revision=name).status_code == 200
    with running_request(make_prompt(2), 0) as stream:
        assert_refused(act(action, 0, slot_revision=name, timeout=20))
        assert is_processing(0)
        assert not next(stream)["stop"]


def test_an_operation_that_waits_is_checked_when_it_runs():
    """/slots names the state that a running request will leave. An operation with this name waits for the request. If another
    one gets the slot first, the operation finds a state with another name."""
    global server
    server.enable_ctx_shift = True
    server.start()
    prompt = make_prompt(2)

    # nothing in between: it acts on the state that the request leaves
    waited = False
    for _ in range(10):
        with ThreadPoolExecutor(2) as pool:
            running = pool.submit(complete, prompt, n_predict=400, id_slot=0)
            wait_until(lambda: running.done() or is_processing(0), "the request does not start")
            name = revision(0)
            saving = pool.submit(act, "save", 0, slot_revision=name)
            while not waited and not saving.done():
                waited = get_metric("requests_deferred") == 1
        res, body = saving.result(), running.result()
        assert res.status_code == 200, res.body
        assert name == body["modelai"]["slot_revision"] == res.body["slot_revision"]
        assert res.body["n_saved"] == body["tokens_cached"]
        if waited:
            break  # once is enough, unless the operation comes too late
    assert waited, "the operation never had to wait"

    # the file of another conversation: a save must not replace it, a restore must not bring it into the slot
    talk(make_prompt(4), 1)
    assert act("save", 1).status_code == 200
    saved = read_file("conversation.bin")
    # another request for this slot waits too. It goes first when the slot is free (server_queue::pop_deferred_tasks)
    for action in ACTIONS:
        with ThreadPoolExecutor(2) as pool:
            with running_request(prompt, 0):
                name = revision(0)
                waiting = pool.submit(act, action, 0, slot_revision=name)
                wait_until(lambda: get_metric("requests_deferred") == 1, "the operation does not wait")
                following = pool.submit(complete, make_prompt(3), n_predict=100, id_slot=0)
                wait_until(lambda: get_metric("requests_deferred") == 2, "the second request does not wait")
            body = following.result()
            assert_refused(waiting.result(), body["modelai"]["slot_revision"])
        slot = slots()[0]
        assert slot["slot_revision"] == body["modelai"]["slot_revision"] != name
        assert slot["kv"]["logical_tokens"] == body["tokens_cached"]
        assert slot["kv"]["active_n_kv_compacted"] == 0
        assert read_file("conversation.bin") == saved


@pytest.mark.parametrize("with_name", [True, False])
def test_clients_that_share_the_slots(with_name: bool):
    """Six conversations take turns in two slots. After each turn, its client compacts or saves it, sometimes too late. With the
    name of the state, a client never gets the conversation of another one, only the answer that its own is gone. Without the
    name, it does: this shows that the test can tell the difference."""
    global server
    server.start()
    start   = time.time()
    counts  = {"ok": 0, "refused": 0, "wrong": 0}
    wrong   = []
    lock    = threading.Lock()

    def reached() -> bool:
        return counts["ok"] > 20 and counts["refused"] > 5 if with_name else counts["wrong"] > 0

    def goes_on() -> bool:
        seconds = time.time() - start
        return seconds < 60 and (not reached() or (with_name and seconds < 6))  # on a busy machine most operations come too late

    def client(i: int):
        rng = random.Random(i)
        n = 100 + 7 * i  # every conversation has a length of its own
        k = 0
        while goes_on():
            k += 1
            prompt = make_prompt(i, n)
            info   = complete(prompt, n_predict=1)
            where  = info["modelai"]
            if rng.random() < 0.5:
                time.sleep(rng.random() * 0.01)
            data = {"slot_revision": where["slot_revision"]} if with_name else {}
            if rng.random() < 0.5:
                name = f"{i}-{k}.bin"
                res  = act("save", where["id_slot"], filename=name, **data)
                if res.status_code == 200:
                    tokens = b"".join(t.to_bytes(4, "little") for t in prompt)
                    result = "ok" if tokens in read_file(name) and res.body["n_saved"] == n else "wrong"
                    os.remove(os.path.join(server.slot_save_path, name))
            else:
                res = act("compact", where["id_slot"], **data)
                if res.status_code == 200:
                    result = "ok" if res.body["logical_tokens_before"] == n else "wrong"
                elif not with_name:
                    result = "refused"  # e.g. the slot is empty
            if with_name and res.status_code != 200:
                assert_refused(res)
                result = "refused"
            with lock:
                counts[result] += 1
                if result == "wrong":
                    wrong.append((n, res.body))

    with ThreadPoolExecutor(6) as pool:
        for f in [pool.submit(client, i) for i in range(6)]:
            f.result()
    print(counts)
    if with_name:
        assert wrong == []
    assert reached(), "the test does not reach both cases"


# --- the format of the answers and of the requests

MESSAGES = [{"role": "user", "content": "Tell me a story about a cat."}]

FORMATS = {
    "native":      ("/completion",          {"prompt": "Once upon a time", "n_predict": 8}),
    "completions": ("/v1/completions",      {"prompt": "Once upon a time", "max_tokens": 8}),
    "chat":        ("/v1/chat/completions", {"messages": MESSAGES, "max_tokens": 8}),
    "responses":   ("/v1/responses",        {"input": "Tell me a story about a cat.", "max_output_tokens": 8}),
    "messages":    ("/v1/messages",         {"messages": MESSAGES, "max_tokens": 8}),
}


@pytest.mark.parametrize("stream", ["no", "yes", "with usage"])
@pytest.mark.parametrize("name", FORMATS)
def test_every_final_result_names_the_state(name: str, stream: str):
    global server
    server.jinja = True
    server.start()
    talk(make_prompt(1), 0)  # so the request goes to slot 1
    path, data = FORMATS[name]
    if stream == "no":
        res = server.make_request("POST", path, data=data)
        assert res.status_code == 200, res.body
        info = res.body["modelai"]
    else:
        data = {**data, "stream": True}
        if stream == "with usage":
            data["stream_options"] = {"include_usage": True}
        events = list(server.make_stream_request("POST", path, data=data))
        with_info = [i for i, event in enumerate(events) if "modelai" in event]
        # the last event with content for the client. The messages format has a message_stop after it
        assert with_info == [len(events) - (2 if name == "messages" else 1)]
        info = events[with_info[0]]["modelai"]
        assert "timings" in events[with_info[0]]
    assert info == {"id_slot": 1, "slot_revision": revision(1)}
    res = act("compact", slot_revision=info["slot_revision"])
    assert (res.status_code, res.body["id_slot"]) == (200, 1), res.body


def test_several_completions_of_one_request():
    """The first completion keeps its slot, the others are gone when the request ends."""
    global server
    server.jinja = True
    server.start()
    res = server.make_request("POST", "/v1/chat/completions", data={"messages": MESSAGES, "max_tokens": 8, "n": 2})
    assert res.status_code == 200 and len(res.body["choices"]) == 2
    info = res.body["modelai"]
    n = [slot["kv"]["logical_tokens"] for slot in slots()]
    assert n[info["id_slot"]] > 0 and n[1 - info["id_slot"]] == 0
    assert act("save", info["id_slot"], slot_revision=info["slot_revision"]).body["n_saved"] == n[info["id_slot"]]

    first, second = sorted(complete(make_prompt(1), n_cmpl=2), key=lambda r: r["index"])
    assert act("save", first["modelai"]["id_slot"], slot_revision=first["modelai"]["slot_revision"]).status_code == 200
    assert_refused(act("save", second["modelai"]["id_slot"], slot_revision=second["modelai"]["slot_revision"]))


def test_response_fields_can_pick_the_name():
    global server
    server.start()
    res = complete(make_prompt(1), id_slot=1, response_fields=["content", "modelai/slot_revision"])
    assert set(res) == {"content", "modelai/slot_revision"}
    assert res["modelai/slot_revision"] == revision(1)


@pytest.mark.parametrize("action", ACTIONS)
def test_values_that_are_no_name(action: str):
    """A request that has the field asks for the check, also if the client has nothing to put there."""
    global server
    server.start()
    talk(make_prompt(1), 0)
    assert act("save", 0).status_code == 200
    before = snapshot(0)
    for value in (None, "", 0, 1.5, True, [], {}, [before[0]]):
        res = act(action, 0, slot_revision=value)
        assert res.status_code == 400, (value, res.body)
        assert "slot_revision" in res.body["error"]["message"]
    for value in (before[0].upper(), before[0] + " ", " ", "0", before[0] + "\0", before[0][:-1], "é" * 3000):
        if value != before[0]:
            assert_refused(act(action, 0, slot_revision=value), before[0])
    assert snapshot(0) == before


def test_a_slot_number_that_is_no_number():
    """It must not end up as slot 0: this is the conversation of somebody."""
    global server
    server.start()
    talk(make_prompt(1), 0)
    talk(make_prompt(2), 1)
    before = [snapshot(0), snapshot(1)]
    for value in ("1", "", 1.5, 1.0, True, [1], {}):
        res = act("compact", value)
        assert res.status_code == 400, (value, res.body)
        assert "id_slot" in res.body["error"]["message"]
    for value in (2, -2, 2**31, 2**32, 2**32 + 1, 2**63, 2**64 - 1, -2**31 - 1, -2**63):
        res = act("compact", value)
        assert res.status_code == 400, (value, res.body)
        assert "Invalid slot ID" in res.body["error"]["message"]
    for body in ("[]", "null", '"text"', "7", "", "{"):
        res = requests.post(server.make_url("/compact"), data=body, headers={"Content-Type": "application/json"})
        assert res.status_code == 400, (body, res.text)
    for value in ("0abc", "0.9", "1e0", "0x0", "+0", "-0", "-1", "%200", "0%20", "%00", "2", "4294967296", "9" * 30):
        for action in ("save", "restore", "erase"):
            for data in ({}, {"slot_revision": before[0][0]}):
                res = act(action, value, filename="snapshot-0.bin", **data)
                assert res.status_code == 400, (action, value, res.body)
                assert "Invalid slot ID" in res.body["error"]["message"]
    # -1 is "any slot" for a completion. With a name it is the slot that has it, without one there is no such slot
    res = act("compact", -1, slot_revision=before[1][0], target_tokens=4000)
    assert (res.status_code, res.body["id_slot"], res.body["applied"]) == (200, 1, False)
    assert act("compact", 2**64 - 1, slot_revision=before[1][0]).status_code == 400
    assert [snapshot(0), snapshot(1)] == before


def test_erase_with_and_without_a_body():
    global server
    server.start()
    url = server.make_url("/slots/0?action=erase")
    for body in ("", "{}", "null", '{"other": 1}'):
        talk(make_prompt(1), 0)
        res = requests.post(url, data=body)
        assert res.status_code == 200, (body, res.text)
        assert res.json()["n_erased"] > 0
    # half of a request can be one with a name, and so can a request of another form
    name = talk(make_prompt(1), 0)
    for body in ('{"slot_revision": "0123', '"0123456789abcdef-1"', '["0123456789abcdef-1"]', '[{"slot_revision": "0123456789abcdef-1"}]', "[]", "0"):
        assert requests.post(url, data=body).status_code == 400, body
    assert act("save", 0, slot_revision=name).body["n_saved"] > 0


def test_props_tell_that_the_check_is_there():
    """An older server ignores the field, so a client has to ask first."""
    global server
    server.start()
    res = server.make_request("GET", "/props")
    assert res.body["modelai"]["capabilities"]["features"]["slot_revision"] is True
    assert res.body["modelai"]["contract"]["contract_version"] == "0.2.0"
