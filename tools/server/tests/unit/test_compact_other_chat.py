"""The compacted tokens of a slot are a lossy copy of its text, so only the conversation that was compacted goes on from them: a
request that begins with all of its messages, or with its whole text. Another prompt with the same start did not ask to drop a part
of it: it can have the tokens before the compacted range, computes the others, and gets the answer of a server that has never seen
the first conversation. Every way that brings the state of a slot to a request has a test here: the slot itself, the prompt cache in
RAM and on disk, a slot file, a copy between two slots. tests/test-server-component.cpp has the rule alone."""
import http.client
import json
import os
import re
import struct
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from utils import *

server = ServerPreset.tinyllama2()

N_SAME = 256  # tokens shared by the prompts, the least that a busy slot shares with another request
N_OWN  = 100  # tokens of each prompt after the shared part


@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.n_ctx = 2048
    server.n_batch = 512
    server.temperature = 0.0
    server.cache_ram = 0
    server.server_slots = True
    server.server_metrics = True
    server.endpoint_compact = True
    server.slot_save_path = str(tmp_path)
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    server.stop()
    os.remove(server.log_path)


# the vocabulary has 512 tokens, the first n_same tokens do not depend on the seed
def make_prompt(seed: int, n_same: int = N_SAME, n_own: int = N_OWN) -> list[int]:
    same = [10 + (i * 7) % 200 for i in range(n_same)]
    own  = [300 + (i * seed + seed) % 200 for i in range(n_own)]
    return same + own


def complete(prompt, **kwargs):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "cache_prompt": True,
        "return_tokens": True,
        "ignore_eos": True,
        "n_predict": 8,
        "n_probs": 4,
        **kwargs,
    })
    assert res.status_code == 200, res.body
    return res.body


def reference(prompt, **kwargs):
    """The answer without anything from before. It leaves the prompt in the slot, so take it before the conversation starts."""
    res = complete(prompt, cache_prompt=False, **kwargs)
    assert res["timings"]["cache_n"] == 0
    return res


def max_diff(a, b) -> float:
    """The largest difference of the log probabilities of all generated tokens. A token that only one of the two lists has counts with
    the last value of the other one: at the end of a list two tokens with nearly the same probability can change places."""
    a, b = ([{t["id"]: t["logprob"] for t in token["top_logprobs"]} for token in res["completion_probabilities"]] for res in (a, b))
    assert len(a) == len(b) > 0
    return max(abs(x.get(id, min(x.values())) - y.get(id, min(y.values()))) for x, y in zip(a, b) for id in x.keys() | y.keys())


SAME  = 5e-2  # the same tokens in other batches differ by less than 1e-3 here
OTHER = 1.0   # and an answer to a text without its dropped tokens by more than 3


def compact(id_slot: int = 0, ratio: float = 4.0, **kwargs):
    res = server.make_request("POST", "/compact", data={"id_slot": id_slot, "ratio": ratio, **kwargs})
    assert res.status_code == 200, res.body
    assert res.body["applied"] is True, res.body
    return res.body


def n_replaced(id_slot: int = 0) -> int:
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    return next(slot for slot in res.body if slot["id"] == id_slot)["kv"]["active_n_kv_compacted"]


def slot_action(action: str, filename: str = "slot.bin", id_slot: int = 0):
    res = server.make_request("POST", f"/slots/{id_slot}?action={action}", data={"filename": filename})
    assert res.status_code == 200, res.body
    return res.body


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


def test_props_tell_that_the_rule_is_there():
    """An older server has the same contract version and the flag slot_revision, so a client needs a flag for this rule."""
    server.start()
    res = server.make_request("GET", "/props")
    assert res.body["modelai"]["capabilities"]["features"]["compaction_per_conversation"] is True


@pytest.mark.parametrize("reclaim", [True, False])
@pytest.mark.parametrize("n_same", [40, 200, 330])  # among the tokens that are kept, among those that are dropped, behind the range
def test_another_prompt_computes_its_text(n_same: int, reclaim: bool):
    global server
    server.start()
    first = make_prompt(3)
    other = first[:n_same] + make_prompt(5, 0, 356 - n_same)
    want  = reference(other)

    complete(first, cache_prompt=False, n_predict=0)
    assert compact(live_suffix_tokens=56, reclaim=reclaim)["range"] == {"p0": 0, "p1": 300}  # the first 75 are kept
    res = complete(other)
    assert res["timings"]["cache_n"] == 0
    assert max_diff(res, want) < SAME
    assert n_replaced() == 0

    # it is a prompt like any other now, which can be compacted itself. Then the first one has to compute its text
    n_range = compact(live_suffix_tokens=56)["range"]["p1"]
    assert n_range == len(other) + 8 - 1 - 56
    assert complete(other + [450, 451, 452])["timings"]["cache_n"] == len(other)
    assert n_replaced() == n_range
    assert complete(first)["timings"]["cache_n"] == n_replaced() == 0


@pytest.mark.parametrize("case", ["next turn", "another answer", "the same request"])
def test_the_compacted_conversation_goes_on(case: str):
    global server
    server.start()
    first  = make_prompt(3)
    answer = complete(first, cache_prompt=False)["tokens"]
    prompt, n_cached = {
        "next turn":        (first + answer + [7, 8, 9],     len(first) + len(answer) - 1),  # the last token was never evaluated
        "another answer":   (first + [450, 451] + [7, 8, 9], len(first)),
        "the same request": (first,                          len(first) - 1),                # at least one token is evaluated
    }[case]
    full = reference(prompt)

    complete(first, cache_prompt=False)
    compact()
    res = complete(prompt)
    assert res["timings"]["cache_n"] == n_cached
    assert n_replaced() == n_cached
    assert max_diff(res, full) > OTHER  # the dropped tokens matter, otherwise the tests of this file prove nothing


def use_disk(tmp_path):
    server.cache_ram = 100
    server.cache_disk = str(tmp_path / "cache")
    server.cache_disk_min_tokens = 0
    os.mkdir(server.cache_disk)


@pytest.mark.parametrize("way", ["in the slot", "from a file", "from the file of an older version", "from the disk"])
@pytest.mark.parametrize("end,longer,other", [
    ("she was very hap", "she was very happy", "she was very hot"),  # inside a word
    ("and then he went ", "and then he went home", "and then he was home"),  # after a space
    ("the fox was her", "the fox was here", "the fox was happy"),  # " her" is one token, and " he" + "re" are two
])
def test_text_that_goes_on_with_other_last_tokens(end: str, longer: str, other: str, way: str, tmp_path):
    """The last tokens of a text change when it goes on inside a word, or after a space. It is the same conversation all the same,
    but a text that only differs from it in these last tokens is another one."""
    global server
    if way == "from the disk":
        use_disk(tmp_path)
    server.start()
    story = "Once upon a time there was a little fox who lived under an old tree. " * 8

    def tokenize(text: str) -> list[int]:
        return server.make_request("POST", "/tokenize", data={"content": story + text, "add_special": True}).body["tokens"]

    n_end    = len(tokenize(end))
    n_longer = len(os.path.commonprefix([tokenize(end), tokenize(longer)]))
    n_other  = len(os.path.commonprefix([tokenize(end), tokenize(other)]))
    assert n_end - 8 < n_other <= n_longer < n_end
    want = reference(story + other)

    # the file of an older version does not name the conversation, then it is the text of the slot: here the prompt alone, because the
    # last token of an answer is not in the memory yet
    is_old = way == "from the file of an older version"

    for text, n_cached in [(longer, n_longer), (other, 0)]:
        slot_action("erase")
        complete(story + end, cache_prompt=False, n_predict=1 if is_old else 8)
        compact()
        if way == "from a file" or is_old:
            size = slot_action("save")["n_written"]
            if is_old:
                size -= CHAT_SIZE + LORA_SIZE
                os.truncate(os.path.join(server.slot_save_path, "slot.bin"), size)
            assert slot_action("restore")["n_read"] == size
        elif way == "from the disk":
            server.stop()
            server.start()
        res = complete(story + text)
        assert res["timings"]["cache_n"] == n_replaced() == n_cached
    assert max_diff(res, want) < SAME


@pytest.mark.parametrize("model,last,other_last", [
    ("tinyllama2", 2, "</s>"),       # the end of a text, and a text with its name
    ("tinyllama2", 0, "<unk>"),      # the same for the token of a character that the vocabulary does not have
    ("tinygemma3", 262145, 262146),  # two unused tokens, which have no characters
])
def test_last_tokens_that_are_not_text(model: str, last: int, other_last: int | str):
    """The last tokens are compared by their characters, if they have any."""
    global server
    server.model_hf_repo = getattr(ServerPreset, model)().model_hf_repo
    server.model_hf_file = getattr(ServerPreset, model)().model_hf_file
    server.start()

    def detokenize(tokens: list[int]) -> str:
        return server.make_request("POST", "/detokenize", data={"tokens": tokens}).body["content"]

    if isinstance(other_last, str):
        # after a letter, because the first token of a text begins with a space
        name = server.make_request("POST", "/tokenize", data={"content": "a" + other_last, "parse_special": False}).body["tokens"][1:]
        assert detokenize(name) == detokenize([last]) == other_last
    else:
        assert detokenize([last]) == detokenize([other_last]) == ""
        name = [other_last]
    assert last not in name
    first = make_prompt(3) + [last]
    other = make_prompt(3) + name
    want  = reference(other)

    for prompt, n_cached in [(first, len(first) - 1), (other, 0)]:
        complete(first, cache_prompt=False, n_predict=0)
        compact()
        res = complete(prompt)
        assert res["timings"]["cache_n"] == n_replaced() == n_cached
    assert max_diff(res, want) < SAME


@pytest.mark.parametrize("way", ["in the slot", "from a file", "from the disk"])
def test_prompt_that_took_the_place_of_a_compacted_one(way: str, tmp_path):
    """Another prompt has computed its whole text in a compacted slot. The slot is like any other then: the next turn finds it, a
    slot file and the prompt cache know that it is not compacted, and a compaction is for the new conversation."""
    global server
    server.n_slots = 2
    if way == "from the disk":
        use_disk(tmp_path)
    server.start()
    first, other = make_prompt(3), make_prompt(5)
    complete(first, id_slot=1, cache_prompt=False, n_predict=0)
    compact(1)
    answer = complete(other, id_slot=1)["tokens"]

    if way == "from a file":
        slot_action("save", id_slot=1)
        slot_action("restore", id_slot=1)
        compact(1)
        res = complete(other + [450, 451, 452], id_slot=1)
        assert res["timings"]["cache_n"] == n_replaced(1) == len(other)
    else:
        if way == "from the disk":
            server.stop()
            server.start()
        res = complete(other + answer + [7, 8, 9])
        assert res["timings"]["cache_n"] == len(other) + 8 - 1
        assert way == "from the disk" or res["id_slot"] == 1
        assert n_replaced(res["id_slot"]) == 0


def test_cache_prompt_false_computes_the_whole_text():
    """The way for a request with the messages of a compacted conversation that does not want its compacted tokens."""
    global server
    server.start()
    first = make_prompt(3)
    want  = reference(first)
    compact()
    res = complete(first, cache_prompt=False)
    assert res["timings"]["cache_n"] == n_replaced() == 0
    assert max_diff(res, want) < SAME


def test_compaction_that_does_nothing_keeps_the_conversation():
    """The compacted tokens stay as they are until a request leaves them, a second compaction does nothing. So they are still for
    everything that goes on from the first request, not only for what came after it."""
    global server
    server.start()
    first  = make_prompt(3)
    second = first + complete(first)["tokens"] + make_prompt(7, 0, 100)
    compact()
    assert complete(second)["timings"]["cache_n"] == len(first) + 8 - 1
    res = server.make_request("POST", "/compact", data={"id_slot": 0, "ratio": 4})
    assert (res.status_code, res.body["applied"], res.body["outcome"]) == (200, False, "already_compacted")

    res = complete(first + [450, 451] + [7, 8, 9])
    assert res["timings"]["cache_n"] == n_replaced() == len(first)


def test_prompts_of_one_request():
    """Each prompt of a request is a conversation of its own."""
    global server
    server.start()
    first, other = make_prompt(3), make_prompt(5)
    want = reference(other)

    # the second time, the complete tokens of the other prompt are there for the first one
    for prompts, n_cached in [([first, other], [len(first) - 1, 0]), ([other, first], [0, N_SAME])]:
        complete(first, cache_prompt=False, n_predict=0)
        compact()
        res = complete(prompts)
        assert [r["timings"]["cache_n"] for r in res] == n_cached
        assert max_diff(res[prompts.index(other)], want) < SAME


def test_draft_model():
    """The draft model has complete tokens of the first conversation, and goes back with the slot."""
    global server
    server.model_draft_hf_repo = server.model_hf_repo
    server.spec_type = "draft-simple"
    server.start()
    first, other = make_prompt(3), make_prompt(5)
    want   = reference(other, n_predict=32)
    answer = complete(first, cache_prompt=False)["tokens"]
    compact()
    res = complete(other, n_predict=32)
    assert res["timings"]["cache_n"] == n_replaced() == 0
    assert res["tokens"] == want["tokens"]
    assert res["timings"]["draft_n"] > 0

    complete(first, cache_prompt=False)
    compact()
    res = complete(first + answer + [7, 8, 9], n_predict=32)
    assert res["timings"]["cache_n"] == n_replaced() == len(first) + 8 - 1


def test_tokens_before_the_range_are_for_every_prompt():
    """With p0 at the end of what all prompts share (a system prompt, for example), another prompt goes on from there."""
    global server
    server.start()
    first, other = make_prompt(3), make_prompt(5)
    before = first[:100] + make_prompt(7, 0, N_SAME)  # leaves the first prompt before the range
    want, want_before = reference(other), reference(before)

    for prompt, n_cached, answer in [(other, N_SAME, want), (before, 100, want_before)]:
        complete(first, cache_prompt=False, n_predict=0)
        compact(p0=N_SAME)
        res = complete(prompt)
        assert res["timings"]["cache_n"] == n_cached
        assert n_replaced() == 0
        assert max_diff(res, answer) < SAME

    # two tokens of the range are a part of this prompt too, but they are not for it
    complete(first, cache_prompt=False, n_predict=0)
    compact(p0=N_SAME - 2)
    res = complete(other)
    assert res["timings"]["cache_n"] == N_SAME - 2
    assert max_diff(res, want) < SAME


@pytest.mark.parametrize("kind", ["prompts", "chats"])
@pytest.mark.parametrize("cache", ["ram", "disk"])
def test_two_conversations_take_turns_in_one_slot(cache: str, kind: str, tmp_path):
    """The compacted one is saved when the other one takes the slot, and comes back with its compacted tokens. The other one does
    not take the saved state for itself either. On disk both wait for a new server."""
    global server
    if kind == "chats":
        use_model("granite_switch", "Qwen-QwQ-32B")
    server.cache_ram = 100
    if cache == "disk":
        use_disk(tmp_path)
    server.start()
    if kind == "chats":
        ask = chat
        first, other, next_turn = CHAT, OTHER_CHAT["another last message"], SAME_CHAT["next turn"]
    else:
        ask = complete
        first, other = make_prompt(3), make_prompt(5)
        next_turn = first + complete(first, cache_prompt=False)["tokens"] + [7, 8, 9]
    want = ask(other, cache_prompt=False)
    slot_action("erase")

    def compacted_first():
        n = ask(first, cache_prompt=False)["timings"]["prompt_n"]
        compact()
        return n

    n_first  = compacted_first()
    alone    = ask(next_turn)
    replaced = n_replaced()
    assert replaced == alone["timings"]["cache_n"]
    assert replaced == n_first + 8 - 1 if kind == "prompts" else n_first - 8 < replaced < n_first  # without the start of the reasoning
    slot_action("erase")

    assert compacted_first() == n_first
    if cache == "disk":
        server.stop()  # writes the idle slot to the disk
        assert len([name for name in os.listdir(server.cache_disk) if name.endswith(".cache")]) == 1
        server.start()

    for _ in range(2):
        res = ask(other)
        assert res["timings"]["cache_n"] == 0
        assert n_replaced() == 0
        assert max_diff(res, want) < SAME
        slot_action("erase")  # the cache keeps the first conversation, but nothing of this one

    res = ask(next_turn)
    assert res["timings"]["cache_n"] == alone["timings"]["cache_n"]
    assert n_replaced() == replaced
    assert max_diff(res, alone) < SAME


# a part of a slot file names the conversation: magic, version, 8 bytes size, p0, p1, the number and the hash of the messages,
# the number of tokens, the hash of all but the last 8, the last 8
CHAT_MAGIC = b"SCHT"
CHAT_SIZE  = 4 + 4 + 8 + 4 + 4 + 4 + 32 + 4 + 32 + 8 * 4

# the last one names the adapters, here there are none: magic, version, 8 bytes size, the start of an aLoRA
LORA_SIZE = 4 + 4 + 8 + 4


@pytest.mark.parametrize("change", [
    "none", "older version", "other magic", "other part version", "other size", "without the last byte", "other start", "other end", "no text"])
def test_slot_file_names_the_conversation(change: str):
    """A new server knows from the file which conversation was compacted. The files of older versions do not have this part. Then,
    and if the part is not valid, only a prompt with the whole text of the slot goes on from the compacted tokens."""
    global server
    server.start()
    first, other = make_prompt(3), make_prompt(5)
    want   = reference(other)
    answer = complete(first, cache_prompt=False)["tokens"]
    compact()
    saved  = slot_action("save")
    server.stop()

    path = os.path.join(server.slot_save_path, "slot.bin")
    with open(path, "rb") as f:
        data = bytearray(f.read())
    assert saved["n_written"] == len(data)
    pos = len(data) - LORA_SIZE - CHAT_SIZE
    assert data[pos:pos + 4] == CHAT_MAGIC
    assert struct.unpack("<IQiiI32xI32x8i", data[pos + 4:pos + CHAT_SIZE]) == (1, CHAT_SIZE - 16, 0, len(first) + 8 - 1, 0, len(first), *first[-8:])
    assert data[pos + CHAT_SIZE:] == b"SLRA" + struct.pack("<IQi", 1, 4, -1)
    n_read = len(data) if change == "none" else pos
    if change == "older version":
        del data[pos:]
    elif change == "without the last byte":
        del data[pos + CHAT_SIZE - 1:]
    elif change != "none":
        offset, value = {
            "other magic": (0, 1), "other part version": (4, 2), "other size": (8, CHAT_SIZE - 15), "other start": (16, 1), "other end": (20, 99),
            "no text": (60, 0)}[change]
        data[pos + offset:pos + offset + 4] = struct.pack("<i", value)
    with open(path, "wb") as f:
        f.write(data)

    server.start()

    def complete_restored(prompt):
        res = slot_action("restore")
        assert res["n_restored"] == len(first) + 8 - 1
        assert res["n_read"] == n_read
        res = complete(prompt)
        return res, res["timings"]["cache_n"], n_replaced()

    res, n_cached, replaced = complete_restored(other)
    assert (n_cached, replaced) == (0, 0)
    assert max_diff(res, want) < SAME

    _, n_cached, replaced = complete_restored(first + answer + [7, 8, 9])
    assert n_cached == replaced == len(first) + 8 - 1

    # the first conversation with another answer
    _, n_cached, replaced = complete_restored(first + [450, 451, 452])
    assert n_cached == replaced == (len(first) if change == "none" else 0)


def test_answers_of_one_request():
    """Another prompt with two answers: one slot processes it, the other one copies the state. One of them has the compacted
    conversation."""
    global server
    server.n_slots = 2
    server.kv_unified = True
    server.no_cache_idle_slots = True  # an idle slot keeps its cells
    server.start()
    first, other = make_prompt(3), make_prompt(5)
    want = reference(other, id_slot=1)

    for id_slot in (0, 1):
        slot_action("erase", id_slot=1)
        complete(first, id_slot=0, cache_prompt=False, n_predict=0)
        compact(0)
        res = complete(other, id_slot=id_slot, n_cmpl=2)
        assert sorted(r["id_slot"] for r in res) == [0, 1]
        for r in res:
            assert r["timings"]["cache_n"] == 0
            assert max_diff(r, want) < SAME
        assert n_replaced(0) == n_replaced(1) == 0


def test_waiting_request_copies_the_complete_tokens():
    """The slot of the request has the compacted tokens of another conversation, and a busy slot processes the same start: the
    request waits for it and copies the complete tokens."""
    global server
    # sharing needs flash attention, which the test model only has on the CPU
    server.n_gpu_layer = 0
    server.no_op_offload = True
    server.n_threads = 2
    server.n_slots = 2
    server.kv_unified = True
    server.no_cache_idle_slots = True
    server.start()
    first, busy, other = make_prompt(3), make_prompt(5), make_prompt(7)
    want = reference(other, id_slot=1)
    slot_action("erase", id_slot=1)

    complete(first, id_slot=0, cache_prompt=False, n_predict=0)
    compact(0)
    # the prompts of one request are given to the slots before the first batch
    res = complete([busy, other])
    assert [r["id_slot"] for r in res] == [1, 0]
    assert [r["timings"]["cache_n"] for r in res] == [0, N_SAME]
    assert max_diff(res[1], want) < SAME
    assert n_replaced(0) == 0
    assert "__TEST_TAG_SHARE_PROMPT__" in read_log()


def test_cancelled_request_names_the_conversation():
    """A request copies the start of its prompt from a busy slot, and is cancelled before it computes the rest. What the slot holds
    is its conversation then: not that of the request before, and not that of the busy one, which begins with the same tokens."""
    global server
    server.n_gpu_layer = 0
    server.no_op_offload = True
    server.n_threads = 2
    server.n_slots = 2
    server.n_ctx = 16384
    server.override_kv = "llama.context_length=int:16384"
    server.n_batch = server.n_ubatch = 8
    server.kv_unified = True
    server.no_cache_idle_slots = True
    start     = make_prompt(3)
    before    = start[:50] + make_prompt(5, 0)  # the busy slot has to have 256 tokens more than that
    busy      = start + make_prompt(7, 0, 15000)
    cancelled = start + make_prompt(9, 0)

    def send(prompt: list[int], id_slot: int) -> http.client.HTTPConnection:
        conn = http.client.HTTPConnection(server.server_host, server.server_port)
        conn.request("POST", "/completion", json.dumps({"prompt": prompt, "id_slot": id_slot}), {"Content-Type": "application/json"})
        return conn

    def run() -> bool:
        """tells if the request was cancelled right after the copy"""
        server.stop()
        server.start()
        complete(before, id_slot=1)
        n_log = len(read_log())

        # what a slot does can be over before this client asks for it, the log still has it then
        def wait_for(*lines: str) -> str:
            for _ in range(1000):
                log = read_log()[n_log:]
                for line in lines:
                    if re.search(line, log):
                        return line
                time.sleep(0.02)
            raise AssertionError(f"timeout: {lines}")

        # the prompt of the first slot fills every batch, so the second one does not start before it has ended
        conn_busy = send(busy, 0)
        wait_for(r"id +0 \| .*processing task")
        conn = send(cancelled, 1)
        if wait_for("__TEST_TAG_SHARE_PROMPT__", r"id +0 \| .*stop processing") != "__TEST_TAG_SHARE_PROMPT__":
            return False
        conn.close()
        wait_for(r"id +1 \| .*stop processing")
        conn_busy.close()
        wait_for(r"id +0 \| .*stop processing")
        slots = server.make_request("GET", "/slots").body
        return next(slot for slot in slots if slot["id"] == 1)["kv"]["logical_tokens"] == len(start)

    # once is enough, unless this client is too slow
    assert any(run() for _ in range(10)), "the request was never cancelled before it computed a token"

    assert compact(1)["range"] == {"p0": 0, "p1": len(start)}
    slot_action("save", id_slot=1)
    for prompt, n_cached in [(before, 0), (busy[:1000], 0), (cancelled, len(start))]:
        slot_action("restore", id_slot=1)
        assert complete(prompt, id_slot=1)["timings"]["cache_n"] == n_replaced(1) == n_cached


def test_cache_reuse_takes_no_part_of_another_conversation():
    """--cache-reuse finds the text of the slot at another place of the prompt and moves its tokens. The compacted ones and those
    behind them, which have read them, are not for another conversation there either."""
    global server
    server.start()
    first = make_prompt(3)
    other = first[:20] + first[40:]
    want  = reference(other)

    complete(first, cache_prompt=False, n_predict=0)
    compact(live_suffix_tokens=100)
    res = complete(other, n_cache_reuse=64)
    assert res["timings"]["cache_n"] == 0
    assert n_replaced() == 0
    assert max_diff(res, want) < SAME


def test_refused_request_leaves_the_conversation_as_it_is():
    global server
    server.start()
    first  = make_prompt(3)
    answer = complete(first)["tokens"]
    compact()
    replaced = n_replaced()
    assert replaced == len(first) + 8 - 1

    for prompt, message in [
        (make_prompt(5, n_own=3000),          "exceeds the available context size"),
        (first[:-1] + [100000] + answer,      "Prompt contains invalid tokens"),  # among the last tokens of the first prompt, which
        (first[:-1] + [-2147483648] + answer, "Prompt contains invalid tokens"),  # are looked up in the vocabulary
    ]:
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "id_slot": 0})
        assert res.status_code == 400
        assert message in res.body["error"]["message"]
        assert n_replaced() == replaced

    res = complete(first + answer + [7, 8, 9])
    assert res["timings"]["cache_n"] == n_replaced() == replaced


def test_paused_request_keeps_its_conversation():
    """A request that was paused for lack of cells is still the one that names the conversation: after a compaction, another answer
    to the same prompt goes on from the compacted tokens."""
    global server
    server.n_slots = 2
    server.n_ctx = 512
    server.kv_unified = True
    server.no_cache_idle_slots = True
    server.start()
    prompt = make_prompt(3, n_own=0)
    busy   = [300 + (i * 11) % 200 for i in range(200)]
    res = complete([busy, prompt], n_predict=180)
    assert all(r["timings"]["predicted_n"] == 180 for r in res)
    paused = set(re.findall(r"id +(\d+) .*pausing the request", read_log()))
    assert paused, "no request was paused"

    id_slot = next(r["id_slot"] for r in res if r["tokens_evaluated"] == len(prompt))
    assert str(id_slot) in paused
    compact(id_slot)
    res = complete(prompt + [450, 451, 452], id_slot=id_slot)
    assert res["timings"]["cache_n"] == n_replaced(id_slot) == len(prompt)


SYSTEM = "You are a friendly helper who tells short stories about the animals of the forest. " * 30
FIRST  = "Tell me a story about a little fox. " + "The fox likes to run in the snow and to sleep under the old tree. " * 12
ANSWER = {"role": "assistant", "content": "The fox found a warm place.", "reasoning_content": "A story about a fox."}
SECOND = "And what did the owl say?"


def system(text: str):
    return {"role": "system", "content": text}


def user(text: str):
    return {"role": "user", "content": text}


CHAT = [system(SYSTEM), user(FIRST), ANSWER, user(SECOND)]

# requests after the compaction of CHAT and its answer
SAME_CHAT = {
    "the same request":       CHAT,
    "next turn":              CHAT + [{"role": "assistant", "content": "Good night."}, user("Who else was there?")],
    "another turn":           CHAT + [{"role": "assistant", "content": "Hello."}, user("Good."), ANSWER, user(SECOND)],
    "without the reasoning":  [*CHAT[:2], {"role": "assistant", "content": ANSWER["content"]}, CHAT[3]],
    "a list of text parts":   [*CHAT[:3], {"role": "user", "content": [{"type": "text", "text": SECOND}]}],
}
OTHER_CHAT = {
    "another last message":   [*CHAT[:3], user("And what did the bear say?")],
    "a longer last message":  [*CHAT[:3], user(SECOND + " Tell me more.")],
    "another message before": [*CHAT[:2], ANSWER, user("Who else was there?"), {"role": "assistant", "content": "Good night."}, CHAT[3]],
    "another answer before":  [*CHAT[:2], {"role": "assistant", "content": "The fox found a warm bed."}, CHAT[3]],
    "the first message":      CHAT[:2],
    "another first message":  [CHAT[0], user(FIRST.replace("snow", "rain")), *CHAT[2:]],
    "another system prompt":  [system(SYSTEM + "Be brief."), *CHAT[1:]],
}


def use_model(model: str, template: str | None = None):
    preset = ServerPreset.tinydecision("granite-switch") if model == "granite_switch" else getattr(ServerPreset, model)()
    server.model_hf_repo = preset.model_hf_repo
    server.model_hf_file = preset.model_hf_file
    server.n_ctx = 4096
    server.n_batch = server.n_ubatch = 1024
    server.jinja = True
    if template:
        server.chat_template_file = f"../../../models/templates/{template}.jinja"


def chat(messages, **kwargs):
    res = server.make_request("POST", "/v1/chat/completions", data={
        "messages": messages,
        "max_tokens": 8,
        "ignore_eos": True,
        "logprobs": True,
        "top_logprobs": 4,
        **kwargs,
    })
    assert res.status_code == 200, res.body
    return {"timings": res.body["timings"], "completion_probabilities": res.body["choices"][0]["logprobs"]["content"]}


@pytest.mark.parametrize("way", ["in the slot", "from a file", "compacted after the restore", "from the prompt cache"])
@pytest.mark.parametrize("model,template", [
    ("granite_switch", "mistralai-Mistral-Nemo-Instruct-2407"),
    ("small_test",     "Qwen-QwQ-32B"),
    ("tinygemma3",     None),
])
def test_messages_tell_the_conversations_apart(model: str, template: str | None, way: str):
    """A conversation goes on if the request has all of its messages, on a plain transformer, a hybrid model and one with a sliding
    window. Its text does not have to be the start of the new one: the first template moves the system prompt to the newest message,
    the second one ends a prompt with the start of the reasoning, which is not there when the chat goes on."""
    global server
    use_model(model, template)
    if way == "from the prompt cache":
        server.cache_ram = 100
    server.start()

    want = {}
    for name, messages in OTHER_CHAT.items():
        want[name] = chat(messages, cache_prompt=False)
        slot_action("erase")  # nothing of it goes to the prompt cache

    n_prompt = chat(CHAT, cache_prompt=False)["timings"]["prompt_n"]
    slot_action("save", "complete.bin")
    compact()
    assert n_replaced() == n_prompt + 8 - 1
    slot_action("save", "compacted.bin")

    for name, messages in {**SAME_CHAT, **OTHER_CHAT}.items():
        if way == "from a file":
            slot_action("restore", "compacted.bin")
        elif way == "compacted after the restore":
            slot_action("restore", "complete.bin")
            compact()
        else:
            slot_action("erase")
            chat(CHAT, cache_prompt=False)
            compact()
            if way == "from the prompt cache":
                complete([500, 501, 502], n_predict=0)
                assert n_replaced() == 0
        res = chat(messages)
        n_cached = res["timings"]["cache_n"]
        if name in SAME_CHAT:
            assert 0 < n_replaced() <= n_cached, name
        else:
            assert n_replaced() == n_cached == 0, name
            assert max_diff(res, want[name]) < SAME, name


@pytest.mark.parametrize("endpoint", ["/v1/messages", "/v1/responses", "/completion"])
def test_conversation_goes_on_at_another_endpoint(endpoint: str):
    global server
    use_model("granite_switch")
    server.start()

    def ask(messages):
        if endpoint == "/v1/messages":
            data = {"system": messages[0]["content"], "messages": messages[1:]}
        elif endpoint == "/v1/responses":
            data = {"instructions": messages[0]["content"], "input": [{"type": "message", **message} for message in messages[1:]]}
        else:
            data = {"prompt": server.make_request("POST", "/apply-template", data={"messages": messages}).body["prompt"]}
        res = server.make_request("POST", endpoint, data={**data, "max_tokens": 8, "max_output_tokens": 8, "n_predict": 8})
        assert res.status_code == 200, res.body
        return n_replaced()

    # these two do not know the field "reasoning_content"
    messages = SAME_CHAT["without the reasoning"]
    for last, same in [(messages[3:] + SAME_CHAT["next turn"][4:], True), ([user("And what did the bear say?")], False)]:
        n_prompt = chat(messages, cache_prompt=False)["timings"]["prompt_n"]
        compact()
        n = ask(messages[:3] + last)
        assert n >= n_prompt if same else n == 0


@pytest.mark.parametrize("kind,template", [
    ("tools",     "mistralai-Mistral-Nemo-Instruct-2407"),  # has them before the newest message
    ("documents", "ibm-granite-granite-4.0"),               # has them behind the system prompt
])
def test_other_tools_or_documents_make_another_conversation(kind: str, template: str):
    """A client sends them next to its messages. The texts have everything in common that these templates write before them."""
    global server
    use_model("granite_switch", template)
    server.start()

    def options(name: str, **switches):
        # the switches of the template can change with every request, so they do not count
        if kind == "tools":
            tool = {"type": "function", "function": {"name": name, "description": "", "parameters": {"type": "object", "properties": {}}}}
            # the end of an answer cannot be banned while a tool call can come
            return {"tools": [tool], "ignore_eos": False, "chat_template_kwargs": switches}
        return {"chat_template_kwargs": {"documents": [{"text": name}], **switches}}

    next_turn = SAME_CHAT["next turn"]
    want = chat(next_turn, cache_prompt=False, **options("find_owl"))

    for name, same in [("find_fox", True), ("find_owl", False)]:
        chat(CHAT, cache_prompt=False, **options("find_fox", length="long"))
        compact()
        res = chat(next_turn, **options(name))
        n_cached = res["timings"]["cache_n"]
        if same:
            assert 0 < n_replaced() <= n_cached
        else:
            assert n_replaced() == n_cached == 0
            assert max_diff(res, want) < SAME
