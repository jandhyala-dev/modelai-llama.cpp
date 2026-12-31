"""Random conversations on a server that compacts, compared with a server that keeps nothing (fork).

The server under test has few slots, prompt caches, slot files and compactions, and its chats share their start. The other server computes
every prompt completely. After each step
- every request has got an answer,
- the slot of a chat that nobody has compacted has no compacted tokens, and the answer is that of the other server,
- each position of an idle slot has a cell, or a compaction has replaced it: a token that is nowhere would be missing in the next answer.

More runs than the ones below: COMPACT_RANDOM_SEEDS=100-200 COMPACT_RANDOM_STEPS=100"""

import concurrent.futures
import math
import os
import random

import pytest
from utils import *

WORDS = "the little fox ran to the old tree and saw a bird in the snow who was happy to play with a red ball near the big house".split()

# how much the answer can move when its text is computed in other parts: up to 0.08 with this small model, also without a compaction
MAX_DIFF = 0.15

# what a client can do, and how often
STEPS = {
    "new":      12,  # a chat with one of the system prompts
    "turn":     30,  # the next turn
    "branch":   18,  # another message at some point of a chat
    "again":     6,  # the same request
    "parallel": 16,  # several chats at the same time
    "compact":  25,
    "file":      6,  # save a slot to a file, or restore one
    "restart":   2,
}

SETTINGS = {
    "one slot":      dict(n_slots=1),
    "slots":         dict(n_slots=2, kv_unified=True),
    "own caches":    dict(n_slots=3),
    "prompt cache":  dict(n_slots=2, kv_unified=True, cache_ram=100),
    "disk cache":    dict(n_slots=1, cache_ram=100, cache_disk="disk", cache_disk_min_tokens=0),
    # a small context and long answers
    "context shift": dict(n_slots=2, n_ctx=2*600, enable_ctx_shift=True),
    # this template has the system prompt in the newest message, so the text behind it moves with every turn
    "cache reuse":   dict(n_slots=1, chat_template_file="../../../models/templates/mistralai-Mistral-Nemo-Instruct-2407.jinja"),
}


def make_text(rnd: random.Random, n: int) -> str:
    return " ".join(rnd.choice(WORDS) for _ in range(n))


def get_probs(res: ServerResponse) -> list[dict[int, float]]:
    return [{t["id"]: t["logprob"] for t in token["top_logprobs"]} for token in res.body["choices"][0]["logprobs"]["content"]]


def get_diff(a: ServerResponse, b: ServerResponse) -> float:
    """The largest difference of the log probabilities, up to the first token that is another one: everything after it differs."""
    res = 0.0
    for x, y in zip(get_probs(a), get_probs(b)):
        res = max(res, max((abs(x[i] - y[i]) for i in x.keys() & y.keys()), default=math.inf))
        if max(x, key=x.__getitem__) != max(y, key=y.__getitem__):
            break
    return res


class Chat:
    def __init__(self, messages: list[dict]):
        self.messages = messages
        self.answer   = "yes"
        self.revision: str | None = None  # of the slot after the last answer
        self.sent: list[dict] = []        # the conversation of the last request

    def get_conversation(self) -> list[dict]:
        """The answers at the end do not count: the request asks for another one."""
        n = max(i for i, m in enumerate(self.messages) if m["role"] != "assistant") + 1
        return self.messages[:n]


class Run:
    def __init__(self, seed: int, setting: str, methods: list[str], tmp_path):
        self.rnd       = random.Random(seed)
        self.methods   = methods
        self.setting   = setting
        self.chats: list[Chat] = []
        self.compacted: list[list[dict]] = []  # conversations
        self.n_checked = 0
        self.n_applied = 0

        self.server = ServerPreset.tinyllama2()
        self.other  = ServerPreset.tinyllama2()
        self.other.server_port += 1

        for server in (self.server, self.other):
            server.n_ctx       = 8192
            server.n_batch     = server.n_ubatch = 512
            server.n_slots     = 1
            server.n_threads   = 2
            server.cache_ram   = 0
            server.jinja       = True
            server.override_kv = "llama.context_length=int:8192"
            server.temperature = 0.0
            server.chat_template_file = SETTINGS[setting].get("chat_template_file", "../../../models/templates/Qwen-QwQ-32B.jinja")

        self.server.server_slots     = True
        self.server.endpoint_compact = True
        self.server.slot_save_path   = str(tmp_path)
        for name, value in SETTINGS[setting].items():
            if name == "cache_disk":
                value = str(tmp_path / value)
                os.mkdir(value)
            setattr(self.server, name, value)

        self.server.start()
        self.other.start()

        self.n_ctx_slot = self.get_slots()[0]["n_ctx"]

        # two of the three system prompts have the first half in common
        a, b, c = (make_text(self.rnd, n) for n in (150, 150, 60))
        self.systems = [a, a[:len(a)//2] + b[:len(b)//2], c]
        self.users   = [make_text(self.rnd, n) for n in (5, 5, 40, 40, 120)]

    def send(self, server: ServerProcess, chat: Chat, **kwargs) -> ServerResponse:
        return server.make_request("POST", "/v1/chat/completions", data={
            "messages": chat.messages,
            "max_tokens": 6,
            "ignore_eos": True,
            "logprobs": True,
            "top_logprobs": 4,
            "n_cache_reuse": 16 if self.setting == "cache reuse" else 0,
            **kwargs,
        })

    def get_slots(self) -> list[dict]:
        return self.server.make_request("GET", "/slots").body

    def get_new_message(self) -> dict:
        return {"role": "user", "content": self.rnd.choice(self.users)}

    def is_compacted(self, chat: Chat) -> bool:
        return any(chat.messages[:len(c)] == c for c in self.compacted)

    # the chats that send a request in this step

    def new(self) -> list[Chat]:
        self.chats.append(Chat([{"role": "system", "content": self.rnd.choice(self.systems)}, self.get_new_message()]))
        return self.chats[-1:]

    def turn(self) -> list[Chat]:
        chat = self.rnd.choice(self.chats)
        chat.messages = chat.messages + [{"role": "assistant", "content": chat.answer}, self.get_new_message()]
        return [chat]

    def branch(self) -> list[Chat]:
        messages = self.rnd.choice(self.chats).messages
        n = self.rnd.randrange(1, len(messages), 2)
        self.chats.append(Chat(messages[:n] + [self.get_new_message()]))
        return self.chats[-1:]

    def again(self) -> list[Chat]:
        return [self.rnd.choice(self.chats)]

    def parallel(self) -> list[Chat]:
        return self.rnd.sample(self.chats, min(len(self.chats), 3))

    def compact(self) -> list[Chat]:
        revisions = [slot["slot_revision"] for slot in self.get_slots()]
        chats = [chat for chat in self.chats if chat.revision in revisions]
        if chats:
            chat = self.rnd.choice(chats)
            res = self.server.make_request("POST", "/compact", data={
                "slot_revision": chat.revision,
                "method": self.rnd.choice(self.methods),
                "ratio": self.rnd.choice([2, 4, 8]),
                "p0": self.rnd.choice([0, 0, 60, 100]),
                "live_suffix_tokens": self.rnd.choice([0, 0, 40]),
            })
            if res.status_code == 200 and res.body["applied"]:
                self.compacted.append(chat.sent)
                self.n_applied += 1
                chat.revision = res.body["slot_revision"]
        return []

    def file(self) -> list[Chat]:
        action, i_slot = self.rnd.choice(["save", "restore"]), self.rnd.randrange(self.server.n_slots or 1)
        self.server.make_request("POST", f"/slots/{i_slot}?action={action}", data={"filename": f"{self.rnd.randrange(2)}.bin"})
        return []

    def restart(self) -> list[Chat]:
        self.server.stop()
        self.server.start()
        return []

    def step(self):
        name = self.rnd.choices(list(STEPS), list(STEPS.values()))[0] if self.chats else "new"
        chats = getattr(self, name)()

        kwargs = {}
        if self.setting == "context shift" and self.rnd.random() < 0.3:
            # an answer that is longer than the context
            kwargs = dict(max_tokens=600, n_keep=self.rnd.choice([0, 60, 64, 105]), n_discard=self.rnd.choice([0, 20, 200, 600]))

        with concurrent.futures.ThreadPoolExecutor(3) as executor:
            results = list(executor.map(lambda chat: self.send(self.server, chat, **kwargs), chats))

        slots = {slot["slot_revision"]: slot["kv"] for slot in self.get_slots()}
        for kv in slots.values():
            assert kv["cells"] + kv["active_n_kv_compacted"] == kv["logical_tokens"], f"{name}: a position without a token: {kv}"

        for chat, res in zip(chats, results):
            if res.status_code == 400 and res.body["error"]["type"] == "exceed_context_size_error":
                self.chats.remove(chat)
                continue
            assert res.status_code == 200, f"{name}: {res.body}"

            chat.revision = res.body["modelai"]["slot_revision"]
            chat.sent     = chat.get_conversation()
            if not kwargs:
                chat.answer = res.body["choices"][0]["message"]["content"] or "yes"

            if self.is_compacted(chat):
                continue
            kv = slots.get(chat.revision)  # another chat can have the slot already
            assert kv is None or kv["active_n_kv_compacted"] == 0, f"{name}: compacted tokens of another chat: {kv}"

            # cache reuse takes parts that were computed behind another text, and a shift removes some: these answers differ anyway
            timings = res.body["timings"]
            is_shifted = timings["cache_n"] + timings["prompt_n"] + timings["predicted_n"] >= self.n_ctx_slot
            if not is_shifted and self.setting != "cache reuse":
                diff = get_diff(res, self.send(self.other, chat, cache_prompt=False))
                assert diff < MAX_DIFF, f"{name}: the answer differs by {diff}, {timings}"
            self.n_checked += 1

        if len(self.chats) > 12:
            self.chats.pop(self.rnd.randrange(len(self.chats)))


def get_seeds() -> list[int]:
    first, _, last = os.environ.get("COMPACT_RANDOM_SEEDS", "1-2").partition("-")
    return list(range(int(first), int(last or first) + 1))


@pytest.mark.parametrize("seed", get_seeds())
@pytest.mark.parametrize("methods", ["select", "solver,omp,chunked"])
@pytest.mark.parametrize("setting", list(SETTINGS))
def test_random_conversations(setting: str, methods: str, seed: int, tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_COMPACT_ALLOWED_METHODS", methods)
    run = Run(seed, setting, methods.split(","), tmp_path)
    for i in range(int(os.environ.get("COMPACT_RANDOM_STEPS", "40"))):
        try:
            run.step()
        except AssertionError as e:
            raise AssertionError(f"step {i}: {e}") from None
    assert run.n_checked > 0
    assert run.n_applied > 0
