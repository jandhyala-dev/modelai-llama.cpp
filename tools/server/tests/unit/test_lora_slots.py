"""Requests with different adapters next to each other. The adapters belong to the context of the model and not to a conversation, so the
server has to set them before every decode: for the shared batch, and for a picture, speech and a live conversation, which have
decodes of their own. An aLoRA is an adapter that starts inside the prompt, where its invocation is. The tokens before it are
computed without the adapter, whatever the other requests do.

The adapters have random weights, so every wrong scale gives other probabilities."""
import base64
import os

import pytest
from small_gguf import make_lora
from unit.test_prompt_reuse import make_image
from unit.test_realtime import recv, recv_until, send, send_text, session_update
from unit.test_systemone import get_server
from utils import *
from websockets.sync.client import connect

server: ServerProcess

INVOCATION = [931, 7]
TEXT = [300 + (i * 37) % 200 for i in range(60)]
PROMPT = TEXT[:40] + INVOCATION + TEXT[40:48]


@pytest.fixture(autouse=True)
def create_server():
    yield
    server.stop()


def start(preset: ServerProcess, tmp_path, strength: float, invocation: list[int] | None = None, **options):
    """a server with an adapter that is on for the requests that do not name a scale"""
    global server
    server = preset
    server.temperature = 0.0
    server.start()
    path = server.make_request("GET", "/props").body["model_path"]
    server.stop()
    (tmp_path / "lora.gguf").write_bytes(make_lora(path, strength, invocation))
    server.lora_files = [str(tmp_path / "lora.gguf")]
    for name, value in options.items():
        setattr(server, name, value)
    server.start()


def request(path: str, scale: float | None = None, **data) -> dict:
    if scale is not None:
        data["lora"] = [{"id": 0, "scale": scale}]
    res = server.make_request("POST", path, data=data)
    assert res.status_code == 200, res.body
    return res.body


def set_default_scale(scale: float):
    res = server.make_request("POST", "/lora-adapters", data=[{"id": 0, "scale": scale}])
    assert res.status_code == 200, res.body


def ask(prompt: list[int], scale: float, **data) -> list[dict]:
    """the probabilities of the first tokens of the answer"""
    return request("/completion", scale, prompt=prompt, **{"n_predict": 8, "n_probs": 5, "ignore_eos": True, "cache_prompt": False, **data})["completion_probabilities"]


def distance(a: list[dict], b: list[dict]) -> float:
    """how far the probabilities are apart, up to the first token that is not the same"""
    res = 0.0
    for x, y in zip(a, b):
        found = {top["id"]: top["logprob"] for top in y["top_logprobs"]}
        res = max([res] + [abs(top["logprob"] - found.get(top["id"], -100.0)) for top in x["top_logprobs"][:2]])
        if x["id"] != y["id"]:
            break
    return res


def start_alora(tmp_path, **options):
    start(ServerPreset.stories15m_moe(), tmp_path, 0.5, INVOCATION, n_slots=3, n_ctx=3 * 256, enable_ctx_shift=True, **options)


@pytest.mark.parametrize("scale", [1.0, -1.0])
def test_alora_starts_at_its_invocation(scale: float, tmp_path):
    """The adapter is for the first token of the invocation and for all after it, as in PEFT. So all of the tokens before it can come from
    a request without the adapter, and the answer is the same as if they are computed."""
    start_alora(tmp_path)
    got = ask(PROMPT, scale)
    base = ask(PROMPT, 0.0)
    ask(PROMPT, 0.0, cache_prompt=True, id_slot=1)
    res = request("/completion", scale, prompt=PROMPT, n_predict=8, n_probs=5, ignore_eos=True, id_slot=1)
    assert res["timings"]["cache_n"] == PROMPT.index(INVOCATION[0])
    assert distance(got, res["completion_probabilities"]) < 0.05
    assert distance(got, base) > 0.5


def test_last_tokens_before_the_invocation(tmp_path):
    """Nothing but a few tokens before the invocation are missing. They are computed without the adapter, and this takes a batch of its own."""
    start_alora(tmp_path, cache_ram=0, n_batch=32, n_ubatch=32)
    want = ask(PROMPT, 1.0, id_slot=2)
    for n_missing in (1, 2, 8):  # with 8, the batch is full at the invocation
        ask(PROMPT[:40 - n_missing] + [17, 18, 19], 0.0, id_slot=0)
        res = request("/completion", 1.0, prompt=PROMPT, n_predict=8, n_probs=5, ignore_eos=True, id_slot=0)
        assert res["timings"]["cache_n"] == 40 - n_missing
        assert distance(res["completion_probabilities"], want) < 0.05


def test_alora_finds_its_invocation(tmp_path):
    """The last complete invocation counts, whatever is next to it. Before, one with its own last token right after it was not found, and
    the request had no adapter at all."""
    start_alora(tmp_path, log_path=str(tmp_path / "log.txt"))
    a, b = INVOCATION
    rest = TEXT[40:48]
    for part, found in [([a, b], 0), ([a, b, b] + rest, 0), ([a, b, b, b] + rest, 0), ([a, a, b] + rest, 1), ([a, b, a] + rest, 0), ([a, b, a, b] + rest, 2),
                        ([b, a, b, b, a] + rest, 1), ([b, b] + rest, None), ([b, a] + rest, None), ([a], None)]:
        prompt = TEXT[:40] + part
        ask(prompt, 0.0, id_slot=0)
        res = request("/completion", 1.0, prompt=prompt, n_predict=8, n_probs=5, ignore_eos=True, id_slot=0)
        far = distance(res["completion_probabilities"], ask(prompt, 0.0, id_slot=1))
        if found is None:
            assert far < 0.05, part
        else:
            assert far > 0.5, part
            assert res["timings"]["cache_n"] == 40 + found, part


def test_alora_at_the_start_of_the_prompt(tmp_path):
    """Nothing is before the invocation, so nothing can be reused."""
    start_alora(tmp_path)
    prompt = INVOCATION + TEXT[:30]
    want = ask(prompt, 1.0)
    base = ask(prompt, 0.0, cache_prompt=True, id_slot=1)
    got = ask(prompt, 1.0, cache_prompt=True, id_slot=1)
    assert distance(got, want) < 0.05
    assert distance(base, want) > 0.5


@pytest.mark.parametrize("source", ["slot", "memory", "disk", "file", "compacted"])
def test_next_turn_with_an_alora(source: str, tmp_path):
    """The invocation is in every turn. In the next turn only the last one counts, so the answer before has to be computed again, without
    the adapter. Before, it was reused as it was."""
    global server
    options = {"cache_ram": 0}
    if source == "memory":
        options = {"cache_ram": 64}
    if source == "disk":
        (tmp_path / "cache").mkdir()
        options = {"cache_ram": 64, "cache_disk": str(tmp_path / "cache"), "cache_disk_min_tokens": 0}
    if source in ("file", "compacted"):
        options = {"cache_ram": 0, "slot_save_path": str(tmp_path), "endpoint_compact": True}
    start_alora(tmp_path, **options)

    def turn(prompt: list[int], **data) -> dict:
        return request("/completion", 1.0, prompt=prompt, n_predict=8, n_probs=5, ignore_eos=True, return_tokens=True, **{"id_slot": 0, **data})

    first = turn(PROMPT)
    second = PROMPT + first["tokens"] + TEXT[48:56] + INVOCATION + TEXT[56:60]
    if source in ("memory", "disk"):
        request("/completion", 1.0, prompt=TEXT[20:60], n_predict=1, id_slot=0)  # another chat has the slot
    if source == "compacted":
        res = server.make_request("POST", "/compact", data={"id_slot": 0, "ratio": 2.0})
        assert res.status_code == 200, res.body
        assert res.body["applied"]
        assert res.body["range"] == {"p0": 0, "p1": PROMPT.index(INVOCATION[0])}  # no later turn can use what comes after it
    if source in ("file", "compacted"):
        res = server.make_request("POST", "/slots/0?action=save", data={"filename": "slot.bin"})
        assert res.status_code == 200, res.body
    if source in ("disk", "file", "compacted"):
        server.stop()
        server.start()
    if source in ("file", "compacted"):
        res = server.make_request("POST", "/slots/0?action=restore", data={"filename": "slot.bin"})
        assert res.status_code == 200, res.body

    got = turn(second)
    assert got["timings"]["cache_n"] == PROMPT.index(INVOCATION[0])
    want = turn(second, cache_prompt=False, id_slot=1)
    base = ask(second, 0.0, id_slot=2)
    a, b = got["completion_probabilities"], want["completion_probabilities"]
    if source != "compacted":  # the compacted text is not the whole one
        assert distance(a, b) < 0.05
    assert distance(a, base) > 0.5

    # and once more from there
    third = second + got["tokens"] + TEXT[10:20] + INVOCATION + TEXT[:3]
    got = turn(third)
    assert got["timings"]["cache_n"] == len(second) - 4 - len(INVOCATION)
    if source != "compacted":
        assert distance(got["completion_probabilities"], turn(third, cache_prompt=False, id_slot=1)["completion_probabilities"]) < 0.05


def test_next_turn_after_a_context_shift(tmp_path):
    """The start of the prompt stays in the slot, and the next turn goes on from there. The adapter starts inside the part that stays."""
    start_alora(tmp_path)
    res = request("/completion", 1.0, prompt=PROMPT, n_predict=300, n_keep=len(PROMPT), ignore_eos=True, id_slot=0)
    assert res["truncated"]
    second = PROMPT + TEXT[48:56] + INVOCATION + TEXT[56:60]
    want = ask(second, 1.0, id_slot=1)
    got = request("/completion", 1.0, prompt=second, n_predict=8, n_probs=5, ignore_eos=True, id_slot=0)
    assert got["timings"]["cache_n"] == PROMPT.index(INVOCATION[0])
    assert distance(got["completion_probabilities"], want) < 0.05


def test_answer_goes_on_with_the_alora_after_a_context_shift(tmp_path):
    """The shift drops so many tokens that the slot has fewer than there were before the invocation. The answer is behind it all the same."""
    start_alora(tmp_path, cache_ram=0)
    prompt = [300 + (i * 37) % 200 for i in range(200)] + INVOCATION + TEXT[40:44]
    res = request("/completion", 1.0, prompt=prompt, n_predict=90, n_probs=100, n_keep=0, n_discard=127, ignore_eos=True, return_tokens=True, id_slot=0)
    assert res["truncated"]
    n_shift = 256 - len(prompt)  # tokens of the answer before the shift, at most
    for i in range(n_shift + 6, 90, 9):
        # the same text without the dropped part (the first token always stays). The tokens in the slot have also seen that part, so the
        # probabilities are not the same, but most of the likely tokens are
        text = prompt[:1] + (prompt + res["tokens"][:i])[128:]
        likely = {top["id"] for top in res["completion_probabilities"][i]["top_logprobs"]}
        n_same = {scale: len(likely & {top["id"] for top in ask(text, scale, n_predict=1, n_probs=100, id_slot=1)[0]["top_logprobs"]}) for scale in (1.0, 0.0)}
        assert n_same[0.0] < 25 < n_same[1.0]

    # the next turn goes on from what the slot has now, up to the same invocation, which has moved too
    second = prompt[:1] + (prompt + res["tokens"])[128:-1] + INVOCATION + TEXT[:4]
    res = request("/completion", 1.0, prompt=second, n_predict=1, id_slot=0)
    assert res["timings"]["cache_n"] == 200 - 127


@pytest.mark.parametrize("first,first_scale,second", [
    (TEXT[:20] + INVOCATION + TEXT[20:60], 1.0, TEXT[:10] + TEXT[20:60] + INVOCATION + TEXT[:8]),
    (TEXT[:20] + INVOCATION + TEXT[20:60], 1.0, TEXT[:10] + TEXT[20:60] + TEXT[:8]),
    (TEXT[:30] + INVOCATION + TEXT[30:60], 0.0, TEXT[:20] + INVOCATION + TEXT[30:60] + TEXT[:8]),
], ids=["from behind to before", "from behind to none", "from none to behind"])
def test_moved_text_with_an_alora(first: list[int], first_scale: float, second: list[int], tmp_path):
    """A part of the old prompt that is in the new one at another place can be moved (n_cache_reuse), but not over the start of the adapter."""
    start_alora(tmp_path, cache_ram=0)
    data = {"n_cache_reuse": 8, "id_slot": 0, "cache_prompt": True}
    ask(first, first_scale, **data)
    got = ask(second, 1.0, **data)
    want = ask(second, 1.0, id_slot=1)
    assert distance(got, want) < 0.05


def test_half_of_the_invocation(tmp_path):
    """The next prompt is the same up to the middle of the invocation. So it has none, and the first token of the old one, which was computed
    with the adapter, is not for it."""
    start_alora(tmp_path, cache_ram=0)
    request("/completion", 1.0, prompt=PROMPT, n_predict=1, id_slot=0)
    second = PROMPT[:PROMPT.index(INVOCATION[0]) + 1] + TEXT[50:60]
    got = request("/completion", 1.0, prompt=second, n_predict=8, n_probs=5, ignore_eos=True, id_slot=0)
    assert got["timings"]["cache_n"] == PROMPT.index(INVOCATION[0])
    assert distance(got["completion_probabilities"], ask(second, 0.0, id_slot=1)) < 0.05


def test_text_of_a_negative_scale(tmp_path):
    """An adapter with a negative scale is on too. Its text is not that of the model alone, which an aLoRA can go on from."""
    start(ServerPreset.stories15m_moe(), tmp_path, 0.5, n_slots=2, n_ctx=512, cache_ram=0)
    path = server.make_request("GET", "/props").body["model_path"]
    (tmp_path / "alora.gguf").write_bytes(make_lora(path, 0.5, INVOCATION))
    server.stop()
    server.lora_files = [str(tmp_path / "lora.gguf"), str(tmp_path / "alora.gguf")]
    server.start()

    def answer(scales: list[float], **data) -> dict:
        res = server.make_request("POST", "/completion", data={
            "prompt": PROMPT, "n_predict": 8, "n_probs": 5, "ignore_eos": True, "lora": [{"id": i, "scale": scale} for i, scale in enumerate(scales)], **data})
        assert res.status_code == 200, res.body
        return {"cache_n": res.body["timings"]["cache_n"], "probs": res.body["completion_probabilities"]}

    want = answer([0.0, 1.0], id_slot=1)
    other = answer([-1.0, 0.0], id_slot=0)
    got = answer([0.0, 1.0], id_slot=0)
    assert got["cache_n"] == 0
    assert distance(got["probs"], want["probs"]) < 0.05
    assert distance(got["probs"], other["probs"]) > 0.5


def test_slot_file_names_the_adapters(tmp_path):
    """A text that was computed with an adapter does not go on without it, and the other way round. With the same one it goes on, also
    after a restart and if the file of the adapter has another name then. Before, a server with an adapter never used a restored text
    after a restart, and the text of any adapter went on with any other one before."""
    start(ServerPreset.stories15m_moe(), tmp_path, 0.5, n_slots=2, n_ctx=512, cache_ram=0, slot_save_path=str(tmp_path))
    want = {scale: ask(TEXT, scale, id_slot=1) for scale in (0.0, 1.0, 0.25)}
    assert min(distance(want[a], want[b]) for a, b in [(0.0, 1.0), (0.0, 0.25), (1.0, 0.25)]) > 0.5

    def act(action: str, filename: str) -> ServerResponse:
        return server.make_request("POST", f"/slots/0?action={action}", data={"filename": filename})

    def check(saved: float, scale: float):
        res = act("restore", f"{saved}.bin")
        assert res.status_code == 200, res.body
        assert res.body["n_restored"] == len(TEXT)
        assert res.body["n_read"] == os.path.getsize(tmp_path / f"{saved}.bin")
        res = request("/completion", scale, prompt=TEXT, n_predict=8, n_probs=5, ignore_eos=True, id_slot=0)
        assert res["timings"]["cache_n"] == (len(TEXT) - 1 if saved == scale else 0)
        assert distance(res["completion_probabilities"], want[scale]) < 0.05

    for scale in want:
        request("/completion", scale, prompt=TEXT, n_predict=1, id_slot=0)
        res = act("save", f"{scale}.bin")
        assert res.status_code == 200, res.body
        assert res.body["n_written"] == os.path.getsize(tmp_path / f"{scale}.bin")

    for saved in want:
        for scale in want:
            check(saved, scale)

    # another name, and another adapter in front of it
    os.rename(tmp_path / "lora.gguf", tmp_path / "same.gguf")
    path = server.make_request("GET", "/props").body["model_path"]
    (tmp_path / "other.gguf").write_bytes(make_lora(path, 0.1))
    server.stop()
    server.lora_files = [str(tmp_path / "other.gguf"), str(tmp_path / "same.gguf")]
    server.start()
    for saved in want:
        res = act("restore", f"{saved}.bin")
        assert res.status_code == 200, res.body
        res = server.make_request("POST", "/completion", data={
            "prompt": TEXT, "n_predict": 8, "n_probs": 5, "ignore_eos": True, "id_slot": 0, "lora": [{"id": 1, "scale": saved}]})
        assert res.status_code == 200, res.body
        assert res.body["timings"]["cache_n"] == len(TEXT) - 1
        assert distance(res.body["completion_probabilities"], want[saved]) < 0.05

    # a server without this adapter
    server.stop()
    server.lora_files = []
    server.start()
    res = act("restore", "1.0.bin")
    assert res.status_code == 400
    assert "adapter" in res.body["error"]["message"]
    assert act("restore", "0.0.bin").status_code == 200


@pytest.mark.parametrize("change", ["no such part", "another version", "without the last byte", "a shorter list"])
def test_slot_file_without_adapters_in_it(change: str, tmp_path):
    """The file of an older version or of another server, or a damaged one. Its text could have been computed with any adapter."""
    start(ServerPreset.stories15m_moe(), tmp_path, 0.5, n_slots=2, n_ctx=512, cache_ram=0, slot_save_path=str(tmp_path))
    request("/completion", 1.0, prompt=TEXT, n_predict=1, id_slot=0)
    res = server.make_request("POST", "/slots/0?action=save", data={"filename": "new.bin"})
    assert res.status_code == 200, res.body
    data = (tmp_path / "new.bin").read_bytes()
    pos = data.rindex(b"SLRA")
    assert len(data) == pos + 4 + 4 + 8 + 4 + 32 + 4  # the magic, the version, the size, the start of an aLoRA, and one adapter with its scale
    data = {"no such part": data[:pos], "another version": data[:pos + 4] + b"\2" + data[pos + 5:], "without the last byte": data[:-1],
            "a shorter list": data[:pos + 8] + b"\x27" + data[pos + 9:]}[change]
    (tmp_path / "old.bin").write_bytes(data)
    want = ask(TEXT, 0.0, id_slot=1)
    for scale in (0.0, 1.0):
        res = server.make_request("POST", "/slots/0?action=restore", data={"filename": "old.bin"})
        assert res.status_code == 200, res.body
        assert res.body["n_read"] == pos
        res = request("/completion", scale, prompt=TEXT, n_predict=8, n_probs=5, ignore_eos=True, id_slot=0)
        assert res["timings"]["cache_n"] == 0
        assert (distance(res["completion_probabilities"], want) < 0.05) == (scale == 0.0)


def test_slot_file_without_adapters_in_it_and_an_alora(tmp_path):
    """An aLoRA goes on from a text without an adapter, up to its invocation. Here nobody knows whether this text is one."""
    start_alora(tmp_path, cache_ram=0, slot_save_path=str(tmp_path))
    want = ask(PROMPT, 1.0, id_slot=1)
    request("/completion", 1.0, prompt=TEXT[:10] + INVOCATION + TEXT[10:40], n_predict=1, id_slot=0)
    assert server.make_request("POST", "/slots/0?action=save", data={"filename": "new.bin"}).status_code == 200
    data = (tmp_path / "new.bin").read_bytes()
    (tmp_path / "old.bin").write_bytes(data[:data.rindex(b"SLRA")])
    for filename, n_cached in [("old.bin", 0), ("new.bin", 10)]:
        res = server.make_request("POST", "/slots/0?action=restore", data={"filename": filename})
        assert res.status_code == 200, res.body
        res = request("/completion", 1.0, prompt=PROMPT, n_predict=8, n_probs=5, ignore_eos=True, id_slot=0)
        assert res["timings"]["cache_n"] == n_cached
        assert distance(res["completion_probabilities"], want) < 0.05


@pytest.mark.parametrize("scale", [1.0, -1.0])
def test_alora_next_to_a_running_request(scale: float, tmp_path):
    """The batch belongs to the other request, which has the adapter on. Before, the whole prompt was computed with the adapter and the
    answer without it."""
    start_alora(tmp_path)
    want = ask(PROMPT, scale)
    other = server.make_stream_request("POST", "/completion", data={
        "prompt": TEXT[10:30] + INVOCATION + TEXT[:5], "n_predict": -1, "ignore_eos": True, "stream": True, "lora": [{"id": 0, "scale": scale}]})
    next(other)  # it writes
    got = ask(PROMPT, scale)
    other.close()
    assert distance(got, want) < 0.05


def test_alora_requests_at_the_same_time(tmp_path):
    """With and without the adapter, each has the answer that it has alone. The tokens before the invocation are for both the same."""
    start_alora(tmp_path)
    scales = [1.0, 0.0, 1.0, 1.0, 0.5, 0.0]
    want = [ask(PROMPT, scale) for scale in scales]
    got = parallel_function_calls([(ask, (PROMPT, scale)) for scale in scales])
    assert all(distance(a, b) < 0.05 for a, b in zip(got, want))


def test_several_answers_with_an_alora(tmp_path):
    """They share the cells of their prompt. Only the slot of the first one keeps its text, and the next turn there takes the tokens before
    the invocation and no others."""
    start_alora(tmp_path, cache_ram=0)
    want = ask(PROMPT, 1.0)
    res = request("/completion", 1.0, prompt=PROMPT, n_predict=8, n_probs=5, ignore_eos=True, cache_prompt=False, return_tokens=True, n_cmpl=3)
    assert len(res) == 3
    assert all(distance(answer["completion_probabilities"], want) < 0.05 for answer in res)

    prompt = PROMPT + res[0]["tokens"] + INVOCATION + TEXT[:4]
    got = [request("/completion", 1.0, prompt=prompt, n_predict=8, n_probs=5, ignore_eos=True, id_slot=id_slot) for id_slot in range(3)]
    assert sorted(answer["timings"]["cache_n"] for answer in got) == [0, 0, PROMPT.index(INVOCATION[0])]
    want = ask(prompt, 1.0)
    assert all(distance(answer["completion_probabilities"], want) < 0.05 for answer in got)


def test_alora_in_a_prompt_for_one_batch(tmp_path):
    """The embedding is the mean of all tokens of a batch, so the prompt cannot be split where the adapter starts. Before, it was the mean
    of the last part."""
    start_alora(tmp_path, server_embeddings=True, pooling="mean")
    embeddings = []
    for scale in (1.0, 0.0):
        set_default_scale(scale)  # the request cannot name one
        embeddings.append(request("/v1/embeddings", input=PROMPT)["data"][0]["embedding"])
    assert max(abs(x - y) for x, y in zip(*embeddings)) < 1e-3


@pytest.mark.parametrize("preset,is_used", [("tinyopenjev", True), ("tinylaya", False), ("kev", False), ("clef", False)])
def test_alora_in_a_decision(preset: str, is_used: bool, tmp_path):
    """The outputs of a decision are read from one batch. If the first one is before the invocation, the adapter stays off (before, the
    answer was error 500). The first model reads only the last token of the prompt, so there the adapter starts at its invocation."""
    def decide() -> list[float]:
        res = server.make_request("POST", "/v1/systemone", data={"state": "The sky is blue and the sun is hot.", "questions": {
            "q": {"type": "choice", "instructions": "Which one?", "criteria": {"alpha": "one", "beta": "two", "gamma": "three"}}}})
        assert res.status_code == 200, res.body
        return list(res.body["answers"]["q"]["probabilities"].values())

    # the token of "two", as it is in the prompt of this model
    global server
    server = get_server(preset)
    server.start()
    invocation = server.make_request("POST", "/tokenize", data={"content": "two" if preset == "clef" else " two"}).body["tokens"]
    server.stop()

    start(get_server(preset), tmp_path, 0.3, invocation, n_slots=2, log_path=str(tmp_path / "log.txt"))
    got = decide()
    set_default_scale(0.0)
    base = decide()
    far = max(abs(x - y) for x, y in zip(got, base))
    assert far > 0.01 if is_used else far < 1e-4
    server.stop()
    log = (tmp_path / "log.txt").read_text()
    assert ("the prompt has to be in one batch" in log) == (not is_used)


def test_alora_in_decisions_with_a_shared_start(tmp_path):
    """The questions about one state are processed next to each other, and the later ones start from a copy of their common start. The first
    question has its last invocation in there, the other ones have a later one of their own."""
    global server
    server = get_server("tinyopenjev")
    server.start()
    invocation = server.make_request("POST", "/tokenize", data={"content": " two"}).body["tokens"]
    server.stop()
    start(get_server("tinyopenjev"), tmp_path, 0.3, invocation, n_slots=3, cache_ram=0)

    def decide(names: list[str]) -> dict[str, list[float]]:
        questions = {name: {"type": "choice", "instructions": f"Which one is {name}?", "criteria": {"alpha": "one", "beta": name, "gamma": "three"}} for name in names}
        res = server.make_request("POST", "/v1/systemone", data={"state": "There are two birds and two cats in a garden. " + "It is a warm day. " * 8, "questions": questions})
        assert res.status_code == 200, res.body
        assert res.body["usage"]["input_tokens"] > 100 * len(names)
        return {name: list(answer["probabilities"].values()) for name, answer in res.body["answers"].items()}

    names = ["five", "two", "two or more"]
    got = decide(names)
    want = {name: decide([name])[name] for name in names}
    set_default_scale(0.0)
    base = {name: decide([name])[name] for name in names}
    for name in names:
        far = [max(abs(x - y) for x, y in zip(got[name], other[name])) for other in (want, base)]
        assert far[0] < 1e-3
        assert far[1] > 1e-2


@pytest.mark.parametrize("scale", [1.0, 0.0])
def test_picture_and_adapters(scale: float, tmp_path):
    """A picture is decoded while the batch is built. If the text before it is in the slot already, this is the first decode of the
    request, and it had the adapters of the batch before."""
    start(ServerPreset.tinygemma3(), tmp_path, 0.2, n_slots=2, cache_ram=0)
    text = {"type": "text", "text": "What is this? " * 10}

    def describe(square: bytes, scale: float, **data) -> dict:
        image = {"type": "image_url", "image_url": {"url": make_image(square)}}
        res = request("/v1/chat/completions", scale, messages=[{"role": "user", "content": [text, image]}], max_tokens=4, logprobs=True, top_logprobs=5, **data)
        return {"cache_n": res["timings"]["cache_n"], "probs": res["choices"][0]["logprobs"]["content"]}

    white = b"\xff\xff\xff"
    want = describe(white, scale, id_slot=1, cache_prompt=False)
    base = describe(white, 1.0 - scale, id_slot=1, cache_prompt=False)
    describe(b"\xff\0\0", scale, id_slot=0)
    request("/completion", 1.0 - scale, prompt=TEXT, n_predict=1, id_slot=1)
    got = describe(white, scale, id_slot=0)
    assert 30 < got["cache_n"] < 256  # the text, without the picture
    assert distance(got["probs"], want["probs"]) < 0.01
    assert distance(got["probs"], base["probs"]) > 0.1


def test_alora_right_after_a_picture(tmp_path):
    """The prompt goes from the first token of the picture to the first one after it in one step, and the adapter has to start there. Before,
    it started with the next batch, and if the picture was in the slot already, the server went to a place inside of it."""
    global server
    server = ServerPreset.tinygemma3()
    server.start()
    end_of_picture = server.make_request("POST", "/tokenize", data={"content": "<end_of_image>", "parse_special": True}).body["tokens"]
    server.stop()
    assert len(end_of_picture) == 1
    start(ServerPreset.tinygemma3(), tmp_path, 0.2, end_of_picture, n_slots=2, cache_ram=0)
    marker = server.make_request("GET", "/props").body["media_marker"]

    def describe(scale: float, square: bytes = b"\xff\0\0", **data) -> dict:
        res = request("/completion", scale, n_predict=4, n_probs=5, ignore_eos=True, **data, prompt={
            "prompt_string": f"What is this? {marker} It is a picture of", "multimodal_data": [make_image(square).split(",")[1]]})
        return {"cache_n": res["timings"]["cache_n"], "probs": res["completion_probabilities"]}

    base = describe(0.0, id_slot=0)
    got = describe(1.0, id_slot=0)
    want = describe(1.0, id_slot=1, cache_prompt=False)
    assert got["cache_n"] > 256  # with the picture
    assert distance(got["probs"], want["probs"]) < 0.01
    assert distance(got["probs"], base["probs"]) > 0.1

    # another picture at the same place is before the invocation too, although the slot has a longer text at first
    white = b"\xff\xff\xff"
    got = describe(1.0, white, id_slot=0)
    want = describe(1.0, white, id_slot=1, cache_prompt=False)
    assert 0 < got["cache_n"] < 256  # without the picture
    assert distance(got["probs"], want["probs"]) < 0.01


def test_speech_and_adapters(tmp_path):
    """Speech does not use the shared batch. It had the adapters that the server started with, also after a change."""
    start(ServerPreset.tinypockettts(), tmp_path, 0.2)

    def speak(scale: float) -> bytes:
        set_default_scale(scale)
        res = requests.post(server.make_url("/v1/audio/speech"), json={"input": "Hello", "response_format": "pcm"}, timeout=DEFAULT_REQUEST_TIMEOUT)
        assert res.status_code == 200
        return res.content

    audio = [speak(scale) for scale in (1.0, 0.0, 1.0, 0.0)]
    assert audio[0] != audio[1]
    assert audio[2:] == audio[:2]


def test_live_conversation_and_adapters(tmp_path):
    """Nor does a live conversation: it had the adapters of the last request."""
    start(ServerPreset.tinylfm3omni(), tmp_path, 0.2, jinja=True, reasoning="off")

    def talk() -> bytes:
        with connect(server.make_url("/v1/realtime").replace("http://", "ws://", 1), max_size=None) as ws:
            recv(ws)
            session_update(ws, output_modalities=["audio"], max_output_tokens=8)
            send_text(ws, "hello")
            recv_until(ws, "conversation.item.done")
            send(ws, "response.create")
            return b"".join(base64.b64decode(event["delta"]) for event in recv_until(ws, "response.done") if event["type"] == "response.output_audio.delta")

    audio = [talk()]
    for scale in (1.0, 0.0):
        ask(TEXT, scale)
        audio.append(talk())
    assert len(audio[0]) > 0
    assert audio[1:] == audio[:1] * 2
    set_default_scale(0.0)
    assert talk() != audio[0]
