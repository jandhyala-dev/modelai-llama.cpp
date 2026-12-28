"""The methods of /compact that decode: they evaluate the prompt again or write a text into the memory of the slot. The other
slots must not notice it, the slot loses nothing but what the compaction drops, and it does not matter what ran before."""
import math

import pytest
from unit.test_compact_slots import generated_model
from utils import *

TEXT_METHODS = ["self_study", "chunked_self_study", "on_policy", "sequential_on_policy"]
METHODS      = TEXT_METHODS + ["context_prefill"]
OTHERS       = ["select", "solver", "omp", "nonuniform", "chunked"]

LORA_FILE_URL = "https://huggingface.co/ggml-org-dev/stories15M_MOE/resolve/main/moe_shakespeare15M.gguf"

server = ServerPreset.tinyllama2()


def configure(preset: ServerProcess, tmp_path) -> None:
    global server
    server = preset
    server.n_slots = 2
    server.n_ctx = 2048
    server.kv_unified = True
    server.cache_ram = 0
    server.temperature = 0.0
    server.server_slots = True
    server.endpoint_compact = True
    server.slot_save_path = str(tmp_path)


@pytest.fixture(autouse=True)
def create_server(monkeypatch, tmp_path):
    monkeypatch.setenv("LLAMA_COMPACT_ALLOWED_METHODS", ",".join(OTHERS + METHODS))
    configure(ServerPreset.tinyllama2(), tmp_path)


def make_prompt(seed: int, n: int = 300) -> list[int]:
    return [10 + (i * seed + i // 7) % 200 for i in range(n)]


def complete(prompt, id_slot: int, **kwargs) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "id_slot": id_slot, "n_predict": 0, "cache_prompt": True, "ignore_eos": True, **kwargs})
    assert res.status_code == 200, res.body
    assert res.body["id_slot"] == id_slot
    return res.body


def compact(id_slot: int, method: str, **kwargs) -> ServerResponse:
    return server.make_request("POST", "/compact", data={"id_slot": id_slot, "method": method, "ratio": 4.0, **kwargs})


def get_kv(id_slot: int) -> dict:
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    return res.body[id_slot]["kv"]


def get_state(id_slot: int, tmp_path) -> bytes:
    """The memory of a slot, to the byte."""
    res = server.make_request("POST", f"/slots/{id_slot}?action=save", data={"filename": "state.bin"})
    assert res.status_code == 200, res.body
    return (tmp_path / "state.bin").read_bytes()


def continue_slot(prompt, id_slot: int, **kwargs) -> list[float]:
    """The log probabilities of the next tokens. All of the prompt has to come from the slot."""
    res = complete(prompt + [7, 8], id_slot, n_predict=6, n_probs=8, **kwargs)
    assert res["timings"]["cache_n"] == len(prompt)
    values = [p["logprob"] for token in res["completion_probabilities"] for p in token["top_logprobs"]]
    assert len(values) == 6 * 8 and all(math.isfinite(v) for v in values)
    return values


def largest_difference(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("n_batch", [32, 512])
@pytest.mark.parametrize("id_slot", [0, 1])
@pytest.mark.parametrize("method", METHODS)
def test_works_on_every_slot(method: str, id_slot: int, n_batch: int, tmp_path):
    global server
    server.n_batch = n_batch
    server.start()
    prompts = [make_prompt(3), make_prompt(7)]
    for i in range(2):
        complete(prompts[i], i)
    other = get_state(1 - id_slot, tmp_path)

    res = compact(id_slot, method, live_suffix_tokens=20)
    assert res.status_code == 200, res.body
    assert (res.body["applied"], res.body["outcome"], res.body["reclaimed"]) == (True, "applied", True)
    kv = get_kv(id_slot)
    assert kv["logical_tokens"] == 300 and kv["cells"] == 20
    assert res.body["compacted_tokens"] == kv["compacted_tokens"] == 70

    assert get_state(1 - id_slot, tmp_path) == other, "the other conversation has changed"
    continue_slot(prompts[id_slot], id_slot)
    continue_slot(prompts[1 - id_slot], 1 - id_slot)


@pytest.mark.parametrize("method", METHODS)
def test_the_last_batch_does_not_matter(method: str):
    """The context keeps the output of the last batch and what kind of output it is. The text starts from the prompt of its own
    slot, whoever had the last batch."""
    global server
    server.server_embeddings = True
    server.pooling = "last"
    server.n_batch = server.n_ubatch = 512
    prompts = [make_prompt(3), make_prompt(7)]
    # all of them end with the same tokens in the same cells, a request with the same prompt evaluates its last token again
    results = {}
    for last in ("own", "other", "embedding"):
        server.start()
        for i in (1, 0, 0):
            complete(prompts[i], i)
        res = server.make_request("POST", "/embedding", data={"content": prompts[1]})
        assert res.status_code == 200, res.body
        if last != "embedding":
            complete(prompts[1], 1)
        if last == "own":
            complete(prompts[0], 0)
        assert server.make_request("POST", "/slots/1?action=erase").status_code == 200
        assert get_kv(0)["cells"] == 300
        res = compact(0, method)
        assert res.status_code == 200, res.body
        assert res.body["applied"] is True
        results[last] = continue_slot(prompts[0], 0)
        server.stop()
    assert largest_difference(results["own"], results["other"]) < 1e-3
    assert largest_difference(results["own"], results["embedding"]) < 1e-3


@pytest.mark.parametrize("method", ["self_study", "context_prefill"])
def test_uses_the_adapters_of_the_slot(method: str, tmp_path):
    """The context also keeps the adapters of the last batch."""
    global server
    configure(ServerPreset.stories15m_moe(), tmp_path)
    server.lora_files = [download_file(LORA_FILE_URL)]
    prompt = make_prompt(3, 200)
    results = {}
    for name, own, last in (("same", 1.0, 1.0), ("other", 1.0, 0.0), ("none", 0.0, 0.0)):
        server.start()
        complete(prompt, 0, lora=[{"id": 0, "scale": own}])
        complete(make_prompt(7, 200), 1, lora=[{"id": 0, "scale": last}])
        res = compact(0, method)
        assert res.status_code == 200, res.body
        results[name] = continue_slot(prompt, 0, lora=[{"id": 0, "scale": own}])
        server.stop()
    assert largest_difference(results["same"], results["other"]) < 1e-3
    assert largest_difference(results["same"], results["none"]) > 0.1, "the adapter has no effect, so this shows nothing"


@pytest.mark.parametrize("method", METHODS)
def test_hybrid_model(method: str, tmp_path):
    """The text moves the recurrent state on, and no removal of cells takes it back."""
    global server
    configure(ServerPreset.small_test(), tmp_path)
    server.start()
    prompts = [make_prompt(3), make_prompt(7)]
    for i in range(2):
        complete(prompts[i], i)
    other = get_state(0, tmp_path)

    res = compact(1, method, target_tokens=100)
    assert res.status_code == 200, res.body
    assert res.body["applied"] is True
    assert get_kv(1)["logical_tokens"] == 300
    assert get_state(0, tmp_path) == other, "the other conversation has changed"
    continue_slot(prompts[1], 1)
    continue_slot(prompts[0], 0)


@pytest.mark.parametrize("method", METHODS)
def test_sliding_window(method: str, monkeypatch, tmp_path):
    """The text pushes the prompt out of the window: it has 32 tokens, and the cache keeps the last 256 positions."""
    global server
    monkeypatch.setenv("LLAMA_ARG_CTX_CHECKPOINTS", "0")  # with a checkpoint the server can repair the window
    configure(ServerPreset.tinyllama2(), tmp_path)
    server.model_hf_repo = None
    server.model_file = generated_model("gemma3-dense.gguf")
    server.override_kv = "gemma3.context_length=int:1024"  # the server does not give a slot more than that
    server.n_slots = 1
    server.n_ctx = 1024
    server.n_ubatch = 32
    server.start()
    prompt = [10 + (i * 7) % 100 for i in range(120)]  # the vocabulary has 128 tokens
    complete(prompt, 0)
    res = compact(0, method, **{"n_generate_q_sequential" if method == "sequential_on_policy" else "n_generate": 300})
    assert res.status_code == 200, res.body
    assert res.body["applied"] is True
    continue_slot(prompt, 0)


@pytest.mark.parametrize("method", METHODS)
def test_full_cache(method: str, tmp_path):
    """There is no cell for the text. A method that cannot do without it fails and leaves the conversations as they are."""
    global server
    server.n_ctx = 768
    server.start()
    prompts = [make_prompt(3, 468), make_prompt(7)]
    for i in range(2):
        complete(prompts[i], i)
    states = [get_state(i, tmp_path) for i in range(2)]

    res = compact(1, method)
    if method in ("self_study", "chunked_self_study"):
        assert res.status_code == 500, res.body
        assert get_state(1, tmp_path) == states[1]
    else:
        # the first pass of on_policy and sequential_on_policy needs no text, and context_prefill uses its own cells again
        assert res.status_code == 200, res.body
        assert res.body["applied"] is True
    assert get_state(0, tmp_path) == states[0], "the other conversation has changed"

    # with free cells it works
    assert server.make_request("POST", "/slots/0?action=erase").status_code == 200
    if res.status_code == 500:
        assert compact(1, method).status_code == 200
    continue_slot(prompts[1], 1)


@pytest.mark.parametrize("method", TEXT_METHODS)
def test_the_text_has_to_fit(method: str):
    global server
    server.n_ctx = 512
    server.n_slots = 1
    server.start()
    name = "n_generate_q_sequential" if method == "sequential_on_policy" else "n_generate"
    prompt = make_prompt(3, 492)
    revision = complete(prompt, 0)["modelai"]["slot_revision"]
    for n in (21, 2**31 - 1):
        res = compact(0, method, **{name: n})
        assert res.status_code == 400, res.body
        assert name in res.body["error"]["message"] and "room for 20 more tokens" in res.body["error"]["message"]
    assert server.make_request("GET", "/slots").body[0]["slot_revision"] == revision
    # as many as there is room for, also without a number
    for n in (20, -1, None):
        complete(prompt, 0, cache_prompt=False)
        res = compact(0, method, **{name: n})
        assert res.status_code == 200, res.body
        assert res.body["applied"] is True


def test_parameters_are_checked():
    """A compaction cannot be undone: a value that is not understood must not end up as the default or as another number."""
    global server
    server.start()
    prompt = make_prompt(3)
    revision = complete(prompt, 0)["modelai"]["slot_revision"]
    counts = ["max_queries", "n_generate", "max_queries_per_kv_head", "n_generate_q_sequential"]
    bad = [(name, value) for name in counts for value in (0, -2, 0.5, 2**31, 2**32 - 1, 2**32, 2**63, 1e300, "7", True, [1], {})]
    bad += [("n_on_policy_passes", value) for value in (-2, 101, 2**32, 1.5, "1")]
    bad += [("target_tokens", value) for value in (1, -2, 2.5, 2**32 + 50, "50", [])]
    bad += [("live_suffix_tokens", value) for value in (-1, 0.5, 2**32, "0")]
    bad += [("p0", value) for value in (-1, 300, 0.5, 2**32, "0")]
    bad += [("ratio", value) for value in (0, 0.99, -4, 1e10, 1e300, "4", True)]
    bad += [("lambda", value) for value in (-2, -0.5, 1e10, "0")]
    bad += [("nnls_iters", value) for value in (-2, 1001, 0.5, "2")]
    bad += [("method", value) for value in (1, True, [], "", "unknown")]
    bad += [("reclaim", value) for value in (0, 1, "false")]
    for name, value in bad:
        res = compact(0, **{"method": "solver", name: value})
        assert res.status_code == 400, (name, value, res.body)
        assert res.body["error"]["type"] == "invalid_request_error", (name, value, res.body)
    slot = server.make_request("GET", "/slots").body[0]
    assert (slot["slot_revision"], slot["kv"]["compacted_tokens"], slot["kv"]["cells"]) == (revision, 0, 300)

    # -1 and null are the automatic values
    for value in (-1, None):
        complete(prompt, 0, cache_prompt=False)
        res = compact(0, "solver", **{name: value for name in counts + ["n_on_policy_passes", "target_tokens", "lambda", "nnls_iters"]})
        assert res.status_code == 200, res.body
        assert res.body["compacted_tokens"] == 75


def test_context_prefill_starts_at_the_first_token():
    global server
    server.start()
    complete(make_prompt(3), 0)
    res = compact(0, "context_prefill", p0=8)
    assert res.status_code == 400 and "p0" in res.body["error"]["message"], res.body
    assert get_kv(0)["compacted_tokens"] == 0


@pytest.mark.parametrize("method", OTHERS + METHODS)
def test_reports_the_tokens_that_it_keeps(method: str):
    """nonuniform gives every head its own budget. Where the heads agree, fewer tokens than asked are enough."""
    global server
    server.start()
    complete(make_prompt(3), 0)
    res = compact(0, method, target_tokens=100, live_suffix_tokens=30)
    assert res.status_code == 200, res.body
    n_kept = get_kv(0)["compacted_tokens"]
    assert res.body["compacted_tokens"] == n_kept
    assert res.body["compression_ratio"] == pytest.approx(270 / n_kept)
    assert n_kept < 100 if method == "nonuniform" else n_kept == 100


def test_nonuniform_needs_tokens_for_every_head():
    global server
    server.start()
    prompt = make_prompt(3)
    revision = complete(prompt, 0)["modelai"]["slot_revision"]
    # 5 layers with 4 heads
    res = compact(0, "nonuniform", target_tokens=39)
    assert res.status_code == 400 and "40" in res.body["error"]["message"], res.body
    assert server.make_request("GET", "/slots").body[0]["slot_revision"] == revision
    assert compact(0, "nonuniform", target_tokens=40).status_code == 200
    continue_slot(prompt, 0)
