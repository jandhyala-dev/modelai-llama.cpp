"""A compacted slot next to the server features that copy, pause or save the state of a slot."""
import math
import os
import shutil
import tempfile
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
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    yield
    server.stop()
    os.remove(server.log_path)


# the model has 512 tokens, the first N_SAME tokens do not depend on the seed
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
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        return f.read()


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

    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(complete_twice, seed)
        while not running.done() and not any(slot["is_processing"] for slot in server.make_request("GET", "/slots").body):
            pass
        compact(0, live_suffix_tokens=64)  # the reclaim moves the live suffix to the first cells
        assert running.result() == reference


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
    complete(prompt, n_predict=1)
    compact(0)
    if feature == "context shift":
        res = complete(prompt, n_predict=300, n_discard=16, n_probs=1)
        assert res["truncated"] is True
        assert res["tokens_predicted"] == 300
    else:
        # without the tokens [20, 40): the ones after them move by -20
        res = complete(prompt[:20] + prompt[40:], n_cache_reuse=64, n_probs=1)
        assert res["timings"]["cache_n"] == len(prompt) - 20 - 1
    assert all(p["logprob"] is not None for p in res["completion_probabilities"])
    assert n_compacted(0) > 0
    assert "applying K-shift to compacted tokens" in read_log()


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

