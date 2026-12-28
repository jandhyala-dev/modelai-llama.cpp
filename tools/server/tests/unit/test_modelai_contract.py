import os
import re
import tempfile
import threading
import time

import pytest
import requests
from utils import *

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.server_slots = True
    server.server_metrics = True
    server.temperature = 0.0
    server.endpoint_compact = True  # /compact is opt-in (--endpoint-compact); without it every /compact test sees a 404


# ---------------------------------------------------------------------------
# 1. /props — modelai section structure
# ---------------------------------------------------------------------------

def test_props_modelai_contract_section():
    """/props response contains modelai.contract with name and version."""
    global server
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert "modelai" in res.body

    modelai = res.body["modelai"]
    assert "contract" in modelai
    contract = modelai["contract"]
    assert contract["name"] == "modelai-llama.cpp"
    assert isinstance(contract["contract_version"], str)
    assert len(contract["contract_version"]) > 0


def test_props_modelai_capabilities_compacted_prefix():
    """/props response contains modelai.capabilities.compacted_prefix."""
    global server
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200

    caps = res.body["modelai"]["capabilities"]
    assert "compacted_prefix" in caps
    cp = caps["compacted_prefix"]
    assert "available" in cp
    assert isinstance(cp["available"], bool)
    assert "enabled" in cp
    assert isinstance(cp["enabled"], bool)


def test_props_modelai_runtime_memory():
    """/props response contains modelai.runtime.memory with allocated_context_bytes."""
    global server
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200

    runtime = res.body["modelai"]["runtime"]
    assert "memory" in runtime
    mem = runtime["memory"]
    assert "allocated_context_bytes" in mem
    assert isinstance(mem["allocated_context_bytes"], (int, float))
    assert mem["allocated_context_bytes"] >= 0


def test_props_modelai_runtime_kv():
    """/props response contains modelai.runtime.kv with active_n_kv_total."""
    global server
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200

    runtime = res.body["modelai"]["runtime"]
    assert "kv" in runtime
    kv = runtime["kv"]
    assert "active_n_kv_total" in kv
    assert isinstance(kv["active_n_kv_total"], (int, float))
    assert kv["active_n_kv_total"] >= 0


# ---------------------------------------------------------------------------
# 2. /metrics — modelai_* Prometheus metrics
# ---------------------------------------------------------------------------

REQUIRED_MODELAI_METRICS = [
    "llamacpp:modelai_allocated_model_bytes",
    "llamacpp:modelai_allocated_context_bytes",
    "llamacpp:modelai_allocated_compute_bytes",
    "llamacpp:modelai_active_n_kv_total",
    "llamacpp:modelai_active_n_kv_max",
    "llamacpp:modelai_sequence_state_bytes_total",
    "llamacpp:modelai_prompt_tokens_per_second",
    "llamacpp:modelai_predicted_tokens_per_second",
    "llamacpp:modelai_compacted_prefix_available",
    "llamacpp:modelai_compacted_prefix_enabled",
]


def test_metrics_has_all_modelai_metrics():
    """/metrics contains every required modelai_* Prometheus metric."""
    global server
    server.start()
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    metrics_text = res.body if isinstance(res.body, str) else str(res.body)
    for metric_name in REQUIRED_MODELAI_METRICS:
        assert metric_name in metrics_text, f"missing metric: {metric_name}"


def test_metrics_modelai_values_are_numeric():
    """/metrics modelai_* metric values are valid numbers (not NaN, not empty)."""
    global server
    server.start()
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    metrics_text = res.body if isinstance(res.body, str) else str(res.body)

    for metric_name in REQUIRED_MODELAI_METRICS:
        # Match lines like: llamacpp:modelai_foo 123.45
        # Skip comment/type lines starting with #
        pattern = rf'^{re.escape(metric_name)}\s+([\d.eE+\-]+)'
        match = re.search(pattern, metrics_text, re.MULTILINE)
        assert match is not None, f"no numeric value found for {metric_name}"
        value_str = match.group(1)
        value = float(value_str)
        assert not (value != value), f"{metric_name} has NaN value"  # NaN check


# ---------------------------------------------------------------------------
# 3. /compact — success path (needs prompt loaded in slot)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_compact_returns_valid_response():
    """POST /compact with valid params returns 200 with compaction_time_ms > 0."""
    global server
    server.start()

    # Fill slot 0 with prompt tokens
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat named Whiskers who lived in a cozy house",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 4,
    })
    assert res.status_code == 200

    # Compact slot 0
    res = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "select",
        "ratio": 2.0,
    })
    assert res.status_code == 200
    body = res.body
    assert body["compaction_time_ms"] > 0
    assert body["original_tokens"] > body["compacted_tokens"]


def test_compact_empty_slot_returns_4xx():
    """POST /compact on an empty slot returns 4xx, not 500."""
    global server
    server.start()

    # No prompt loaded — compact on empty slot
    res = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "select",
        "ratio": 2.0,
    })
    # Must be a client error (4xx), not a server error (5xx)
    assert 400 <= res.status_code < 500, \
        f"expected 4xx for empty slot, got {res.status_code}"
    assert "error" in res.body


# ---------------------------------------------------------------------------
# 4. /compact — invalid slot returns 400, not 500
# ---------------------------------------------------------------------------

def test_compact_invalid_slot_returns_400():
    """POST /compact with non-existent slot ID returns 400, not 500."""
    global server
    server.start()

    res = server.make_request("POST", "/compact", data={
        "id_slot": 999,
        "method": "select",
        "ratio": 2.0,
    })
    assert 400 <= res.status_code < 500, \
        f"expected 4xx for invalid slot, got {res.status_code}"
    assert "error" in res.body


def test_compact_negative_slot_returns_400():
    """POST /compact with negative slot ID returns 400, not 500."""
    global server
    server.start()

    res = server.make_request("POST", "/compact", data={
        "id_slot": -1,
        "method": "select",
        "ratio": 2.0,
    })
    assert 400 <= res.status_code < 500, \
        f"expected 4xx for negative slot, got {res.status_code}"
    assert "error" in res.body


# ---------------------------------------------------------------------------
# 6. /v1/chat/completions and /completion — id_slot in response
# ---------------------------------------------------------------------------

def test_chat_completion_omits_id_slot():
    """/v1/chat/completions has no id_slot of its own (m-18), only in the modelai block (and in verbose output), as in
    snapshots/chat_completion.json; /completion and /compact report it."""
    global server
    server.start()
    res = server.make_request("POST", "/v1/chat/completions", data={
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 4,
    })
    assert res.status_code == 200
    assert "id_slot" not in res.body, "id_slot is not a field of the OpenAI-compatible response"
    assert isinstance(res.body["modelai"]["id_slot"], int)


def test_completion_contains_id_slot():
    """/completion response includes id_slot as integer."""
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Hi",
        "n_predict": 4,
    })
    assert res.status_code == 200
    assert "id_slot" in res.body, "missing id_slot in completion response"
    assert isinstance(res.body["id_slot"], int), \
        f"id_slot should be int, got {type(res.body['id_slot'])}"


# ---------------------------------------------------------------------------
# KV numbers while the server decodes
# ---------------------------------------------------------------------------

def test_kv_stats_while_decoding():
    """/slots, /metrics and /props are answered during a decode, which changes the KV cache at the same time."""
    global server
    server.n_slots = 4
    server.n_ctx = 8192
    server.kv_unified = True
    server.n_predict = -1
    server.start()

    t_start = time.time()
    errors = []
    slots_seen = []

    def run(fn, t_begin, t_end, t_pause):
        try:
            # one connection per thread: thousands of short ones use up the local ports
            with requests.Session() as session:
                time.sleep(t_begin)
                while time.time() < t_start + t_end and not errors:
                    fn(session)
                    time.sleep(t_pause)
        except Exception as e:
            errors.append(repr(e))

    def generate(seed):
        prompt = [10 + (seed * 31 + i * 7) % 400 for i in range(600)]
        def fn(session):
            res = session.post(server.make_url("/completion"), json={
                "prompt": prompt, "n_predict": 400, "ignore_eos": True, "cache_prompt": False,
            }, timeout=60)
            assert res.status_code == 200, res.text
        return fn

    def poll(path):
        def fn(session):
            res = session.get(server.make_url(path), timeout=60)
            assert res.status_code == 200, res.text
            if path == "/slots":
                slots_seen.append(res.json())
        return fn

    # many requests at once, then only a few: nearly all of these arrive during a decode
    jobs = [(generate(i), 0, 9, 0) for i in range(4)]
    jobs += [(poll(path), 0, 6, 0) for path in ["/slots", "/slots", "/slots", "/metrics", "/metrics", "/props"]]
    jobs += [(poll("/slots"), 6, 9, 0.02)]
    threads = [threading.Thread(target=run, args=job) for job in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert server.process is not None
    assert server.process.poll() is None, f"the server stopped with exit code {server.process.poll()}"
    assert not errors, errors[0]

    # the numbers of a slot belong together, and only the batch that is being decoded can be missing
    n_cells = set()
    for slot in (slot for slots in slots_seen for slot in slots):
        kv = slot["kv"]
        assert kv["active_n_kv"] == (kv["seq_pos_max"] - kv["seq_pos_min"] + 1 if kv["seq_pos_max"] >= 0 else 0), slot
        if slot["is_processing"] and slot["n_prompt_tokens_processed"] > 0:
            n_tokens = slot["n_prompt_tokens_processed"] + slot["next_token"][0]["n_decoded"]
            assert 0 <= n_tokens - kv["active_n_kv"] <= server.n_batch, slot
            n_cells.add(kv["active_n_kv"])
    assert len(n_cells) > 1
    assert len({slot["kv"]["sequence_state_bytes"] for slots in slots_seen for slot in slots}) > 1

    # an idle server reports the current state
    slots = server.make_request("GET", "/slots").body
    kv = server.make_request("GET", "/props").body["modelai"]["runtime"]["kv"]
    assert not any(slot["is_processing"] for slot in slots)
    assert kv["active_n_kv_total"] == sum(slot["kv"]["active_n_kv"] for slot in slots) > 0
    assert kv["sequence_state_bytes_total"] == sum(slot["kv"]["sequence_state_bytes"] for slot in slots) > 0


def test_stats_of_a_model_without_kv_cache():
    """An embedding model reports empty KV numbers, and the stats do not log a warning at every decode."""
    global server
    server = ServerPreset.bert_bge_small()
    server.server_slots = True
    server.server_metrics = True
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    try:
        server.start()
        for i in range(10):
            res = server.make_request("POST", "/v1/embeddings", data={"input": f"hello {i}"})
            assert res.status_code == 200
        assert server.make_request("GET", "/metrics").status_code == 200
        modelai = server.make_request("GET", "/props").body["modelai"]
        assert modelai["capabilities"]["compacted_prefix"]["available"] is False
        assert modelai["runtime"]["kv"]["active_n_kv_total"] == 0
        for slot in server.make_request("GET", "/slots").body:
            assert (slot["kv"]["seq_pos_min"], slot["kv"]["seq_pos_max"], slot["kv"]["active_n_kv"]) == (-1, -1, 0)
        with open(server.log_path, encoding="utf-8", errors="replace") as f:
            assert f.read().count("unrecognized memory type") == 1  # when the model is loaded
    finally:
        server.stop()
        os.remove(server.log_path)


@pytest.mark.parametrize("n_prompt", [18, 40])
def test_short_session_on_a_hybrid_model(n_prompt: int):
    """#21831, #21903: a prompt of less than 64 tokens gets a checkpoint too, so the next turn does not start over."""
    global server
    server = ServerPreset.tinylfm3omni()
    server.n_slots = 1
    server.cache_ram = 0
    server.start()

    def complete(prompt):
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": 4, "temperature": 0.0})
        assert res.status_code == 200
        return res.body["timings"]

    prompt = [1000 + i for i in range(n_prompt)]
    assert complete(prompt)["cache_n"] == 0
    # the next turn differs near the end: the state goes back to the checkpoint 4 tokens before the end
    assert complete(prompt[:-2] + [5000 + i for i in range(10)])["cache_n"] == n_prompt - 4
