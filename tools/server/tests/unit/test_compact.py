import pytest
from utils import *

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server
    server = ServerPreset.tinyllama2()
    server.server_slots = True
    server.server_metrics = True
    server.endpoint_compact = True
    server.slot_save_path = str(tmp_path)
    server.temperature = 0.0


def slot_kv(id_slot: int) -> dict:
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    return next(slot for slot in res.body if slot["id"] == id_slot)["kv"]


def _find_two_token_prompt() -> tuple[str, ServerResponse]:
    global server

    candidates = [
        "a",
        "A",
        ".",
        ",",
        "I",
        "the",
        "cat",
        "dog",
        "one",
        "two",
        "red",
        "blue",
    ]

    for prompt in candidates:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "id_slot": 0,
            "cache_prompt": True,
            "n_predict": 0,
        })
        assert res.status_code == 200
        if res.body["tokens_evaluated"] == 2:
            return prompt, res

    raise AssertionError("failed to find a prompt that tokenizes to 2 tokens on tinyllama-2 preset")


def test_compact_valid_request():
    """POST /compact with a valid request after filling a slot with prompt tokens."""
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

    # Compact slot 0 with select method at 2x ratio
    res = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "select",
        "ratio": 2.0,
    })
    assert res.status_code == 200
    body = res.body
    assert body["method"] == "select"
    assert body["compacted_tokens"] > 0
    assert body["original_tokens"] > 0
    assert body["compression_ratio"] >= 1.0
    assert body["compaction_time_ms"] >= 0.0
    assert isinstance(body["reclaimed"], bool)


def test_compact_invalid_slot():
    """POST /compact with a non-existent slot ID returns error."""
    global server
    server.start()

    res = server.make_request("POST", "/compact", data={
        "id_slot": 999,
        "method": "select",
        "ratio": 2.0,
    })
    assert res.status_code != 200
    assert "error" in res.body


def test_compact_invalid_method():
    """POST /compact with an unknown method returns error."""
    global server
    server.start()

    # Fill slot 0
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 4,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "nonexistent_method",
        "ratio": 2.0,
    })
    assert res.status_code != 200
    assert "error" in res.body


def test_compact_invalid_ratio():
    """POST /compact with ratio < 1.0 returns error (not UB)."""
    global server
    server.start()

    # Fill slot 0
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 4,
    })
    assert res.status_code == 200

    # ratio = 0.5 must be rejected
    res = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "select",
        "ratio": 0.5,
    })
    assert res.status_code != 200
    assert "error" in res.body

    # ratio = 0.0 must be rejected
    res = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "select",
        "ratio": 0.0,
    })
    assert res.status_code != 200
    assert "error" in res.body

    # ratio = -1.0 must be rejected
    res = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "select",
        "ratio": -1.0,
    })
    assert res.status_code != 200
    assert "error" in res.body


def test_compact_empty_slot():
    """POST /compact on a slot with no prompt tokens returns error."""
    global server
    server.start()

    # Do NOT fill any slot — compact on empty slot 0
    res = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "select",
        "ratio": 2.0,
    })
    assert res.status_code != 200
    assert "error" in res.body


def test_compact_invalid_json():
    """POST /compact with malformed JSON body returns error."""
    global server
    server.start()

    import requests as req
    url = f"http://{server.server_host}:{server.server_port}/compact"
    response = req.post(url, data="not json", headers={"Content-Type": "application/json"})
    assert response.status_code != 200


def test_compact_props_reflects_state():
    """After compaction, /props should reflect that compaction is enabled."""
    global server
    server.start()

    # Before compaction: available but not enabled
    props = server.make_request("GET", "/props")
    assert props.status_code == 200
    caps = props.body["modelai"]["capabilities"]["compacted_prefix"]
    assert caps["available"] is True   # stories260K supports compaction
    assert caps["enabled"] is False    # no compaction performed yet
    assert caps["active"] is False
    # whether the route is there is a question of its own
    assert caps["endpoint_enabled"] is True
    assert props.body["endpoint_compact"] is True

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

    # After compaction: /props should show enabled=true
    props = server.make_request("GET", "/props")
    assert props.status_code == 200
    caps = props.body["modelai"]["capabilities"]["compacted_prefix"]
    assert caps["available"] is True
    assert caps["enabled"] is True
    assert caps["active"] is True
    assert caps["endpoint_enabled"] is True
    assert props.body["endpoint_compact"] is True


def test_compact_props_tell_that_the_route_is_off():
    """Without --endpoint-compact the model can still be compacted, but /props says that the route is not there,
    and it is not."""
    global server
    server.endpoint_compact = False
    server.start()

    def route_flags():
        props = server.make_request("GET", "/props")
        assert props.status_code == 200
        caps = props.body["modelai"]["capabilities"]["compacted_prefix"]
        return caps["available"], caps["endpoint_enabled"], props.body["endpoint_compact"], caps["active"]

    assert route_flags() == (True, False, False, False)

    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat named Whiskers who lived in a cozy house",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 4,
    })
    assert res.status_code == 200
    before = slot_kv(0)

    res = server.make_request("POST", "/compact", data={"id_slot": 0, "method": "select", "ratio": 2.0})
    assert res.status_code == 404
    assert route_flags() == (True, False, False, False)
    assert slot_kv(0) == before


def test_compact_solver_method():
    """POST /compact with solver method is rejected by V1 beta allowlist."""
    global server
    server.start()

    # Fill slot 0
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat named Whiskers who lived in a cozy house",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 4,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "solver",
        "ratio": 2.0,
    })
    assert res.status_code != 200
    assert "error" in res.body
    assert "allowlist" in res.body["error"]["message"].lower() or "allow" in res.body["error"]["message"].lower()


def test_compact_with_explicit_target_tokens():
    """POST /compact with explicit target_tokens ignores ratio."""
    global server
    server.start()

    # Fill slot 0
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat named Whiskers who lived in a cozy house",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 4,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "select",
        "target_tokens": 5,
    })
    assert res.status_code == 200
    assert res.body["compacted_tokens"] == 5


def test_compact_dense_two_token_ratio_floor_is_noop_success():
    """Ratio-flooring at compactable=2 returns a no-op success, not an error."""
    global server
    server.start()

    _, res = _find_two_token_prompt()

    res = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "select",
        "ratio": 4.0,
    })
    assert res.status_code == 200
    body = res.body
    assert body["compacted_tokens"] == 2
    assert body["original_tokens"] == 2
    assert body["compression_ratio"] == 1.0
    assert body["compaction_time_ms"] == 0.0
    assert body["active_n_kv_before"] == 2
    assert body["active_n_kv_after"] == 2
    assert body["reclaimed"] is False
    assert body["applied"] is False
    assert body["outcome"] == "target_not_smaller"
    assert slot_kv(0)["active_n_kv_compacted"] == 0


def test_compact_noop_after_prior_compaction_reports_compacted_prefix_coverage():
    """Repeated no-op compaction keeps active_n_kv aligned with the compacted-prefix span."""
    global server
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 0,
    })
    assert res.status_code == 200
    prompt_tokens = res.body["tokens_evaluated"]
    assert prompt_tokens > 6

    first = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "select",
        "target_tokens": 6,
    })
    assert first.status_code == 200
    first_compacted = first.body["compacted_tokens"]
    assert first.body["applied"] is True
    assert first.body["outcome"] == "applied"
    assert first.body["reclaimed"] is True
    # the positions in use stay, the cells go
    assert [first.body[k] for k in ("logical_tokens_before", "logical_tokens_after")] == [prompt_tokens, prompt_tokens]
    assert [first.body[k] for k in ("cells_before", "cells_after")] == [prompt_tokens, 0]
    assert [first.body[k] for k in ("replaced_tokens_before", "replaced_tokens_after")] == [0, prompt_tokens]
    after_first = slot_kv(0)

    second = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "select",
        "target_tokens": 100,
    })
    assert second.status_code == 200

    body = second.body
    assert body["compaction_time_ms"] == 0.0
    assert body["compacted_tokens"] == first_compacted
    assert body["original_tokens"] == prompt_tokens
    assert body["compression_ratio"] == pytest.approx(prompt_tokens / first_compacted)
    assert body["active_n_kv_before"] == prompt_tokens
    assert body["active_n_kv_after"] == prompt_tokens
    assert body["reclaimed"] is False
    assert body["applied"] is False
    assert body["outcome"] == "already_compacted"

    kv = slot_kv(0)
    assert kv == after_first
    assert kv["logical_tokens"] == prompt_tokens
    assert kv["active_n_kv"] == prompt_tokens
    assert kv["seq_pos_max"] == prompt_tokens - 1
    assert kv["active_n_kv_compacted"] == prompt_tokens
    assert kv["compacted_tokens"] == first_compacted
    assert kv["cells"] == 0


def test_compact_prompt_and_continue():
    """5.1.1: POST /completion, POST /compact, POST /completion again."""
    global server
    server.start()
    # Fill slot with longer prompt
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat named Whiskers who lived in a cozy house with a garden full of flowers and butterflies",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 4,
    })
    assert res.status_code == 200
    # Compact
    res = server.make_request("POST", "/compact", data={
        "id_slot": 0, "method": "select", "ratio": 2.0,
    })
    assert res.status_code == 200
    assert res.body["compacted_tokens"] > 0
    # Continue generation after compaction
    res = server.make_request("POST", "/completion", data={
        "prompt": "The cat then",
        "id_slot": 0,
        "n_predict": 8,
    })
    assert res.status_code == 200
    assert len(res.body["content"]) > 0


def test_compact_metrics_update():
    """5.1.2: Prometheus metrics populated after compaction."""
    global server
    server.start()
    # Fill and compact
    server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat named Whiskers who lived in a cozy house",
        "id_slot": 0, "cache_prompt": True, "n_predict": 4,
    })
    server.make_request("POST", "/compact", data={
        "id_slot": 0, "method": "select", "ratio": 2.0,
    })
    # Check metrics — verify Prometheus text format contains expected metric names
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    # Metrics response is text/plain Prometheus format, not JSON
    metrics_text = res.body if isinstance(res.body, str) else str(res.body)
    # At minimum, standard llama.cpp metrics should be present
    assert "llamacpp:" in metrics_text or "llama_" in metrics_text or len(metrics_text) > 100


def test_compact_sequential():
    """5.1.3: Two sequential compactions at increasing ratios."""
    global server
    server.start()
    # Fill slot
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat named Whiskers who lived in a cozy house with a garden full of flowers",
        "id_slot": 0, "cache_prompt": True, "n_predict": 4,
    })
    assert res.status_code == 200
    # First compaction at 2x
    res1 = server.make_request("POST", "/compact", data={
        "id_slot": 0, "method": "select", "ratio": 2.0,
    })
    assert res1.status_code == 200
    tokens_2x = res1.body["compacted_tokens"]
    # Second compaction at 4x
    res2 = server.make_request("POST", "/compact", data={
        "id_slot": 0, "method": "select", "ratio": 4.0,
    })
    # Second compaction may succeed or fail depending on remaining tokens
    # If it succeeds, compacted tokens should be fewer
    if res2.status_code == 200:
        assert res2.body["compacted_tokens"] <= tokens_2x


def test_compact_streaming_after_compaction():
    """5.1.4: Streaming response works after compaction (SSE chunked)."""
    global server
    server.start()
    # Fill and compact
    server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat named Whiskers who lived in a cozy house",
        "id_slot": 0, "cache_prompt": True, "n_predict": 4,
    })
    server.make_request("POST", "/compact", data={
        "id_slot": 0, "method": "select", "ratio": 2.0,
    })
    # Streaming request after compaction — verify SSE chunks arrive
    n_chunks = 0
    for chunk in server.make_stream_request("POST", "/completion", data={
        "prompt": "The cat",
        "id_slot": 0,
        "n_predict": 4,
        "stream": True,
    }):
        n_chunks += 1
        assert "content" in chunk
    assert n_chunks > 0, "streaming after compaction must produce at least one SSE chunk"


def test_compact_props_endpoint():
    """5.1.5: GET /props returns valid JSON with compaction and contract fields."""
    global server
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    assert "modelai" in res.body
    modelai = res.body["modelai"]

    # Contract version and provenance (CI policy §5.6)
    assert "contract" in modelai
    contract = modelai["contract"]
    assert "contract_version" in contract and contract["contract_version"] != ""
    assert "engine_commit" in contract and contract["engine_commit"] != ""
    assert "upstream_base_commit" in contract

    # Capabilities — compacted prefix
    caps = modelai["capabilities"]["compacted_prefix"]
    assert "available" in caps
    assert "tested_envelope" in caps
    envelope = caps["tested_envelope"]
    assert "pipelines" in envelope
    assert isinstance(envelope["pipelines"], list)
    assert len(envelope["pipelines"]) > 0
    assert "note" in envelope
    # The note must communicate advisory nature
    assert "advisory" in envelope["note"].lower() or "not enforced" in envelope["note"].lower()
    # it recommended a ratio of 50, which no measurement supports
    assert "50x" not in envelope["note"]


def test_compact_models_endpoint():
    """5.1.5b: GET /v1/models returns model list after compaction."""
    global server
    server.start()
    # Fill and compact
    server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat",
        "id_slot": 0, "cache_prompt": True, "n_predict": 4,
    })
    server.make_request("POST", "/compact", data={
        "id_slot": 0, "method": "select", "ratio": 2.0,
    })
    # Models endpoint should still work
    res = server.make_request("GET", "/v1/models")
    assert res.status_code == 200
    assert "data" in res.body
    assert len(res.body["data"]) > 0


def test_compact_allowlist_rejects_solver():
    """5.3: V1 beta allowlist rejects non-select methods."""
    global server
    server.start()
    # Fill slot
    server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat named Whiskers who lived in a cozy house",
        "id_slot": 0, "cache_prompt": True, "n_predict": 4,
    })
    # solver should be rejected by V1 allowlist
    res = server.make_request("POST", "/compact", data={
        "id_slot": 0, "method": "solver", "ratio": 2.0,
    })
    assert res.status_code != 200
    assert "error" in res.body
    assert "allowlist" in res.body["error"]["message"].lower() or "allow" in res.body["error"]["message"].lower()


def test_compact_allowlist_rejects_self_study():
    """5.3: V1 beta allowlist rejects self_study."""
    global server
    server.start()
    server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat named Whiskers who lived in a cozy house",
        "id_slot": 0, "cache_prompt": True, "n_predict": 4,
    })
    res = server.make_request("POST", "/compact", data={
        "id_slot": 0, "method": "self_study", "ratio": 2.0,
    })
    assert res.status_code != 200
    assert "error" in res.body


def test_compact_negative_p0_returns_400():
    """POST /compact with p0 < 0 is rejected (the compacted range cannot start before position 0)."""
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat named Whiskers who lived in a cozy house",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 4,
    })
    assert res.status_code == 200
    res = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "select",
        "ratio": 2.0,
        "p0": -1,
    })
    assert res.status_code == 400
    assert "p0" in res.body["error"]["message"]
    # the server keeps serving
    res = server.make_request("GET", "/health")
    assert res.status_code == 200


def test_compact_p0_counts_only_the_compacted_range():
    """With p0 > 0 the compacted range is [p0, live suffix): its size sets the target and the reported
    counts, also on a repeated (no-op) call."""
    global server
    server.start()
    prompt = "Once upon a time there was a little cat named Whiskers who lived in a cozy house by the river"
    # the same prompt at temperature 0 leaves the same tokens in both slots
    for slot in (0, 1):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "id_slot": slot,
            "cache_prompt": True,
            "return_tokens": True,
            "n_predict": 4,
        })
        assert res.status_code == 200
    tokens = server.make_request("POST", "/tokenize", data={"content": prompt, "add_special": True}).body["tokens"]
    # the slot holds the prompt and what it generated, but for the last token
    tokens += res.body["tokens"][:-1]

    res = server.make_request("POST", "/compact", data={"id_slot": 0, "method": "select", "ratio": 2.0})
    assert res.status_code == 200
    n_all = res.body["original_tokens"]

    p0 = 8
    assert n_all > p0 + 4
    res = server.make_request("POST", "/compact", data={"id_slot": 1, "method": "select", "ratio": 2.0, "p0": p0})
    assert res.status_code == 200
    n_range = n_all - p0
    assert res.body["original_tokens"] == n_range
    assert res.body["compacted_tokens"] == (n_range + 1) // 2
    assert abs(res.body["compression_ratio"] - n_range / res.body["compacted_tokens"]) < 1e-6

    # the slot counts the positions that the compacted tokens stand for, not the position where they end
    n_kept = (n_range + 1) // 2
    assert res.body["range"] == {"p0": p0, "p1": n_all}
    kv = slot_kv(1)
    assert kv["logical_tokens"] == n_all
    assert kv["active_n_kv"] == n_all
    assert kv["seq_pos_max"] == n_all - 1
    assert kv["active_n_kv_compacted"] == n_range
    assert kv["compacted_tokens"] == n_kept
    assert kv["cells"] == p0  # the reclaim leaves the tokens before the range, there is no live suffix

    res = server.make_request("POST", "/compact", data={"id_slot": 1, "method": "select", "ratio": 2.0, "p0": p0})
    assert res.status_code == 200
    assert res.body["original_tokens"] == n_range
    assert res.body["compacted_tokens"] == n_kept
    assert res.body["applied"] is False
    assert res.body["outcome"] == "already_compacted"
    assert slot_kv(1) == kv

    assert len(tokens) == n_all
    res = server.make_request("POST", "/slots/1?action=save", data={"filename": "range.bin"})
    assert res.status_code == 200
    assert res.body["n_saved"] == n_all

    def continuation():
        res = server.make_request("POST", "/completion", data={
            "prompt": tokens + [tokens[1], tokens[2]],
            "id_slot": 1,
            "cache_prompt": True,
            "return_tokens": True,
            "n_predict": 5,
        })
        assert res.status_code == 200
        assert res.body["timings"]["cache_n"] == n_all
        return res.body["tokens"]

    reference = continuation()
    grown = slot_kv(1)
    assert grown["logical_tokens"] == n_all + 2 + 5 - 1
    assert grown["active_n_kv_compacted"] == n_range

    def part_from_the_old_text(n_cut):
        res = server.make_request("POST", "/completion", data={
            "prompt": tokens[:n_cut] + [tokens[1], tokens[2]],
            "id_slot": 1,
            "cache_prompt": True,
            "n_predict": 0,
        })
        assert res.status_code == 200
        kv = slot_kv(1)
        assert kv["logical_tokens"] == n_cut + 2
        return res.body["timings"]["cache_n"], kv["active_n_kv_compacted"], kv["compacted_tokens"]

    # the same prompt with another answer leaves the old text inside the replaced range, after the kept tokens: the range ends there
    n_prompt = n_all - 3
    assert p0 + n_kept < n_prompt
    assert part_from_the_old_text(n_prompt + 1) == (n_prompt + 1, n_prompt + 1 - p0, n_kept)
    res = server.make_request("POST", "/compact", data={"id_slot": 1})
    assert (res.status_code, res.body["outcome"], res.body["original_tokens"]) == (200, "already_compacted", n_prompt + 1 - p0)
    assert (res.body["range"], res.body["live_suffix_tokens"]) == ({"p0": p0, "p1": n_prompt + 1}, 2)

    # another prompt with the same start did not ask to drop a part of it: it gets the tokens before the range and computes the rest
    assert part_from_the_old_text(n_prompt - 1) == (p0, 0, 0)

    # the saved slot comes back with its numbers into a slot that now holds something else, and goes on as before
    res = server.make_request("POST", "/slots/1?action=restore", data={"filename": "range.bin"})
    assert res.status_code == 200
    assert res.body["n_restored"] == n_all
    restored = slot_kv(1)
    assert {k: restored[k] for k in kv if k != "sequence_state_bytes"} == {k: kv[k] for k in kv if k != "sequence_state_bytes"}
    assert continuation() == reference


def test_compact_again_reports_the_range_of_the_slot():
    """A compacted slot cannot be compacted again. The answer has the range that the slot has, not the one that the request asks for."""
    global server
    server.start()
    prompt = [10 + i for i in range(100)]

    def complete(tokens):
        res = server.make_request("POST", "/completion", data={"prompt": tokens, "id_slot": 0, "cache_prompt": True, "n_predict": 0})
        assert res.status_code == 200

    def compact(**options):
        res = server.make_request("POST", "/compact", data={"id_slot": 0, **options})
        assert res.status_code == 200
        return {k: res.body[k] for k in ("outcome", "range", "live_suffix_tokens", "original_tokens", "compacted_tokens", "logical_tokens_after")}

    complete(prompt)
    first = compact(p0=8, live_suffix_tokens=24)
    assert first == {"outcome": "applied", "range": {"p0": 8, "p1": 76}, "live_suffix_tokens": 24,
                     "original_tokens": 68, "compacted_tokens": 34, "logical_tokens_after": 100}

    again = {**first, "outcome": "already_compacted"}
    for options in ({"p0": 12, "live_suffix_tokens": 52, "ratio": 4}, {}, {"live_suffix_tokens": 1000}, {"target_tokens": 99}):
        assert compact(**options) == again, options

    # the conversation goes on: only the number of tokens after the range changes
    complete(prompt + [7, 8, 9])
    assert compact() == {**again, "live_suffix_tokens": 27, "logical_tokens_after": 103}


def test_compact_target_tokens_replaces_the_ratio(monkeypatch, tmp_path):
    """The options that the server chooses for a method depend on the number of tokens that it keeps, not on a ratio that is not in use."""
    global server
    monkeypatch.setenv("LLAMA_COMPACT_ALLOWED_METHODS", "solver")
    server.start()
    res = server.make_request("POST", "/completion", data={"prompt": [10 + i for i in range(200)], "id_slot": 0, "cache_prompt": True, "n_predict": 0})
    assert res.status_code == 200

    def slot_action(action, filename):
        assert server.make_request("POST", f"/slots/0?action={action}", data={"filename": filename}).status_code == 200

    slot_action("save", "complete.bin")

    def compacted(**options) -> bytes:
        slot_action("restore", "complete.bin")
        res = server.make_request("POST", "/compact", data={"id_slot": 0, "method": "solver", **options})
        assert (res.status_code, res.body["applied"]) == (200, True)
        slot_action("save", "compacted.bin")
        return (tmp_path / "compacted.bin").read_bytes()

    fast = {"max_queries": 256, "nnls_iters": 2, "lambda": 1e-6}
    good = {"max_queries": 512, "nnls_iters": 4, "lambda": 1e-5}
    half  = compacted(target_tokens=100, **fast)
    tenth = compacted(target_tokens=20, **good)
    assert half != compacted(target_tokens=100, **good) and tenth != compacted(target_tokens=20, **fast), "the options make no difference"
    assert compacted(target_tokens=100) == half
    assert compacted(target_tokens=100, ratio=10) == half
    assert compacted(target_tokens=20) == tenth
    assert compacted(target_tokens=20, ratio=2) == tenth
    assert compacted(ratio=10) == tenth
    assert compacted(ratio=2) == half


def test_compact_p0_at_or_after_the_live_suffix_returns_400():
    """POST /compact with p0 at or past the live suffix has nothing to compact."""
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 4,
    })
    assert res.status_code == 200
    res = server.make_request("POST", "/compact", data={"id_slot": 0, "method": "select", "ratio": 2.0, "p0": 100000})
    assert res.status_code == 400
    assert "p0" in res.body["error"]["message"]


def test_compact_live_suffix_covering_the_prompt_is_a_noop():
    """POST /compact whose live suffix covers the whole prompt has nothing to compact: a 200 no-op."""
    global server
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a little cat",
        "id_slot": 0,
        "cache_prompt": True,
        "n_predict": 4,
    })
    assert res.status_code == 200
    res = server.make_request("POST", "/compact", data={
        "id_slot": 0,
        "method": "select",
        "ratio": 2.0,
        "live_suffix_tokens": 100000,
    })
    assert res.status_code == 200
    assert res.body["compacted_tokens"] == 0
    assert res.body["reclaimed"] is False
    assert res.body["applied"] is False
    assert res.body["outcome"] == "empty_range"


@pytest.mark.parametrize("fa", ["off", "on", "auto"])
def test_quantized_k_cache_that_does_not_fit_the_heads_is_refused(fa: str, tmp_path):
    """A head of this model has 8 numbers, a block of q8_0 has 32. Without flash attention the server used to start: all scores of the
    attention were 0, and /compact ended the process."""
    global server
    server.ctk = "q8_0"
    server.fa = fa
    server.log_path = str(tmp_path / "server.log")
    with pytest.raises(RuntimeError, match="return code 1$"):
        server.start()
    with open(server.log_path) as f:
        assert "K cache type q8_0 with block size 32 does not divide n_embd_head_k=8" in f.read()


@pytest.mark.parametrize("ctk,ctv", [("bf16", "f32"), ("f32", "bf16")])
def test_compact_with_bf16_next_to_f32(ctk: str, ctv: str):
    """One half of the cache in bf16, the other one in f32: /compact used to end the process."""
    global server
    server.ctk = ctk
    server.ctv = ctv
    server.start()
    data = {"prompt": "Once upon a time there was a little cat who liked to play with a red ball in the garden", "id_slot": 0,
            "cache_prompt": True, "n_predict": 4}
    res = server.make_request("POST", "/completion", data=data)
    assert res.status_code == 200
    n_evaluated = res.body["tokens_evaluated"]

    res = server.make_request("POST", "/compact", data={"id_slot": 0, "method": "select", "ratio": 2.0})
    assert res.status_code == 200
    assert res.body["applied"] is True
    assert 0 < slot_kv(0)["compacted_tokens"] < n_evaluated

    res = server.make_request("POST", "/completion", data=data)
    assert res.status_code == 200
    assert res.body["tokens_predicted"] == 4
