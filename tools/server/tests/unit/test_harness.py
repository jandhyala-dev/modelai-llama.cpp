"""Tests of the test harness (fork)."""

import pytest
from utils import *


@pytest.mark.parametrize("server_host", ["127.0.0.1", "0.0.0.0"])
def test_start_refuses_a_port_that_is_taken(server_host: str):
    """The test would talk to the other server, and pass or fail for the wrong reason."""
    other = ServerPreset.tinyllama2()
    other.model_alias = "other"
    other.start()

    server = ServerPreset.tinyllama2()
    server.server_host = server_host
    with pytest.raises(OSError, match="is in use by another process"):
        server.start()
    assert server.process is None
    assert other.make_request("GET", "/v1/models").body["data"][0]["id"] == "other"

    other.stop()
    server.start()
    assert server.make_request("GET", "/v1/models").body["data"][0]["id"] == "tinyllama-2"
