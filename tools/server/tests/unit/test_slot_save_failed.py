"""A slot file is replaced when its new version is complete: the state, the context checkpoints, the draft state and the name of the
conversation. A save that fails at any of them answers with an error and leaves the last good file, and so does a server that is
killed in between.
tests/test-state-file.cpp has the functions of the library."""
import os
import re
import signal
import struct
import subprocess
import threading

import pytest
import requests
from utils import *

if os.name == "nt":
    pytest.skip("the disk is made full with setrlimit()", allow_module_level=True)

import resource

FILE = "slot.bin"

server = ServerPreset.tinyllama2()


@pytest.fixture(autouse=True)
def create_server(tmp_path, monkeypatch):
    global server
    # the limits for the size of a file would also stop the driver of a GPU, which writes caches of its own. Metal's does so at the
    # start of every process that looks at the device, also if nothing runs on it
    monkeypatch.setenv("LLAMA_ARG_DEVICE", "none")
    monkeypatch.setenv("GGML_METAL_DEVICES", "0")
    server = ServerPreset.tinyllama2()
    server.slot_save_path = str(tmp_path)
    server.temperature = 0.0
    server.n_slots = 1
    server.cache_ram = 0


def use_checkpoints_and_draft():
    """A sliding window needs context checkpoints, which follow the state in the file, and the draft follows them."""
    global server
    path = server.slot_save_path
    server = ServerPreset.tinygemma3()
    server.slot_save_path = path
    server.temperature = 0.0
    server.n_slots = 1
    server.cache_ram = 0
    server.n_ubatch = 32
    server.model_draft_hf_repo = "ggml-org-dev/tinygemma3-GGUF:Q8_0"  # the file of the target
    server.spec_type = "draft-simple"


def start(monkeypatch, max_file_size=None, kill=False):
    """max_file_size: every file that the server writes ends there, as on a full disk
    kill: the system kills the server at the first write behind that point, instead of an error for the write"""
    def limit_file_size():
        signal.signal(signal.SIGXFSZ, signal.SIG_DFL if kill else signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_size, max_file_size))

    popen = subprocess.Popen

    def limited_popen(*args, **kwargs):
        if kill:
            kwargs.update(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # the log can be a file too
        return popen(*args, **kwargs, preexec_fn=limit_file_size)

    with monkeypatch.context() as m:
        if max_file_size is not None:
            m.setattr(subprocess, "Popen", limited_popen)
        server.start()


BASE = "The quick brown fox jumps over the lazy dog. " * 12


def complete(prompt, n_predict=8):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "id_slot": 0, "cache_prompt": True, "n_predict": n_predict,
    })
    assert res.status_code == 200, res.body
    return res.body


def slot_action(action):
    return server.make_request("POST", f"/slots/0?action={action}", data={"filename": FILE})


def read_file():
    with open(os.path.join(server.slot_save_path, FILE), "rb") as f:
        return f.read()


OTHER = BASE + "Another story, which must not replace the first one."

files = {}  # the conversations are the same in all tests of a model, so each worker makes their files once


def make_file(monkeypatch, prompt):
    start(monkeypatch)
    complete(prompt)
    res = slot_action("save")
    assert res.status_code == 200, res.body
    data = read_file()
    assert res.body["n_written"] == len(data)
    server.stop()
    return data


def make_good_file(monkeypatch):
    """The file of a first conversation, and how a server goes on after it restores it."""
    key = (server.model_hf_repo, "good")
    if key not in files:
        good = make_file(monkeypatch, BASE + "The first story is a happy one.")
        files[key] = good, restored(monkeypatch)
    with open(os.path.join(server.slot_save_path, FILE), "wb") as f:
        f.write(files[key][0])
    return files[key]


def make_other_file(monkeypatch):
    """The file that a complete save of the other conversation writes. The good one stays where it is."""
    key = (server.model_hf_repo, "other")
    if key not in files:
        path = os.path.join(server.slot_save_path, FILE)
        os.rename(path, path + ".good")
        files[key] = make_file(monkeypatch, OTHER)
        os.replace(path + ".good", path)
    return files[key]


def restored(monkeypatch):
    """Restores the file in a new process. The second prompt goes back to a checkpoint, where there are any."""
    start(monkeypatch)
    res = slot_action("restore")
    assert res.status_code == 200, res.body
    first  = complete(BASE + "The first story is a happy one. And then")
    second = complete(BASE + "But the second one is sad.")
    server.stop()
    return res.body["n_restored"], res.body["n_read"], *((r["timings"]["prompt_n"], r["content"]) for r in (first, second))


def check_failed_save(monkeypatch, good, want, limit, message):
    start(monkeypatch, max_file_size=limit)
    complete(OTHER)
    res = slot_action("save")
    assert res.status_code == 500, res.body
    assert message in res.body["error"]["message"]
    # the slot itself is as good as before
    assert complete(OTHER + " It")["timings"]["cache_n"] > 0
    server.stop()

    assert read_file() == good
    assert os.listdir(server.slot_save_path) == [FILE], "something is left behind"
    assert restored(monkeypatch) == want


@pytest.mark.parametrize("room", ["nothing", "4096 bytes", "all but the last byte"])
def test_failed_save_keeps_the_last_good_file(monkeypatch, room):
    good, want = make_good_file(monkeypatch)
    size = len(make_other_file(monkeypatch))
    limit = {"nothing": 0, "4096 bytes": 4096, "all but the last byte": size - 1}[room]
    check_failed_save(monkeypatch, good, want, limit, "Unable to save slot")


def find_limit(monkeypatch, part, room):
    """A size at which the file of the other conversation ends in the middle of one of its parts."""
    other = make_other_file(monkeypatch)
    offset = {
        "checkpoints":  other.find(struct.pack("<II", 0x504b4353, 1)),  # "SCKP"
        "draft":        other.rfind(struct.pack("<II", 0x54464453, 1)), # "SDFT"
        "conversation": other.rfind(struct.pack("<II", 0x54484353, 1)), # "SCHT"
        "adapters":     other.rfind(struct.pack("<II", 0x41524c53, 1)), # "SLRA"
    }
    assert 0 < offset["checkpoints"] < offset["draft"] < offset["conversation"] < offset["adapters"], "the file does not have all parts"
    if part == "state":
        return offset["checkpoints"] // 2
    if room == "its start":
        return offset[part] + 12
    return {"draft": offset["conversation"], "conversation": offset["adapters"], "adapters": len(other)}[part] - 1


# the last bytes of an appendix are written when the file is closed
@pytest.mark.parametrize("part,room,message", [
    ("checkpoints",  "its start",             "incomplete context checkpoints"),
    ("draft",        "its start",             "incomplete draft state"),
    ("draft",        "all but the last byte", "incomplete draft state"),
    ("conversation", "its start",             "incomplete conversation"),
    ("conversation", "all but the last byte", "incomplete conversation"),
    ("adapters",     "its start",             "incomplete adapters"),
    ("adapters",     "all but the last byte", "incomplete adapters"),
])
def test_failed_append_keeps_the_last_good_file(monkeypatch, part, room, message):
    use_checkpoints_and_draft()
    good, want = make_good_file(monkeypatch)
    check_failed_save(monkeypatch, good, want, find_limit(monkeypatch, part, room), message)


@pytest.mark.parametrize("part,room", [
    ("state",        "half of it"),
    ("checkpoints",  "its start"),
    ("draft",        "its start"),
    ("draft",        "all but the last byte"),
    ("conversation", "all but the last byte"),
    ("adapters",     "all but the last byte"),
])
def test_server_that_is_killed_during_a_save(monkeypatch, part, room):
    """The last good file is there, byte for byte, and a new server goes on from it. What was written has another name, does not
    disturb anything, and can be deleted: one file, or two if the state itself was cut, which the library writes on its own."""
    use_checkpoints_and_draft()
    good, want = make_good_file(monkeypatch)
    limit = find_limit(monkeypatch, part, room)

    start(monkeypatch, max_file_size=limit, kill=True)
    complete(OTHER)
    process = server.process
    with pytest.raises(requests.exceptions.ConnectionError):
        slot_action("save")
    assert process.wait(timeout=10) == -signal.SIGXFSZ
    server.stop()

    assert read_file() == good
    names = sorted(os.listdir(server.slot_save_path))
    assert names[-1] == FILE and len(names) == (3 if part == "state" else 2)
    for name in names[:-1]:
        assert re.fullmatch(r"llama-state-[0-9a-f]{16}\.tmp", name)
        assert os.path.getsize(os.path.join(server.slot_save_path, name)) <= limit
    assert restored(monkeypatch) == want

    # the next save replaces the file
    assert make_file(monkeypatch, OTHER) == make_other_file(monkeypatch)
    assert sorted(os.listdir(server.slot_save_path)) == names


def test_first_save_that_fails_leaves_no_file(monkeypatch):
    start(monkeypatch, max_file_size=4096)
    complete(BASE)
    # the new version is gone when the client gets the answer. If the server answers first, a try sees the file from time to time
    for _ in range(20):
        assert slot_action("save").status_code == 500
        assert os.listdir(server.slot_save_path) == []


@pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root can write everywhere")
def test_save_into_a_read_only_directory(monkeypatch):
    good, want = make_good_file(monkeypatch)
    start(monkeypatch)
    complete(OTHER)
    os.chmod(server.slot_save_path, 0o555)
    try:
        res = slot_action("save")
    finally:
        os.chmod(server.slot_save_path, 0o755)
    assert res.status_code == 500
    assert "Unable to save slot: failed to create a new version" in res.body["error"]["message"]
    assert read_file() == good

    # the server goes on, and the next save works
    res = slot_action("save")
    assert res.status_code == 200
    assert len(read_file()) == res.body["n_written"]
    server.stop()


def test_save_keeps_the_file_private(monkeypatch):
    start(monkeypatch)
    complete(BASE)
    path = os.path.join(server.slot_save_path, FILE)
    with open(path, "wb") as f:
        f.write(b"an older file")
    os.chmod(path, 0o600)
    assert slot_action("save").status_code == 200
    assert os.stat(path).st_mode & 0o777 == 0o600


def test_restore_while_the_file_is_replaced(monkeypatch):
    """The parts of the file are read one after the other. If another process replaces the file in between, the restore gets
    one version or says that it did not."""
    use_checkpoints_and_draft()
    path = os.path.join(server.slot_save_path, FILE)
    versions = {}
    start(monkeypatch)
    for name, end in (("one", "The first story is a happy one."), ("two", "Another story, and it is a longer one than that.")):
        complete(BASE + end)
        res = slot_action("save")
        assert res.status_code == 200
        versions[res.body["n_written"]] = read_file()
        assert server.make_request("POST", "/slots/0?action=erase").status_code == 200
    assert len(versions) == 2

    stop = threading.Event()

    def replace():
        i = 0
        while not stop.is_set():
            for data in versions.values():
                tmp = os.path.join(server.slot_save_path, f"other-{i}")
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, path)
                i += 1

    writer = threading.Thread(target=replace)
    writer.start()
    try:
        n_ok = 0
        for _ in range(60):
            res = slot_action("restore")
            if res.status_code == 200:
                assert res.body["n_read"] in versions, "parts of two versions"
                n_ok += 1
            else:
                assert "the file was replaced while it was read" in res.body["error"]["message"] or res.status_code == 400
    finally:
        stop.set()
        writer.join()
    res = slot_action("restore")
    assert res.status_code == 200 and res.body["n_read"] in versions
    print(f"{n_ok} of 60 restores next to a writer")
