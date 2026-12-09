"""Protocol lock (python/mapoc/protocol.py) and the scored output channel (registry._out1)."""
import json
from types import SimpleNamespace

import numpy as np

from mapoc import protocol
from mapoc.eval.registry import _out1


def _setup(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPOC_DATA", str(tmp_path))
    (tmp_path / "manifests").mkdir()
    for name in ("a_test", "b_dev"):
        (tmp_path / "manifests" / f"{name}.jsonl").write_text(json.dumps({"item_id": name}) + "\n")
    monkeypatch.setattr(protocol, "MANIFESTS", {"test": ["a_test"], "dev": ["b_dev"]})
    monkeypatch.setattr(protocol, "LOCK", tmp_path / "lock.json")


def test_lock_check_status(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    assert protocol.status("a_test") == {"locked": None}
    assert protocol.check() and "no lock file" in protocol.check()[0]
    lock = protocol.make_lock()
    assert set(lock["manifests"]) == {"test", "dev"} and protocol.check() == []
    st = protocol.status("a_test")
    assert st["eval_code_match"] and st["split"] == "test" and st["manifest_locked"]
    assert protocol.status("not_in_protocol")["manifest_locked"] is False
    (tmp_path / "manifests" / "a_test.jsonl").write_text("changed\n")
    assert protocol.check() == ["test manifest changed: a_test"]
    assert protocol.status("a_test")["manifest_locked"] is False


def test_new_protocol_manifest_must_be_locked(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    protocol.make_lock()
    (tmp_path / "manifests" / "c_new.jsonl").write_text("{}\n")
    monkeypatch.setattr(protocol, "MANIFESTS", {"test": ["a_test", "c_new"], "dev": ["b_dev"]})
    assert protocol.check() == ["test manifest not in lock: c_new"]


def test_scored_output_channel_follows_ref_mic():
    out = np.arange(12, dtype=float).reshape(3, 4)                 # 3-channel NS output
    np.testing.assert_array_equal(_out1(SimpleNamespace(out=out, ref_mic=2)), out[2])
    mono = out[:1]                                                  # BF output (or single-channel NS)
    np.testing.assert_array_equal(_out1(SimpleNamespace(out=mono, ref_mic=2)), mono[0])
