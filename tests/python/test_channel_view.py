"""Single-channel view (mapoc.datasets.channel_view): per-mic truths are sliced to the chosen mic, shared ones kept,
item keys unchanged, and the AEC metrics on the view equal the per-mic values of the full item."""
import json

import numpy as np

from mapoc.audio import read_wav, write_wav
from mapoc.datasets import channel_view
from mapoc.eval.registry import Ctx, REGISTRY
from mapoc.manifest import Item, read_manifest, write_manifest


def test_view_slices_per_mic_truth(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPOC_DATA", str(tmp_path))
    fs, n, M = 16000, 16000, 3
    rng = np.random.default_rng(0)
    d = tmp_path / "derived" / "src" / "a"
    d.mkdir(parents=True)
    echo = rng.standard_normal((M, n)).astype(np.float32) * np.array([[1.0], [0.5], [0.25]], np.float32)
    noise = 0.01 * rng.standard_normal((M, n)).astype(np.float32)
    write_wav(d / "mic.wav", echo + noise, fs)
    write_wav(d / "echo_truth.wav", echo, fs)
    write_wav(d / "noise_truth.wav", noise, fs)
    write_wav(d / "render_ref.wav", rng.standard_normal((1, n)).astype(np.float32), fs)
    (d / "activity.json").write_text(json.dumps({"far_st": [[0, n]], "near_st": [], "double_talk": [], "num_samples": n}))
    refs = {k: f"derived/src/a/{k}.wav" for k in ("echo_truth", "noise_truth", "render_ref")}
    refs["activity"] = "derived/src/a/activity.json"
    it = Item(dataset="t", release="r", split="test", item_id="a", license="-", real_or_sim="synthetic",
              mic="derived/src/a/mic.wav", native_fs=fs, runner_fs=fs, array_id="arr", num_mics=M,
              channel_ids=[0, 1, 2], mic_xyz_m=[[0.0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]], num_refs=1,
              references=refs, ref_mic=0)
    write_manifest([it], tmp_path / "manifests" / "src.jsonl")

    channel_view.build("src", mic=1)
    (v,) = read_manifest(tmp_path / "manifests" / "src_mic1.jsonl")
    assert v.key == it.key and v.num_mics == 1 and v.array_id == "arr_mic1" and v.channel_ids == [1]
    assert v.mic_xyz_m == [[0.1, 0, 0]] and v.ref_mic == 0
    assert v.references["render_ref"] == refs["render_ref"] and v.references["activity"] == refs["activity"]
    np.testing.assert_array_equal(read_wav(v.path(v.references["echo_truth"]))[0], echo[[1]])
    np.testing.assert_array_equal(read_wav(v.path(v.mic))[0], (echo + noise)[[1]])

    # same "AEC output" (half the echo left) -> view ERLE == the full item's ERLE of mic 1
    full_out, view_out = tmp_path / "o_full", tmp_path / "o_view"
    full_out.mkdir(); view_out.mkdir()
    write_wav(full_out / "out.wav", 0.5 * echo + noise, fs)
    write_wav(view_out / "out.wav", (0.5 * echo + noise)[[1]], fs)
    ef = REGISTRY["erle_per_mic"].fn(Ctx(it, full_out, {}))
    ev = REGISTRY["erle_per_mic"].fn(Ctx(v, view_out, {}))
    assert abs(ev["erle_mean"] - ef["erle_m1"]) < 1e-6
