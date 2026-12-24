"""Device-recording adapter (mapoc.datasets.device_rec): component mixing and raw items, on fake 'recordings'
made by the SYN generator (echo-only with a loopback channel, near-only, noise-only), plus the device-effect
SceneSpec fields (speaker distortion, bulk delay, clock drift) and product balancing in syn_track."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from mapoc.audio import read_wav, write_wav
from mapoc.datasets.synth import SceneSpec, _delay_drift, _speaker_distort, generate_scene, speechlike
from mapoc.geometry import ArrayGeometry

REPO = Path(__file__).resolve().parents[2]
pytest.importorskip("pyroomacoustics")
FS = 16000


def _components(delay_ms=40.0):
    n = 6 * FS
    rng = np.random.default_rng(3)
    near, far = speechlike(2 * n, FS, rng, f0=120.0), speechlike(2 * n, FS, rng, f0=220.0)
    noise = [rng.standard_normal(2 * n).astype(np.float32) * 0.1]
    geom = ArrayGeometry.load(REPO / "configs" / "arrays" / "uca6_r4.63cm.yaml")
    base = dict(fs=FS, duration_s=6.0, rt60_s=0.3, seed=5, talker_az_deg=40.0)
    echo = generate_scene(SceneSpec(**base, snr_db=None, num_refs=1, ser_db=None, far_on_s=(0, 1), near_on_s=(0, 0),
                                    ref_delay_ms=delay_ms), geom, near, [far], noise)
    nearsc = generate_scene(SceneSpec(**base, snr_db=None, num_refs=0), geom, near, None, noise)
    noisesc = generate_scene(SceneSpec(**base, snr_db=0.0, num_refs=0), geom, near, None, noise)
    return echo, nearsc, noisesc


def _session(tmp_path, monkeypatch, delay_ms=40.0):
    monkeypatch.setenv("MAPOC_DATA", str(tmp_path / "data"))
    echo, near, noise = _components(delay_ms)
    rec = tmp_path / "session" / "rec"
    rec.mkdir(parents=True)
    # 'recordings': 6 mics + 1 loopback channel in one WAV (SOF layout); near/noise have a silent loopback channel
    write_wav(rec / "echo_a.wav", np.concatenate([echo["echo_truth"], echo["render_ref"]]), FS)
    write_wav(rec / "near_p1.wav", np.concatenate([near["near_truth"], np.zeros((1, near["mic"].shape[-1]))]), FS)
    write_wav(rec / "noise_a.wav", np.concatenate([noise["noise_truth"], np.zeros((1, noise["mic"].shape[-1]))]), FS)
    write_wav(rec / "live_far.wav", np.concatenate([echo["mic"], echo["render_ref"]]), FS)
    cfg = {"name": "t358", "array": "uca6_r4.63cm", "runner_fs": [FS],
           "capture": {"mic_channels": [0, 1, 2, 3, 4, 5], "ref_channels": [6], "ref_mic": 0},
           "components": [{"id": "echo_a", "kind": "echo", "file": "rec/echo_a.wav", "volume": 60},
                          {"id": "near_p1", "kind": "near", "file": "rec/near_p1.wav", "az_deg": 40.0, "dist_m": 1.0},
                          {"id": "noise_a", "kind": "noise", "file": "rec/noise_a.wav", "noise_type": "white"}],
           "mix": {"n_items": 3, "seed": 1, "duration_s": 4, "scenarios": ["far_st", "far_st_then_dt", "double_talk"],
                   "ser_db": [0], "snr_db": [20], "sir_db": [None]},
           "raw": [{"id": "live_far", "file": "rec/live_far.wav", "scenario": "far_st", "az_deg": 40.0}]}
    p = tmp_path / "session" / "session.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_mix_items_sum_to_mic_and_hit_levels(tmp_path, monkeypatch):
    from mapoc.datasets import device_rec
    from mapoc.manifest import read_manifest
    p = _session(tmp_path, monkeypatch)
    paths = device_rec.build(p)
    assert [x.name for x in paths] == ["t358_mix_16k.jsonl", "t358_raw_16k.jsonl"]
    items = list(read_manifest(paths[0]))
    assert [it.conditions["scenario"] for it in items] == ["far_st", "far_st_then_dt", "double_talk"]
    for it in items:
        assert it.real_or_sim == "derived_semi_synthetic" and it.capture_chain == "replay_rerecord"
        mic, _ = read_wav(it.path(it.mic))
        parts = [read_wav(it.path(it.references[k]))[0] for k in ("echo_truth", "near_truth", "noise_truth")
                 if k in it.references]
        np.testing.assert_allclose(mic, sum(parts), atol=1e-5)
        # the device's loopback delay survives the mixing (40 ms bulk + ~3 ms acoustic / RIR offset)
        assert 40.0 <= it.conditions["est_bulk_delay_ms"] <= 46.0
        assert json.loads(it.path(it.references["doa_truth"]).read_text())["sources"][0]["az_deg"] == 40.0
    dt = items[2]
    near, _ = read_wav(dt.path(dt.references["near_truth"]))
    echo, _ = read_wav(dt.path(dt.references["echo_truth"]))
    from mapoc.datasets.synth import _active, _pow
    ser = 10 * np.log10(_pow(near[0], _active(near[0], FS)) / _pow(echo[0], _active(echo[0], FS)))
    assert ser == pytest.approx(0.0, abs=0.05)


def test_raw_items_and_clipping_refused(tmp_path, monkeypatch):
    from mapoc.datasets import device_rec
    from mapoc.manifest import read_manifest
    p = _session(tmp_path, monkeypatch)
    raw = list(read_manifest(device_rec.build(p, only="raw")[0]))
    assert len(raw) == 1 and raw[0].real_or_sim == "real" and raw[0].conditions["erle_valid"]
    assert raw[0].num_refs == 1 and "near_truth" not in raw[0].references
    x, _ = read_wav(p.parent / "rec" / "near_p1.wav")
    x[0, 100] = 1.0
    write_wav(p.parent / "rec" / "near_p1.wav", x, FS)
    with pytest.raises(ValueError, match="clipping"):
        device_rec.build(p, only="mix")


def test_speaker_distortion_level_and_delay_drift():
    rng = np.random.default_rng(0)
    x = speechlike(5 * FS, FS, rng) * 0.1
    from scipy.signal import butter, sosfilt
    xl = sosfilt(butter(2, 150, "highpass", fs=FS, output="sos"), x)
    for nl in (-30.0, -20.0):
        y = _speaker_distort(x, FS, nl, 150.0)
        a = np.dot(y, xl) / np.dot(xl, xl)
        assert 10 * np.log10(np.mean((y - a * xl) ** 2) / np.mean((a * xl) ** 2)) == pytest.approx(nl, abs=1.5)
    y = _delay_drift(x, FS, 250.0, 0.0)
    np.testing.assert_array_equal(y[4000:], x[:-4000])
    y = _delay_drift(x, FS, 0.0, 50.0)          # 50 ppm over 5 s: the end is 4 samples ahead
    c = np.correlate(y[-8000:], x[-8000:], "full")
    assert np.argmax(c) - 7999 == -4


def test_product_balance_and_profiles(tmp_path, monkeypatch):
    from mapoc.datasets import syn_track
    monkeypatch.setenv("MAPOC_DATA", str(tmp_path / "data"))
    spec = {"name": "t_aecx", "fs": FS, "arrays": ["uca4_r4.63cm"], "n_items_per_array": 4, "seed": 1, "duration_s": 2,
            "sources": {"near": "speechlike", "far": "speechlike", "noise": "white"},
            "balance": ["scenario", "profile"], "balance_mode": "product", "estimate_bulk_delay": True,
            "profiles": {"linear": {}, "delay": {"ref_delay_ms": 100}},
            "sample": {"snr_db": [20], "ser_db": [0], "num_refs": [1], "scenario": ["far_st", "double_talk"],
                       "profile": ["linear", "delay"]}}
    sp = tmp_path / "spec.yaml"
    sp.write_text(yaml.safe_dump(spec))
    from mapoc.manifest import read_manifest
    items = list(read_manifest(syn_track.build(str(sp))))
    combos = [(it.conditions["scenario"], it.conditions["device_profile"]) for it in items]
    assert sorted(combos) == sorted([(s, p) for s in ("far_st", "double_talk") for p in ("linear", "delay")])
    for it in items:
        d = it.conditions["est_bulk_delay_ms"]
        assert (100.0 <= d <= 106.0) if it.conditions["device_profile"] == "delay" else (0.0 <= d <= 6.0)
