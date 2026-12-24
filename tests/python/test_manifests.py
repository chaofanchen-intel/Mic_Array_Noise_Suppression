"""Checks on the built protocol manifests (docs/Evaluation_Protocol.md §1). Data is not in git: a manifest that has
not been built on this machine is skipped.

Generic (every protocol manifest): Item.validate, unique keys, mic file channels / fs, geometry shape, every
reference exists, waveform truths have the mic length and the right channel count, activity runs are well formed,
doa_truth is valid. Dataset-specific semantics follow below.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mapoc.geometry import ArrayGeometry
from mapoc.manifest import data_root, read_manifest
from mapoc.protocol import MANIFESTS

ALL = MANIFESTS["test"] + MANIFESTS["dev"]
VIEWS = [m for m in ALL if m.endswith("_mic0")]        # single-channel views (protocol §1.5)
CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "arrays"
MULTI_CH_TRUTH = ("near_truth", "echo_truth", "noise_truth")


def _items(name):
    p = data_root() / "manifests" / f"{name}.jsonl"
    if not p.exists():
        pytest.skip(f"{name} not built")
    items = list(read_manifest(p))        # read_manifest runs Item.validate on every line
    assert items, f"{name} is empty"
    return items


def _check_doa_truth(t: dict, n: int, fs: int):
    assert isinstance(t["static"], bool)
    if t["static"]:
        assert t["sources"]
        for s in t["sources"]:
            assert -180 < s["az_deg"] <= 180
            assert s.get("el_deg") is None or -90 <= s["el_deg"] <= 90
            assert s.get("dist_m") is None or s["dist_m"] > 0
        return
    assert t["fs"] == fs
    fr = t["frames"]
    assert fr
    idx = np.array([f[0] for f in fr])
    assert np.all(np.diff(idx) > 0), "frames not ascending"
    assert idx[0] >= 0 and idx[-1] < n
    step = np.diff(idx)
    assert step.size == 0 or np.all(step % step.min() == 0), "frames not on a regular grid"
    for _, srcs in fr:
        assert isinstance(srcs, list)
        for s in srcs:
            assert len(s) == 2 and -180 < s[0] <= 180
            assert s[1] is None or -90 <= s[1] <= 90


@pytest.mark.parametrize("name", ALL)
def test_manifest(name):
    items = _items(name)
    assert len({it.key for it in items}) == len(items), "duplicate item keys"
    for it in items:
        mi = sf.info(str(it.path(it.mic)))
        assert mi.channels == it.num_mics and mi.samplerate == it.runner_fs, (it.key, mi.channels, mi.samplerate)
        assert it.resampler == ("none" if it.runner_fs == it.native_fs else "soxr_vhq") or it.conditions.get("upsampled")
        if it.mic_xyz_m is not None:
            assert np.asarray(it.mic_xyz_m).shape == (it.num_mics, 3)
        if it.ref_mic is not None:
            assert 0 <= it.ref_mic < it.num_mics
        for k, rel in it.references.items():
            p = it.path(rel)
            assert p.exists(), (it.key, k, rel)
            if p.suffix == ".wav" and k in (*MULTI_CH_TRUTH, "clean_target", "render_ref"):
                i = sf.info(str(p))
                assert i.samplerate == it.runner_fs and i.frames == mi.frames, (it.key, k, i.frames, mi.frames)
                want = it.num_refs if k == "render_ref" else 1 if k == "clean_target" else it.num_mics
                assert i.channels == want, (it.key, k, i.channels)
        if it.num_refs:
            assert it.has("render_ref") and it.render_ref_source != "none"
        if it.has("activity"):
            a = json.loads(it.path(it.references["activity"]).read_text())
            assert a["num_samples"] == mi.frames and "near_st" in a and "double_talk" in a, it.key
            for key, runs in a.items():
                if not isinstance(runs, list):
                    continue                  # informational keys (source, per_source)
                prev = 0
                for s, e in runs:
                    assert 0 <= prev <= s < e <= a["num_samples"], (it.key, key, s, e)
                    prev = e
        if it.has("doa_truth"):
            _check_doa_truth(json.loads(it.path(it.references["doa_truth"]).read_text()), mi.frames, it.runner_fs)


# ------------------------------------------------------------------ AEC (SYN, AEC Challenge, SMARD)

@pytest.mark.parametrize("name", [m for m in ALL if m.startswith(("aecc_", "smard_"))])
def test_real_aec_semantics(name):
    for it in _items(name):
        assert it.real_or_sim == "real" and it.license_class == "unknown"
        assert it.num_refs == 1 and it.render_ref_source == "dataset_loopback"
        a = json.loads(it.path(it.references["activity"]).read_text())
        far = sum(e - s for s, e in a["far_st"])
        if it.conditions["scenario"] == "far_st":
            assert far > 0.3 * a["num_samples"], it.key          # ERLE needs far-end single-talk samples
        else:
            assert far == 0, it.key                              # real double talk: no ERLE ground truth
        if it.dataset == "smard" and name not in VIEWS:
            assert it.num_mics == 6 and it.array_id == "smard_uca_sub6"
            assert it.conditions["tdoa_rms_err_samples"] < 2.0, it.key   # geometry / channel order check


@pytest.mark.parametrize("name", [m for m in ALL if m.startswith(("syn_bench_aec", "syn_dev_aec"))])
def test_syn_aec(name):
    items = _items(name)
    scen = {it.conditions["scenario"] for it in items}
    assert {"far_st", "far_st_then_dt", "double_talk"} <= scen
    assert all(it.num_refs == 1 for it in items)
    assert all(it.num_mics == 1 for it in items) if name in VIEWS else any(it.num_mics == 6 for it in items)
    for it in items:
        if it.conditions["scenario"] == "far_st_path_change":
            assert 0 < it.conditions["path_change_sample"] < sf.info(str(it.path(it.mic))).frames
        if it.runner_fs > 16000:
            assert it.native_fs == 16000 and it.conditions.get("upsampled") is True


@pytest.mark.parametrize("name", VIEWS)
def test_single_channel_view(name):
    """Each view item is mic 0 of the same item of the source manifest (same key, conditions, render_ref)."""
    src = {it.key: it for it in _items(name.removesuffix("_mic0"))}
    items = _items(name)
    assert {it.key for it in items} == set(src)
    for it in items:
        s = src[it.key]
        assert it.num_mics == 1 and it.ref_mic == 0 and it.array_id == f"{s.array_id}_mic0"
        assert it.channel_ids == s.channel_ids[:1] and it.references["render_ref"] == s.references["render_ref"]
        assert {k: v for k, v in it.conditions.items() if not k.startswith("view_")} == s.conditions
        assert it.group == s.group
        for k in MULTI_CH_TRUTH:
            assert (k in it.references) == (k in s.references)
            if k in it.references:
                assert sf.info(str(it.path(it.references[k]))).channels == 1


# ------------------------------------------------------------------ RealMAN / LOCATA

@pytest.mark.parametrize("name", [m for m in ALL if m.startswith(("realman_", "locata_"))])
def test_array_geometry_matches_config(name):
    for it in _items(name):
        assert it.license_class == "commercial_ok"
        geom = ArrayGeometry.load(CONFIGS / f"{it.array_id}.yaml")
        assert list(geom.channel_ids) == it.channel_ids
        # LOCATA: per-recording measured geometry (OptiTrack), agrees with the yaml to < 1 cm (checked in build)
        np.testing.assert_allclose(geom.mic_xyz_m, it.mic_xyz_m, atol=1e-4 if it.dataset == "realman" else 1e-2)
        np.testing.assert_allclose(np.mean(it.mic_xyz_m, 0), 0, atol=1e-3)     # origin = array centroid
        assert {"doa_truth", "activity"} <= set(it.references)


@pytest.mark.parametrize("name", [m for m in ALL if m.startswith("realman_")])
def test_realman_specifics(name):
    items = _items(name)
    for it in items:
        assert it.num_mics == 7 and it.channel_ids[it.ref_mic] == 0      # dp_speech target is at CH0
        assert {"clean_target", "near_truth", "noise_truth"} <= set(it.references)
        assert it.conditions["scene"] and it.group["scene"] and it.group["speaker"]
        t = json.loads(it.path(it.references["doa_truth"]).read_text())
        assert t["static"] == (not it.conditions["moving_source"])
    # mixture = near_truth + noise_truth (spot check)
    it = items[0]
    x = sf.read(str(it.path(it.mic)), dtype="float64")[0]
    s = sf.read(str(it.path(it.references["near_truth"])), dtype="float64")[0]
    n = sf.read(str(it.path(it.references["noise_truth"])), dtype="float64")[0]
    assert np.max(np.abs(x - s - n)) < 1e-4


@pytest.mark.parametrize("name", [m for m in ALL if m.startswith("locata_")])
def test_locata_specifics(name):
    items = _items(name)
    tasks = {it.conditions["task"] for it in items}
    assert {1, 3} <= tasks and not tasks & {5, 6}
    for it in items:
        t = json.loads(it.path(it.references["doa_truth"]).read_text())
        assert t["static"] == (it.conditions["task"] == 1)


# ------------------------------------------------------------------ real recordings without clean target

@pytest.mark.parametrize("name", [m for m in ALL if m.startswith(("dipco_", "ami_", "dns5_"))])
def test_no_truth_sets(name):
    items = _items(name)
    for it in items:
        assert not set(it.references) & {"clean_target", "near_truth", "noise_truth"}, it.key
        if it.dataset in ("dipco", "ami"):
            assert it.license_class == "commercial_ok" and it.mic_xyz_m is not None
            assert sf.info(str(it.path(it.mic))).duration >= 2.0          # protocol selection rule (§1.4)
        else:
            assert it.license_class == "unknown" and it.num_mics == 1 and it.runner_fs == 48000


@pytest.mark.parametrize("name", [m for m in ALL if m.startswith("starss23_")])
def test_starss23_speech_only(name):
    for it in _items(name):
        t = json.loads(it.path(it.references["doa_truth"]).read_text())
        assert t["scored_classes"] == [0, 1] and any(src for _, src in t["frames"]), it.key
        assert all(ev[0] in (0, 1) for _, rows in t["events"] for ev in rows)
