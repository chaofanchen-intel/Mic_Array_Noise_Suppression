"""Device recordings (358H or any real array) -> manifest. Recording protocol: docs/358H_Recording_Protocol.md.

Two kinds of items, from one session YAML:

* mix   (real_or_sim = derived_semi_synthetic, capture_chain = replay_rerecord): components recorded one at a time
        on the fixed device with fixed gains -- echo (device plays far-end speech; mics + loopback), near (a
        loudspeaker at a known position plays near-end speech), noise, interferer -- and summed here at sampled
        SER / SNR / SIR. Real acoustics, real loudspeaker distortion, real loopback delay and drift, and exact
        per-component truth, so every synthetic-data metric (ERLE, near-end SI-SDR, BF SNR gain, DoA error) applies.
        The echo and its loopback keep their recorded relation (never rescaled against each other); the other
        components are scaled. Mixing assumes linear superposition at the mics: AGC / NS / AEC in the capture path
        must be off and nothing may clip (checked: components with |x| >= clip_level are refused).
* raw   (real_or_sim = real): simultaneous recordings (people / loudspeakers at once). No component truth: ERLE on
        far-end-only recordings, DNSMOS / AECMOS, DoA from the labelled static position.

Session YAML (paths relative to the YAML file)::

    name: ptl358h_rec_s1                 # manifest name: <name>_<mix|raw>_<fs/1000>k
    array: ptl358h                       # configs/arrays/<array>.yaml (channel order = capture mic_channels order)
    license_class: commercial_ok         # own recordings
    runner_fs: [16000, 48000]            # one manifest per rate (resampled with soxr VHQ when != native)
    capture:
      mic_channels: [0, 1, 2, 3]         # channels of the capture WAV that are microphones (array order)
      ref_channels: [4]                  # loopback channels in the same WAV (SOF echo reference) ...
      ref_file_suffix: null              # ... or a separate loopback WAV <stem><suffix>.wav (sample-synchronous)
      render_ref_source: sof_loopback    # sof_loopback | dataset_loopback (the played file, aligned offline)
      ref_mic: 0
      clip_level: 0.99
    components:
      - {id: echo_a, kind: echo, file: rec/echo_a.wav, volume: 60}
      - {id: near_p1, kind: near, file: rec/near_p1.wav, az_deg: 30, el_deg: 0, dist_m: 1.0}
      - {id: noise_fan, kind: noise, file: rec/noise_fan.wav, noise_type: fan}
      - {id: talk_p3, kind: interf, file: rec/talk_p3.wav, az_deg: 150, el_deg: 0, dist_m: 1.5}
    mix:
      n_items: 48
      seed: 1
      duration_s: 10
      scenarios: [far_st, far_st_then_dt, double_talk]   # balanced (item k -> k % len)
      ser_db: [-10, -5, 0, 5]                            # near vs echo at the ref mic (active samples)
      snr_db: [10, 20, 30]                               # near (echo for far_st) vs noise
      sir_db: [null, 0, 5]                               # null = no interferer
    raw:
      - {id: live_dt_p1, file: rec/live_dt_p1.wav, scenario: double_talk, az_deg: 30, el_deg: 0, dist_m: 1.0}

Usage: python -m mapoc.datasets.device_rec <session.yaml> [--only mix|raw]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import yaml

from mapoc.audio import read_wav, resample, sha256_file, write_wav
from mapoc.datasets._common import gcc_phat_delay, write_activity
from mapoc.datasets.synth import _active, _pow
from mapoc.geometry import ArrayGeometry
from mapoc.manifest import Item, data_root, write_manifest

REPO = Path(__file__).resolve().parents[3]
KINDS = ("echo", "near", "noise", "interf")
SCEN = {"far_st": (True, (0.0, 0.0)), "double_talk": (True, (0.0, 1.0)), "far_st_then_dt": (True, (0.5, 1.0)),
        "near_only": (False, (0.0, 1.0))}


def _load_capture(path: Path, cap: dict) -> tuple[np.ndarray, np.ndarray | None, int]:
    """(mics [M, n], refs [R, n] or None, fs) from one recording, per the session's channel layout."""
    x, fs = read_wav(path)
    mic = x[list(cap["mic_channels"])]
    ref = None
    if cap.get("ref_channels"):
        ref = x[list(cap["ref_channels"])]
    elif cap.get("ref_file_suffix"):
        rp = path.with_name(path.stem + cap["ref_file_suffix"] + path.suffix)
        r, fr = read_wav(rp)
        if fr != fs:
            raise ValueError(f"{rp}: fs {fr} != capture fs {fs}")
        n = min(r.shape[-1], mic.shape[-1])
        mic, ref = mic[:, :n], r[:, :n]
    clip = float(cap.get("clip_level", 0.99))
    if np.abs(mic).max() >= clip:
        raise ValueError(f"{path}: microphone clipping (|x| >= {clip}); re-record with lower gain / volume")
    return mic.astype(np.float32), (None if ref is None else ref.astype(np.float32)), fs


def _segment(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Random n-sample segment along the last axis (x must be long enough)."""
    if x.shape[-1] < n:
        raise ValueError(f"component shorter ({x.shape[-1]}) than the mix ({n} samples)")
    s = int(rng.integers(0, x.shape[-1] - n + 1))
    return x[..., s:s + n]


def _fade_window(n: int, on: tuple[float, float], fs: int) -> np.ndarray:
    w = np.zeros(n, np.float32)
    a, b = int(on[0] * n), int(on[1] * n)
    w[a:b] = 1.0
    r = min(int(0.02 * fs), max(1, (b - a) // 2))               # 20 ms ramps (no clicks at the gating edges)
    if b > a:
        if a > 0:
            w[a:a + r] = np.linspace(0, 1, r, dtype=np.float32)
        if b < n:
            w[b - r:b] = np.linspace(1, 0, r, dtype=np.float32)
    return w


def _doa_truth(c: dict) -> dict:
    return {"static": True, "sources": [{"az_deg": float(c["az_deg"]), "el_deg": float(c.get("el_deg", 0.0)),
                                          "dist_m": float(c.get("dist_m", 1.0))}]}


def _base_item(cfg, geom, cap, name, split, item_id, mic_rel, native_fs, fs, real_or_sim, refs, cond, group, sha,
               num_refs=None):
    return Item(
        dataset="device_rec", release=name, split=split, item_id=item_id,
        license="own recording (" + cfg.get("license_note", "PTL 358H PoC lab") + ")", real_or_sim=real_or_sim,
        license_class=cfg.get("license_class", "commercial_ok"), mic=mic_rel, native_fs=native_fs, runner_fs=fs,
        resampler="none" if fs == native_fs else "soxr_vhq", array_id=geom.id, num_mics=geom.num_mics,
        channel_ids=list(cap["mic_channels"]), mic_xyz_m=geom.mic_xyz_m.tolist(), aperture_m=geom.aperture_m,
        num_refs=(num_refs if num_refs is not None else
                  len(cap.get("ref_channels") or []) or (1 if cap.get("ref_file_suffix") else 0)), references=refs,
        target_def=f"reverberant near-end recording@mic{cap.get('ref_mic', 0)}", ref_mic=int(cap.get("ref_mic", 0)),
        conditions=cond, group=group, sha256=sha, download_date=dt.date.today().isoformat(),
        capture_chain="replay_rerecord" if real_or_sim != "real" else "alsa_raw",
        render_ref_source=cap.get("render_ref_source", "sof_loopback"),
    )


def build_mix(cfg: dict, base: Path, fs: int) -> Path:
    cap, mx = cfg["capture"], cfg["mix"]
    geom = ArrayGeometry.load(REPO / "configs" / "arrays" / f"{cfg['array']}.yaml")
    comps: dict[str, list] = {k: [] for k in KINDS}
    native = None
    for c in cfg.get("components", []):
        if c["kind"] not in KINDS:
            raise ValueError(f"component {c['id']}: kind {c['kind']!r} not in {KINDS}")
        mic, ref, nfs = _load_capture(base / c["file"], cap)
        if native is None:
            native = nfs
        elif nfs != native:
            raise ValueError(f"component {c['id']}: fs {nfs} != {native}")
        if mic.shape[0] != geom.num_mics:
            raise ValueError(f"component {c['id']}: {mic.shape[0]} mic channels, array {geom.id} has {geom.num_mics}")
        if c["kind"] == "echo" and ref is None:
            raise ValueError(f"echo component {c['id']} has no loopback reference")
        if fs != native:
            mic = resample(mic, native, fs)
            ref = None if ref is None else resample(ref, native, fs)
        comps[c["kind"]].append((c, mic, ref))
    if not comps["echo"] or not comps["near"]:
        raise ValueError("mix needs at least one echo and one near component")
    name = f"{cfg['name']}_mix_{fs // 1000}k"
    root = data_root()
    out_dir = root / "derived" / name
    rng = np.random.default_rng(int(mx.get("seed", 0)))
    n = int(float(mx.get("duration_s", 10)) * fs)
    r = int(cap.get("ref_mic", 0))
    scen_list = list(mx.get("scenarios", ["far_st", "far_st_then_dt", "double_talk"]))
    items = []
    for k in range(int(mx.get("n_items", 24))):
        scen = scen_list[k % len(scen_list)]
        far_on, near_on = SCEN[scen]
        ce, emic, eref = comps["echo"][rng.integers(len(comps["echo"]))]
        cn, nmic, _ = comps["near"][rng.integers(len(comps["near"]))]
        ser = float(rng.choice(mx.get("ser_db", [0])))
        snr = mx.get("snr_db", [None])[rng.integers(len(mx.get("snr_db", [None])))]
        sir = mx.get("sir_db", [None])[rng.integers(len(mx.get("sir_db", [None])))]
        # the echo segment and its loopback are cut together (their recorded alignment is the device's)
        s0 = int(rng.integers(0, emic.shape[-1] - n + 1)) if emic.shape[-1] >= n else None
        if s0 is None:
            raise ValueError(f"echo component {ce['id']} shorter than {n} samples")
        echo, ref = emic[:, s0:s0 + n].copy(), eref[:, s0:s0 + n].copy()
        if not far_on:                                        # near_only: no far end at all (echo and loopback)
            echo[:] = 0.0
            ref[:] = 0.0
        near = _segment(nmic, n, rng) * _fade_window(n, near_on, fs)
        near_act, echo_act = _active(near[r], fs), _active(echo[r], fs)
        if near_act.any() and echo_act.any():
            near = near * np.sqrt(_pow(echo[r], echo_act) * 10 ** (ser / 10) / _pow(near[r], near_act))
        noise = np.zeros_like(near)
        cnz = None
        lvl = _pow(near[r], near_act) if near_act.any() else _pow(echo[r], echo_act)
        if snr is not None and comps["noise"]:
            cnz, nzm, _ = comps["noise"][rng.integers(len(comps["noise"]))]
            noise = _segment(nzm, n, rng).copy()
            noise *= np.sqrt(lvl / _pow(noise[r]) / 10 ** (float(snr) / 10))
        ci = None
        if sir is not None and comps["interf"]:
            ci, im, _ = comps["interf"][rng.integers(len(comps["interf"]))]
            it_ = _segment(im, n, rng).copy()
            it_ *= np.sqrt(lvl / _pow(it_[r], _active(it_[r], fs)) / 10 ** (float(sir) / 10))
            noise = noise + it_
        mic = echo + near + noise
        peak = float(np.abs(mic).max())
        g = 0.9 / peak if peak > 0.9 else 1.0                 # one gain for mic and truth (ref keeps its level)
        mic, echo, near, noise = mic * g, echo * g, near * g, noise * g
        item_id = f"{cfg['array']}_{k:04d}"
        idir = out_dir / item_id
        refs = {}
        for key, x in (("mic", mic), ("echo_truth", echo), ("near_truth", near), ("noise_truth", noise),
                       ("render_ref", ref), ("clean_target", near[[r]])):
            if key != "mic" and not np.any(x):
                continue
            write_wav(idir / f"{key}.wav", x, fs)
            refs[key] = str((idir / f"{key}.wav").relative_to(root))
        (idir / "doa_truth.json").write_text(json.dumps(_doa_truth(cn)))
        refs["doa_truth"] = str((idir / "doa_truth.json").relative_to(root))
        na, fa = _active(near[r], fs), _active(echo[r], fs)
        write_activity(idir / "activity.json", n, far_st=fa & ~na, near_st=na & ~fa, double_talk=fa & na)
        refs["activity"] = str((idir / "activity.json").relative_to(root))
        mic_rel = refs.pop("mic")
        d, conf = gcc_phat_delay(ref.sum(0), mic[r], max_lag=fs, min_lag=-fs // 20) if far_on else (None, 0.0)
        cond = {"scenario": scen, "ser_db": ser if near_act.any() and far_on else None,
                "snr_db": None if snr is None else float(snr), "sir_db": None if sir is None else float(sir),
                "echo_component": ce["id"], "near_component": cn["id"], "noise_component": cnz and cnz["id"],
                "interf_component": ci and ci["id"], "volume": ce.get("volume"),
                "noise_type": (cnz or {}).get("noise_type"), "talker_az_deg": float(cn["az_deg"]),
                "talker_dist_m": float(cn.get("dist_m", 1.0)), "num_sources": 1 + (ci is not None),
                "moving_source": False, "est_bulk_delay_ms": None if d is None else d * 1000.0 / fs,
                "est_bulk_delay_conf": round(conf, 1), "erle_valid": far_on}
        if ci is not None:
            cond["interf_az_deg"] = float(ci["az_deg"])
        sha = {"mic": sha256_file(idir / "mic.wav")}
        items.append(_base_item(cfg, geom, cap, name, "test", item_id, mic_rel, native, fs, "derived_semi_synthetic",
                                refs, cond, {"session": cfg["name"], "room": cfg.get("room", cfg["name"]),
                                             "scene": cn["id"]}, sha,   # bootstrap cluster: talker position
                                num_refs=None if far_on else 0))
    mpath = root / "manifests" / f"{name}.jsonl"
    write_manifest(items, mpath)
    print(f"[mapoc] {name}: {len(items)} items -> {mpath}")
    return mpath


def build_raw(cfg: dict, base: Path, fs: int) -> Path:
    cap = cfg["capture"]
    geom = ArrayGeometry.load(REPO / "configs" / "arrays" / f"{cfg['array']}.yaml")
    name = f"{cfg['name']}_raw_{fs // 1000}k"
    root = data_root()
    out_dir = root / "derived" / name
    items = []
    for c in cfg.get("raw", []):
        mic, ref, native = _load_capture(base / c["file"], cap)
        if fs != native:
            mic = resample(mic, native, fs)
            ref = None if ref is None else resample(ref, native, fs)
        n = mic.shape[-1]
        idir = out_dir / c["id"]
        write_wav(idir / "mic.wav", mic, fs)
        refs = {}
        cond = {"scenario": c.get("scenario", "unlabelled"), "erle_valid": c.get("scenario") == "far_st",
                "has_near_truth": False, "num_sources": int(c.get("num_sources", 1)), "moving_source": False}
        if ref is not None:
            write_wav(idir / "render_ref.wav", ref, fs)
            refs["render_ref"] = str((idir / "render_ref.wav").relative_to(root))
            r = int(cap.get("ref_mic", 0))
            d, conf = gcc_phat_delay(ref.sum(0), mic[r], max_lag=fs, min_lag=-fs // 20)
            cond.update(est_bulk_delay_ms=d * 1000.0 / fs, est_bulk_delay_conf=round(conf, 1))
        if "az_deg" in c:
            (idir / "doa_truth.json").write_text(json.dumps(_doa_truth(c)))
            refs["doa_truth"] = str((idir / "doa_truth.json").relative_to(root))
            cond["talker_az_deg"] = float(c["az_deg"])
        sc = c.get("scenario")
        if sc == "far_st":
            write_activity(idir / "activity.json", n, far_st=[[0, n]])
        else:
            write_activity(idir / "activity.json", n, unlabelled=[[0, n]])
        refs["activity"] = str((idir / "activity.json").relative_to(root))
        items.append(_base_item(cfg, geom, cap, name, "test", c["id"], str((idir / "mic.wav").relative_to(root)),
                                native, fs, "real", refs, cond,
                                {"session": cfg["name"], "room": cfg.get("room", cfg["name"]), "scene": c["id"]},
                                {"mic": sha256_file(idir / "mic.wav")}))
    mpath = root / "manifests" / f"{name}.jsonl"
    write_manifest(items, mpath)
    print(f"[mapoc] {name}: {len(items)} items -> {mpath}")
    return mpath


def build(session_yaml: str | Path, only: str | None = None) -> list[Path]:
    p = Path(session_yaml)
    cfg = yaml.safe_load(p.read_text())
    out = []
    for fs in cfg.get("runner_fs", [16000]):
        if only in (None, "mix") and cfg.get("mix") and cfg.get("components"):
            out.append(build_mix(cfg, p.parent, int(fs)))
        if only in (None, "raw") and cfg.get("raw"):
            out.append(build_raw(cfg, p.parent, int(fs)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser("mapoc.datasets.device_rec")
    ap.add_argument("session")
    ap.add_argument("--only", choices=["mix", "raw"])
    a = ap.parse_args(argv)
    build(a.session, a.only)


if __name__ == "__main__":
    main()
