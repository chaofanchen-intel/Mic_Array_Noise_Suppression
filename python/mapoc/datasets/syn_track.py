"""Build a SYN-track dataset (manifest + WAVs) from a YAML spec.

Example (configs/synth/syn_smoke.yaml)::

    name: syn_smoke
    fs: 16000
    arrays: [uca6_r4.63cm, ula6_d3.5cm]      # configs/arrays/<id>.yaml
    n_items_per_array: 4
    seed: 2026
    duration_s: 8
    sources:                                   # file lists of public corpora, or 'speechlike' / 'white' (tests only)
      near: speechlike
      far: speechlike
      noise: white
    sample:                                    # value lists are sampled uniformly (seeded); [lo, hi] with 'range:' prefix
      rt60_s: [0.2, 0.4, 0.6]
      snr_db: [0, 5, 10]
      ser_db: [-10, -5, 0]
      talker_az_deg: "range:-180,180"
      talker_el_deg: "range:0,30"
      talker_dist_m: "range:0.6,1.5"
      num_refs: [1]
      scenario: [double_talk, far_st_then_dt]
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import yaml

from mapoc.datasets.synth import SceneSpec, generate_scene, load_mono_list, speechlike, write_scene
from mapoc.audio import sha256_file
from mapoc.geometry import ArrayGeometry
from mapoc.manifest import Item, data_root, write_manifest

REPO = Path(__file__).resolve().parents[3]

SCENARIOS = {  # (far_on, near_on) as fractions of the duration
    "near_only": ((0.0, 0.0), (0.0, 1.0)),
    "far_st": ((0.0, 1.0), (0.0, 0.0)),
    "double_talk": ((0.0, 1.0), (0.0, 1.0)),
    "far_st_then_dt": ((0.0, 1.0), (0.5, 1.0)),     # converge on far-end single talk, then double talk
}


def _draw(rng, v):
    if isinstance(v, str) and v.startswith("range:"):
        lo, hi = map(float, v[6:].split(","))
        return float(rng.uniform(lo, hi))
    if isinstance(v, list):
        return v[rng.integers(len(v))]
    return v


def _sources(kind: str | list, fs: int, n: int, rng, f0=140.0, max_files: int = 200) -> list[np.ndarray]:
    if isinstance(kind, str) and kind not in ("speechlike", "white") and not Path(kind).is_absolute():
        kind = str(data_root() / kind)
    if kind == "speechlike":
        return [speechlike(n, fs, rng, f0=f0 * rng.uniform(0.8, 1.6)) for _ in range(4)]
    if kind == "white":
        return [rng.standard_normal(n).astype(np.float32) * 0.1 for _ in range(4)]
    files = Path(kind).read_text().split() if isinstance(kind, str) else kind
    if max_files and len(files) > max_files:
        files = [files[i] for i in sorted(rng.choice(len(files), max_files, replace=False))]
    return load_mono_list(files, fs)


def build(spec_path: str, out_name: str | None = None) -> Path:
    cfg = yaml.safe_load(Path(spec_path).read_text())
    fs = int(cfg["fs"])
    name = out_name or f"{cfg['name']}_{fs // 1000}k"
    root = data_root()
    out_dir = root / "derived" / name
    rng = np.random.default_rng(cfg.get("seed", 0))
    n_src = int(cfg.get("duration_s", 8) * fs * 2)
    near_pool = _sources(cfg["sources"]["near"], fs, n_src, rng)
    far_pool = _sources(cfg["sources"].get("far", "speechlike"), fs, n_src, rng, f0=220.0)
    noise_pool = _sources(cfg["sources"].get("noise", "white"), fs, n_src, rng)
    items = []
    for array_id in cfg["arrays"]:
        geom = ArrayGeometry.load(REPO / "configs" / "arrays" / f"{array_id}.yaml")
        for k in range(cfg.get("n_items_per_array", 4)):
            seed = int(rng.integers(2 ** 31))
            r = np.random.default_rng(seed)
            s = {key: _draw(r, v) for key, v in cfg.get("sample", {}).items()}
            scen = s.pop("scenario", "double_talk") if int(s.get("num_refs", 0)) else "near_only"
            far_on, near_on = SCENARIOS[scen]
            spec = SceneSpec(fs=fs, duration_s=cfg.get("duration_s", 8), seed=seed, far_on_s=far_on, near_on_s=near_on,
                             **{kk: vv for kk, vv in s.items() if kk in SceneSpec.__dataclass_fields__})
            if scen == "far_st":
                spec.ser_db = None
            scene = generate_scene(spec, geom, near_pool[r.integers(len(near_pool))],
                                   [far_pool[r.integers(len(far_pool))] for _ in range(spec.num_refs)],
                                   noise_pool)
            item_id = f"{array_id}_{k:04d}"
            refs = write_scene(scene, out_dir / item_id, root)
            mic = refs.pop("mic")
            sha = {k: sha256_file(root / v) for k, v in [("mic", mic), *refs.items()]}
            ach = scene["meta"]["achieved"]
            items.append(Item(
                dataset="syn", release=cfg["name"], split=cfg.get("split", "test"), item_id=item_id,
                license="derived from public sources (see sources in spec)", real_or_sim="synthetic",
                license_class=cfg.get("license_class", "unknown"),
                mic=mic, native_fs=fs, runner_fs=fs, array_id=geom.id, num_mics=geom.num_mics,
                channel_ids=list(range(geom.num_mics)), mic_xyz_m=geom.mic_xyz_m.tolist(),
                aperture_m=geom.aperture_m, num_refs=spec.num_refs, references=refs,
                target_def=f"direct+early{spec.early_ms:.0f}ms@mic{spec.ref_mic}", ref_mic=spec.ref_mic,
                conditions={"scenario": scen, "rt60_s": spec.rt60_s, "snr_db": spec.snr_db, "ser_db": spec.ser_db,
                            "achieved_snr_db": ach["snr_db"], "achieved_ser_db": ach["ser_db"],
                            "achieved_enr_db": ach["enr_db"],
                            "talker_az_deg": spec.talker_az_deg, "talker_dist_m": spec.talker_dist_m,
                            "ambiguity": geom.ambiguity, "num_sources": 1, "moving_source": False},
                group={"room": f"rt{spec.rt60_s}", "array": geom.id},
                seed=seed, sha256=sha, download_date=dt.date.today().isoformat(),
                render_ref_source="synthetic" if spec.num_refs else "none",
            ))
    mpath = root / "manifests" / f"{name}.jsonl"
    n = write_manifest(items, mpath)
    (out_dir / "spec.yaml").write_text(Path(spec_path).read_text())
    print(f"[mapoc] wrote {n} items -> {mpath}")
    return mpath
