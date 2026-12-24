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

Optional keys (absent = original behaviour):
    source_fs: 16000          # fs of the source material; when < fs the items get native_fs = source_fs,
                              # resampler = soxr_vhq (=> conditions.upsampled) and conditions.source_bandwidth_hz
    noise_per_scene: 1        # draw this many noise recordings per scene (seeded per scene) instead of
                              # cycling the first n_noise_src files of the pool; point sources take random
                              # segments of the drawn recording(s)
    workers: 8                # parallel scene generation (results identical to workers: 1)
    sources.interf: <list>    # interfering-talker speech (with sample key interf_sir_db); one file per scene,
                              # drawn from a separate RNG stream, so the scene itself is unchanged
    balance: [scenario]       # these sample keys cycle through their value list (item k -> value k % len)
                              # instead of a random draw, so every array gets the same counts
    balance_mode: product     # with several balance keys: item k -> k-th element of their cross product (mixed
                              # radix), so every combination gets the same count (default: each key k % len)
    profiles:                 # named bundles of SceneSpec fields, chosen by the sample key `profile`
      nl20: {speaker_nl_db: -20}            # -> conditions.device_profile and the fields themselves
    estimate_bulk_delay: true # conditions.est_bulk_delay_ms: whole-file GCC-PHAT render -> ref mic (as for the
                              # real AEC sets), so experiments can use align: estimated
List files may contain paths relative to the data root.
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
    "far_st_path_change": ((0.0, 1.0), (0.0, 0.0)),  # far-end only, echo path switches at mid-file (re-convergence)
}
PATH_CHANGE_FRAC = 0.5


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
    files = [f if Path(f).is_absolute() else str(data_root() / f) for f in files]   # list entries may be data-root relative
    if max_files and len(files) > max_files:
        files = [files[i] for i in sorted(rng.choice(len(files), max_files, replace=False))]
    return load_mono_list(files, fs)


_CTX: dict = {}


def _scene_job(job):
    return _make_item(_CTX, *job)


def _make_item(ctx: dict, array_id: str, k: int, seed: int) -> Item:
    cfg, fs, root, out_dir = ctx["cfg"], ctx["fs"], ctx["root"], ctx["out_dir"]
    near_pool, far_pool, noise_pool = ctx["near_pool"], ctx["far_pool"], ctx["noise_pool"]
    geom = ArrayGeometry.load(REPO / "configs" / "arrays" / f"{array_id}.yaml")
    r = np.random.default_rng(seed)
    s = {key: _draw(r, v) for key, v in cfg.get("sample", {}).items()}
    bal = cfg.get("balance", [])
    if cfg.get("balance_mode") == "product":
        rem = k
        for key in bal:                              # mixed radix over the balanced keys
            vals = cfg["sample"][key]
            s[key] = vals[rem % len(vals)]
            rem //= len(vals)
    else:
        for key in bal:                              # cycle through the list instead of random draw (per array)
            s[key] = cfg["sample"][key][k % len(cfg["sample"][key])]
    profile = s.pop("profile", None)
    if profile is not None:
        s.update(cfg["profiles"][profile] or {})
    scen = s.pop("scenario", "double_talk") if int(s.get("num_refs", 0)) else "near_only"
    far_on, near_on = SCENARIOS[scen]
    spec = SceneSpec(fs=fs, duration_s=cfg.get("duration_s", 8), seed=seed, far_on_s=far_on, near_on_s=near_on,
                     **{kk: vv for kk, vv in s.items() if kk in SceneSpec.__dataclass_fields__})
    if scen in ("far_st", "far_st_path_change"):
        spec.ser_db = None
    if scen == "far_st_path_change":
        spec.path_change_frac = PATH_CHANGE_FRAC
    if cfg.get("noise_per_scene"):
        rn = np.random.default_rng([seed, 1])          # separate stream: does not perturb the scene RNG
        noise_src = [noise_pool[i] for i in rn.choice(len(noise_pool), int(cfg["noise_per_scene"]), replace=False)]
    else:
        noise_src = noise_pool
    interf_src = None
    if spec.interf_sir_db is not None:
        pool = ctx["interf_pool"]
        interf_src = pool[np.random.default_rng([seed, 2]).integers(len(pool))]
    scene = generate_scene(spec, geom, near_pool[r.integers(len(near_pool))],
                           [far_pool[r.integers(len(far_pool))] for _ in range(spec.num_refs)],
                           noise_src, interf_src)
    item_id = f"{array_id}_{k:04d}"
    refs = write_scene(scene, out_dir / item_id, root)
    mic = refs.pop("mic")
    sha = {kk: sha256_file(root / v) for kk, v in [("mic", mic), *refs.items()]}
    ach = scene["meta"]["achieved"]
    src_fs = int(cfg.get("source_fs", fs))
    native_fs = min(fs, src_fs)
    cond = {"scenario": scen, "rt60_s": spec.rt60_s, "snr_db": spec.snr_db, "ser_db": spec.ser_db,
            "achieved_snr_db": ach["snr_db"], "achieved_ser_db": ach["ser_db"],
            "achieved_enr_db": ach["enr_db"],
            "talker_az_deg": spec.talker_az_deg, "talker_dist_m": spec.talker_dist_m,
            "ambiguity": geom.ambiguity, "num_sources": 1, "moving_source": False}
    if spec.interf_sir_db is not None:
        cond.update(num_sources=2, interf_sir_db=spec.interf_sir_db, achieved_sir_db=ach["sir_db"],
                    interf_sep_deg=spec.interf_sep_deg, interf_az_deg=(spec.talker_az_deg + spec.interf_sep_deg + 180) % 360 - 180,
                    interf_dist_m=spec.interf_dist_m)
    if "source_fs" in cfg:
        cond["source_bandwidth_hz"] = src_fs // 2
    if scene["meta"].get("path_change_sample") is not None:
        cond["path_change_sample"] = scene["meta"]["path_change_sample"]
    if cfg.get("noise_per_scene") or cfg.get("noise_label"):
        cond["noise_type"] = cfg.get("noise_label", "file_list")
    if profile is not None:
        cond.update(device_profile=profile, speaker_nl_db=spec.speaker_nl_db, ref_delay_ms=spec.ref_delay_ms,
                    clock_drift_ppm=spec.clock_drift_ppm)
    if cfg.get("estimate_bulk_delay") and spec.num_refs:
        from mapoc.datasets._common import gcc_phat_delay
        d, conf = gcc_phat_delay(scene["render_ref"][0], scene["mic"][spec.ref_mic], max_lag=fs, min_lag=-fs // 20)
        cond.update(est_bulk_delay_ms=d * 1000.0 / fs, est_bulk_delay_conf=round(conf, 1))
    return Item(
        dataset="syn", release=cfg["name"], split=cfg.get("split", "test"), item_id=item_id,
        license="derived from public sources (see sources in spec)", real_or_sim="synthetic",
        license_class=cfg.get("license_class", "unknown"),
        mic=mic, native_fs=native_fs, runner_fs=fs, resampler="soxr_vhq" if native_fs != fs else "none",
        array_id=geom.id, num_mics=geom.num_mics,
        channel_ids=list(range(geom.num_mics)), mic_xyz_m=geom.mic_xyz_m.tolist(),
        aperture_m=geom.aperture_m, num_refs=spec.num_refs, references=refs,
        target_def=f"direct+early{spec.early_ms:.0f}ms@mic{spec.ref_mic}", ref_mic=spec.ref_mic,
        conditions=cond,
        group={"room": f"rt{spec.rt60_s}", "array": geom.id},
        seed=seed, sha256=sha, download_date=dt.date.today().isoformat(),
        render_ref_source="synthetic" if spec.num_refs else "none",
    )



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
    # after the other pools, so specs without an interferer draw exactly as before
    interf_pool = _sources(cfg["sources"]["interf"], fs, n_src, rng, f0=180.0) if "interf" in cfg["sources"] else []
    jobs = []
    for array_id in cfg["arrays"]:
        for k in range(cfg.get("n_items_per_array", 4)):
            jobs.append((array_id, k, int(rng.integers(2 ** 31))))
    ctx = dict(cfg=cfg, fs=fs, root=root, out_dir=out_dir, near_pool=near_pool, far_pool=far_pool, noise_pool=noise_pool,
               interf_pool=interf_pool)
    workers = int(cfg.get("workers", 1))
    if workers > 1:
        import multiprocessing as mp
        global _CTX
        _CTX = ctx
        with mp.get_context("fork").Pool(workers) as pool:
            items = pool.map(_scene_job, jobs, chunksize=1)
    else:
        items = [_make_item(ctx, *j) for j in jobs]
    mpath = root / "manifests" / f"{name}.jsonl"
    n = write_manifest(items, mpath)
    (out_dir / "spec.yaml").write_text(Path(spec_path).read_text())
    print(f"[mapoc] wrote {n} items -> {mpath}")
    return mpath
