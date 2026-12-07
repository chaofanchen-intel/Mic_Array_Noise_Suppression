"""Experiment runner: config -> manifest -> (pre-run checks) -> per-item processing -> evaluation.

Processing backends
  impl: python   prototypes in mapoc.proto (accuracy leaderboard only)
  impl: cpp      C++ ``mapoc_run`` (accuracy + performance leaderboards) -- same output contract

Experiment YAML (architecture v2 §6.2)::

    task: bf                       # ns | doa | bf | aec
    name: bf_syn_smoke_16k
    data: {manifest: syn_smoke_16k, limit: null, where: {num_mics: 6}}
    bf:   {impl: python, type: mvdr_oracle_noise, steer: oracle, params: {loading: 0.05}}
    runtime: {hop_ms: 10, mode: offline}
    eval: {required: [si_sdr_i], optional: [stoi, snr_gain_shadow], group_by: room}
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import platform
import re
import subprocess
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from mapoc.audio import read_wav, write_wav
from mapoc.eval.registry import REGISTRY, Ctx, MissingTruth, check_required
from mapoc.eval.stats import summarize
from mapoc.geometry import ArrayGeometry
from mapoc.manifest import Item, data_root, read_manifest

REPO = Path(__file__).resolve().parents[2]
LINEAR_SUBTRACTIVE_AEC = {"pbfdaf", "nlms"}


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def load_items(cfg: dict) -> list[Item]:
    d = cfg["data"]
    mpath = Path(d["manifest"])
    if not mpath.suffix:
        mpath = data_root() / "manifests" / f"{d['manifest']}.jsonl"
    items = list(read_manifest(mpath))
    for k, v in (d.get("where") or {}).items():
        val = lambda it: getattr(it, k) if hasattr(it, k) else it.conditions.get(k)
        items = [it for it in items if (val(it) in v if isinstance(v, list) else val(it) == v)]
    if d.get("limit"):
        items = items[: d["limit"]]
    if not items:
        raise SystemExit(f"no items selected from {mpath}")
    return items


def _geom(it: Item) -> ArrayGeometry:
    if it.mic_xyz_m is None:
        raise MissingTruth(f"{it.key}: no array geometry")
    return ArrayGeometry(it.array_id, np.asarray(it.mic_xyz_m), it.channel_ids)


def _static_doa(it: Item) -> tuple[float, float]:
    t = json.loads(it.path(it.references["doa_truth"]).read_text())
    if not t.get("static"):
        raise NotImplementedError("oracle steering for moving sources")
    s = t["sources"][0]
    return s["az_deg"], s.get("el_deg", 0.0)


def process_item_python(task: str, acfg: dict, it: Item, out_dir: Path, hop: int) -> dict:
    """Run one prototype on one item, write outputs; return per-item run info."""
    from mapoc.proto.aec import PbfdafAec
    from mapoc.proto.bf import BfProto
    from mapoc.proto.doa import DoaProto
    from mapoc.proto.ns import SpectralNs

    fs, typ, p = it.runner_fs, acfg["type"], dict(acfg.get("params") or {})
    mic, sr = read_wav(it.path(it.mic))
    assert sr == fs, f"{it.key}: file fs {sr} != runner_fs {fs}"
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    if task == "ns":
        ns = SpectralNs(fs, hop, gain=typ, **p)
        x = mic[[it.ref_mic or 0]] if acfg.get("channels", "ref") == "ref" else mic
        write_wav(out_dir / "out.wav", ns.process(x), fs)
        info["latency_samples"] = ns.latency_samples
    elif task == "bf":
        bf = BfProto(typ, _geom(it), fs, hop, ref_mic=it.ref_mic or 0, **p)
        steer = acfg.get("steer", "oracle")
        if steer == "oracle":
            az, el = _static_doa(it)
        else:  # estimated: SRP-PHAT over the whole file (non-oracle, reported separately)
            rows = DoaProto("srp_phat", _geom(it), fs, hop, window_s=2.0, update_s=1.0).process(mic)
            az = float(np.median([r["sources"][0]["az_deg"] for r in rows])); el = 0.0
        noise = read_wav(it.path(it.references["noise_truth"]))[0] if typ == "mvdr_oracle_noise" else None
        shadow = {k: read_wav(it.path(it.references[k]))[0] for k in ("near_truth", "noise_truth") if it.has(k)}
        y, sh = bf.process(mic, az, el, noise=noise, shadow=shadow)
        write_wav(out_dir / "out.wav", y, fs)
        for k, v in sh.items():
            write_wav(out_dir / f"shadow_{k}.wav", v, fs)
        info.update(latency_samples=bf.latency_samples, steer=steer, steer_az=az, steer_el=el)
    elif task == "doa":
        rows = DoaProto(typ, _geom(it), fs, hop, **p).process(mic)
        (out_dir / "doa.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif task == "aec":
        ref, _ = read_wav(it.path(it.references["render_ref"]))
        freeze = None
        if acfg.get("dt", "none") == "oracle":
            freeze = Ctx(it, out_dir, {}).activity["double_talk"]
        aec = PbfdafAec(fs, hop, mic.shape[0], ref.shape[0], **p)
        write_wav(out_dir / "out.wav", aec.process(mic, ref, freeze), fs)
        info["latency_samples"] = aec.latency_samples
    else:
        raise ValueError(task)
    return info


def process_items_cpp(task: str, acfg: dict, items: list[Item], run_dir: Path, hop_ms: float) -> None:
    exe = Path(os.environ.get("MAPOC_RUN", REPO / "build" / "mapoc_run"))
    if not exe.exists():
        raise SystemExit(f"C++ runner not built: {exe} (cmake -B build && cmake --build build)")
    filelist = run_dir / "filelist.tsv"           # item, mic, ref|-, out_dir
    with open(filelist, "w") as f:
        for it in items:
            ref = str(it.path(it.references["render_ref"])) if it.has("render_ref") else "-"
            f.write(f"{it.key}\t{it.path(it.mic)}\t{ref}\t{run_dir / 'outputs' / _safe(it.key)}\n")
    params = ",".join(f"{k}={v}" for k, v in (acfg.get("params") or {}).items())
    cmd = [str(exe), "--task", task, "--type", acfg["type"], "--filelist", str(filelist),
           "--hop-ms", str(hop_ms), "--params", params]
    r = subprocess.run(cmd)
    if r.returncode not in (0, 1):               # 1 = some items failed (reported per item)
        raise SystemExit(f"mapoc_run failed ({r.returncode})")


def _worker(args):
    task, acfg, it, out_dir, hop = args
    try:
        return it.key, process_item_python(task, acfg, it, out_dir, hop), None
    except Exception:
        return it.key, None, traceback.format_exc()


def evaluate(run_dir: Path, items: list[Item], cfg: dict) -> dict:
    task, ev = cfg["task"], cfg.get("eval", {})
    acfg = cfg[task]
    ectx = {"linear_subtractive": task == "aec" and acfg["type"] in LINEAR_SUBTRACTIVE_AEC,
            "doa_threshold_deg": ev.get("doa_threshold_deg", 20.0)}
    rows, na = [], []
    for it in items:
        od = run_dir / "outputs" / _safe(it.key)
        row = {"item": it.key, "num_mics": it.num_mics, "fs": it.runner_fs, **{f"c_{k}": v for k, v in it.conditions.items()},
               **{f"g_{k}": v for k, v in it.group.items()}}
        if not od.exists():
            row["failed"] = 1
            rows.append(row)
            continue
        ctx = Ctx(it, od, {**ectx, "ambiguity": (it.conditions.get("ambiguity") or "none")})
        for name in ev.get("required", []) + ev.get("optional", []):
            m = REGISTRY[name]
            if any(not it.has(k) for k in m.needs):
                na.append((it.key, name, f"missing truth {[k for k in m.needs if not it.has(k)]}"))
                continue
            try:
                row.update({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in m.fn(ctx).items()})
            except MissingTruth as e:
                if name in ev.get("required", []):
                    raise SystemExit(f"{it.key}: required metric {name}: {e}")
                na.append((it.key, name, str(e)))
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(run_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    gkey = f"g_{ev['group_by']}" if ev.get("group_by") else None
    summary = {}
    for k in keys:
        vals = [r.get(k) for r in rows]
        if k in ("item",) or k.startswith(("c_", "g_")) or not all(
                v is None or (isinstance(v, (int, float, np.number)) and not isinstance(v, bool)) for v in vals):
            continue
        v = np.array([np.nan if x is None else x for x in vals], float)
        groups = [r.get(gkey) for r in rows] if gkey else None
        summary[k] = summarize(v, groups)
    lic = sorted({it.license_class for it in items})
    label = None if lic == ["commercial_ok"] else ("不可商用" if "non_commercial" in lic else "许可未确认")
    out = {"license_classes": lic, "license_label": label, "metrics": summary, "n_items": len(items), "not_applicable": na[:200], "n_not_applicable": len(na)}
    (run_dir / "summary.json").write_text(json.dumps(out, indent=1))
    return out


def _git_rev() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or "uncommitted"
    except Exception:
        return "unknown"


def run_experiment(cfg_path: str, results_root: str | None = None, workers: int = 8, limit: int | None = None,
                   eval_only: str | None = None) -> Path:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    if limit:
        cfg["data"]["limit"] = limit
    task = cfg["task"]
    acfg = cfg[task]
    items = load_items(cfg)
    check_required(items, cfg.get("eval", {}).get("required", []), task)
    fss = {it.runner_fs for it in items}
    if len(fss) != 1:
        raise SystemExit(f"mixed runner_fs {fss}: split the experiment per sample rate (report §4.4)")
    fs = fss.pop()
    hop_ms = cfg.get("runtime", {}).get("hop_ms", 10)
    hop = int(round(fs * hop_ms / 1000))
    if eval_only:
        run_dir = Path(eval_only)
    else:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path(results_root or REPO / "results") / f"{stamp}_{cfg.get('name', Path(cfg_path).stem)}"
        run_dir.mkdir(parents=True)
        t0 = dt.datetime.now()
        errors = {}
        if acfg.get("impl", "python") == "python":
            jobs = [(task, acfg, it, run_dir / "outputs" / _safe(it.key), hop) for it in items]
            with ProcessPoolExecutor(max(1, workers)) as ex:
                for key, info, err in ex.map(_worker, jobs):
                    if err:
                        errors[key] = err
        else:
            process_items_cpp(task, acfg, items, run_dir, hop_ms)
        run_info = {
            "config": cfg, "config_path": str(cfg_path), "git": _git_rev(), "started": t0.isoformat(),
            "seconds": (dt.datetime.now() - t0).total_seconds(), "host": platform.node(),
            "python": platform.python_version(), "fs": {"runner": fs, "native": sorted({it.native_fs for it in items})},
            "hop": hop, "n_items": len(items), "errors": errors,
        }
        (run_dir / "run.json").write_text(json.dumps(run_info, indent=1, default=str))
        if errors:
            print(f"[mapoc] {len(errors)} item(s) failed, see run.json; first:\n{next(iter(errors.values()))}")
    s = evaluate(run_dir, items, cfg)
    print(f"[mapoc] {run_dir}" + (f"  [{s['license_label']}]" if s.get("license_label") else ""))
    for k, v in s["metrics"].items():
        if "mean" in v:
            ci = f" [{v['ci_lo']:.2f}, {v['ci_hi']:.2f}]" if "ci_lo" in v else ""
            print(f"  {k:24s} n={v['n']:4d} mean={v['mean']:8.3f} median={v['median']:8.3f}{ci}")
    if s["n_not_applicable"]:
        print(f"  N/A entries: {s['n_not_applicable']} (see summary.json)")
    return run_dir
