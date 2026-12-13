"""Experiment runner: config -> manifest -> (pre-run checks) -> per-item processing -> evaluation.

Processing backends
  impl: python   prototypes in mapoc.proto (accuracy leaderboard only)
  impl: cpp      C++ ``mapoc_run`` (accuracy + performance leaderboards) -- same output contract

Experiment YAML (generated for W3 by scripts/gen_w3_configs.py)::

    task: bf                       # ns | doa | bf | aec | pipeline
    name: w3_bf_mvdr_estimated_synenh16k
    data: {manifest: syn_bench_enh_16k, limit: null, where: {array_id: uca6_r4.63cm}}
    bf:   {impl: cpp, type: mvdr, steer: estimated, params: {noise_cov: spp}}
    runtime: {hop_ms: 10}
    eval: {required: [bf_sd_nr], optional: [dnsmos, latency, perf], group_by: scene}

Full chain (C++ only)::

    task: pipeline
    pipeline: {impl: cpp, type: pipeline, steer: oracle | estimated | lock_quiet | lock_noisy,
               aec: {type: cascade, params: {res: dtln_aec}},     # optional
               bf:  {type: mvdr, params: {}},
               res: {type: dtln_aec, params: {}},                # optional: residual echo on the beam (structure B)
               ns:  {type: dfn3, params: {}},                    # optional
               sw:  {type: gain, params: {lo: 1, hi: 3, tau: 2}}}  # optional BF switch (none|gain|log), after the BF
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
from mapoc.eval.registry import REGISTRY, Ctx, MissingTruth, PipelineCtx, check_required
from mapoc.protocol import status as protocol_status
from mapoc.eval.stats import summarize
from mapoc.geometry import ArrayGeometry
from mapoc.manifest import Item, data_root, read_manifest

REPO = Path(__file__).resolve().parents[2]
LINEAR_SUBTRACTIVE_AEC = {"pbfdaf"}   # python prototype; C++ modules report it themselves (run_item.json)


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


def _estimated_steer(it: Item, mic: np.ndarray, hop: int) -> tuple[float, float]:
    """Python prototype only (impl: python): median SRP-PHAT azimuth over the whole file, elevation 0. Not causal;
    the C++ path (impl: cpp) steers from the streaming DoA tracker instead (aux `steer_doa`)."""
    from mapoc.proto.doa import DoaProto
    rows = DoaProto("srp_phat", _geom(it), it.runner_fs, hop, window_s=2.0, update_s=1.0).process(mic)
    return float(np.median([r["sources"][0]["az_deg"] for r in rows])), 0.0


def _lock_steer(it: Item, fs: int, hop: int, mode: str, lock_s: float = 1.0) -> tuple[float, float]:
    """Wake-word lock emulation (steer: lock_quiet | lock_noisy): one SRP-PHAT estimate (Python prototype) over the
    first ``lock_s`` of near-end activity, held for the whole item. lock_quiet: the target alone (near_truth) plus
    white noise at 20 dB SNR, i.e. the wake word spoken while the interferer is silent; lock_noisy: near_truth +
    noise_truth (background and interferer as in the scene, no echo), i.e. the wake word spoken over the interferer.
    Uses truth signals only to build the lock segment; the direction itself is estimated."""
    from mapoc.proto.doa import DoaProto
    if not (it.has("near_truth") and it.has("activity")):   # callers fall back to the oracle track without near end
        raise MissingTruth(f"{it.key}: steer {mode} needs near_truth and activity")
    near, _ = read_wav(it.path(it.references["near_truth"]))
    act = json.loads(Path(it.path(it.references["activity"])).read_text())
    starts = [a for k in ("near_st", "double_talk") for a, _ in act.get(k, [])]
    if not starts:
        return 0.0, 0.0                        # no near end: nothing to lock on (the BF output is not scored there)
    s0, n = min(starts), int(lock_s * fs)
    x = near[:, s0: s0 + n].astype(np.float64)
    if mode == "lock_noisy":
        noise, _ = read_wav(it.path(it.references["noise_truth"]))
        x = x + noise[:, s0: s0 + n]
    else:
        rng = np.random.default_rng(int(it.seed or 0))
        x = x + rng.standard_normal(x.shape) * np.sqrt(np.mean(x[0] ** 2) / 100.0)
    rows = DoaProto("srp_phat", _geom(it), fs, hop, window_s=lock_s, update_s=lock_s).process(x.astype(np.float32))
    src = rows[-1]["sources"][0]
    return float(src["az_deg"]), float(src["el_deg"])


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
            track = _steer_track(it, fs)
            if len(track) > 1:
                raise NotImplementedError("python prototype: oracle steering for moving sources")
            _, az, el = track[0]
        else:
            az, el = _estimated_steer(it, mic, hop)
        shadow = {k: read_wav(it.path(it.references[k]))[0] for k in ("near_truth", "noise_truth") if it.has(k)}
        y, sh = bf.process(mic, az, el, shadow=shadow)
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


def _steer_track(it: Item, fs: int) -> list[tuple[int, float, float]]:
    """Oracle steering from doa_truth: static -> one entry; time-varying -> (sample, az, el) of the first active
    source on the truth grid (frames without an active source are skipped, the last direction is held)."""
    t = json.loads(it.path(it.references["doa_truth"]).read_text())
    if t.get("static"):
        s0 = t["sources"][0]
        return [(0, float(s0["az_deg"]), float(s0.get("el_deg", 0.0)))]
    scale = fs / float(t.get("fs", fs))
    out = [(int(round(smp * scale)), float(src[0][0]), float(src[0][1])) for smp, src in t["frames"] if src]
    if not out:
        raise MissingTruth(f"{it.key}: doa_truth has no active source")
    return out


def _write_aux(task: str, acfg: dict, it: Item, od: Path) -> Path:
    od.mkdir(parents=True, exist_ok=True)
    lines = [f"ref_mic {it.ref_mic or 0}"]
    if it.mic_xyz_m is not None:
        lines += [f"mic {x:.6f} {y:.6f} {z:.6f}" for x, y, z in it.mic_xyz_m]
    if task == "ns":
        ch = acfg.get("channels", "ref")
        sel = [it.ref_mic or 0] if ch == "ref" else list(range(it.num_mics)) if ch == "all" else list(ch)
        lines.append("channels " + " ".join(map(str, sel)))
    if task == "aec" and acfg.get("align", "none") == "estimated":
        # front-end bulk alignment from the adapter's xcorr estimate, keeping causal headroom; negative -> 0
        dms = it.conditions.get("est_bulk_delay_ms")
        if dms is None:
            raise MissingTruth(f"{it.key}: align=estimated but no conditions.est_bulk_delay_ms")
        d = int(round((float(dms) - float(acfg.get("align_headroom_ms", 5.0))) * it.runner_fs / 1000.0))
        lines.append(f"ref_delay {max(0, d)}")
    if task in ("bf", "pipeline"):
        steer = acfg.get("steer", "oracle")
        if steer == "oracle":
            lines += [f"steer {s} {a:.3f} {e:.3f}" for s, a, e in _steer_track(it, it.runner_fs)]
        elif steer in ("lock_quiet", "lock_noisy"):     # wake-word lock: one estimate, held (static steering)
            if it.has("near_truth"):
                a, e = _lock_steer(it, it.runner_fs, it.runner_fs // 100, steer)   # 10 ms STFT hop for the estimate
                lines.append(f"steer 0 {a:.3f} {e:.3f}")
            else:   # no near-end talker (far-end-only scene): nothing to lock on; oracle track, as in the oracle runs
                lines += [f"steer {s} {a:.3f} {e:.3f}" for s, a, e in _steer_track(it, it.runner_fs)]
        else:   # causal: the C++ DoA tracker runs on the same blocks inside mapoc_run
            dp = ",".join(f"{k}={v}" for k, v in (acfg.get("steer_params") or {}).items())
            lines.append(f"steer_doa {acfg.get('steer_doa', 'srp_phat')} {dp}".rstrip())
        for k in (acfg.get("shadow", ["near_truth", "noise_truth"]) if task == "bf" else []):
            if it.has(k):
                lines.append(f"shadow {k} {it.path(it.references[k])}")
        if str((acfg.get("params") or {}).get("noise_cov", "spp")) == "oracle":
            # oracle noise statistics (upper bound): the true M-channel noise component
            if not it.has("noise_truth"):
                raise MissingTruth(f"{it.key}: noise_cov=oracle needs noise_truth")
            lines.append(f"oracle_noise {it.path(it.references['noise_truth'])}")
    p = od / "aux.txt"
    p.write_text("\n".join(lines) + "\n")
    return p


def process_items_cpp(task: str, acfg: dict, items: list[Item], run_dir: Path, hop_ms: float, workers: int = 8) -> dict:
    exe = Path(os.environ.get("MAPOC_RUN", REPO / "build" / "mapoc_run"))
    if not exe.exists():
        raise SystemExit(f"C++ runner not built: {exe} (cmake -B build && cmake --build build)")
    rows, errors = [], {}
    for it in items:
        od = run_dir / "outputs" / _safe(it.key)
        try:
            aux = _write_aux(task, acfg, it, od)
        except (MissingTruth, NotImplementedError, KeyError) as e:
            errors[it.key] = f"aux: {e}"
            continue
        ref = str(it.path(it.references["render_ref"])) if it.has("render_ref") else "-"
        rows.append(f"{it.key}\t{it.path(it.mic)}\t{ref}\t{od}\t{aux}\n")
    params = ",".join(f"{k}={v}" for k, v in (acfg.get("params") or {}).items())
    if task == "pipeline":   # stages -> aec=<type>,aec_<k>=<v>,bf=...,res=...,ns=...,sw=... (BF switch)
        kv = []
        for st in ("aec", "bf", "res", "ns", "sw"):
            sc = acfg.get(st)
            if sc:
                kv.append(f"{st}={sc['type']}")
                kv += [f"{st}_{k}={v}" for k, v in (sc.get("params") or {}).items()]
        params = ",".join(kv)
    n = max(1, min(workers, len(rows)))
    # Each shard is pinned to its own CPU (shard w -> w-th allowed CPU, wrapping). Without this, OpenVINO's CPU plugin
    # binds every 1-thread inference stream to the same core (hwloc/TBB core-type constraint; core 2 on the PTL target,
    # enable_cpu_pinning=false does not prevent it), so all workers time-share one core. A single-CPU process mask is
    # respected. The shard split is fixed, so a file runs on the same core in every config (paired timing stays fair).
    cpus = sorted(os.sched_getaffinity(0))
    procs = []
    for w in range(n):                              # file-level parallelism: one mapoc_run per shard
        fl = run_dir / f"filelist.{w}.tsv"
        fl.write_text("".join(rows[w::n]))
        cmd = [str(exe), "--task", task, "--type", acfg["type"], "--filelist", str(fl), "--hop-ms", str(hop_ms),
               "--params", params]
        cpu = cpus[w % len(cpus)]
        procs.append(subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True,
                                      preexec_fn=lambda c=cpu: os.sched_setaffinity(0, {c})))
    for pr in procs:
        _, err = pr.communicate()
        for line in (err or "").splitlines():
            if ": " in line and not line.startswith("[mapoc_run] processed"):
                k = line.removeprefix("[mapoc_run] ").split(": ", 1)
                errors[k[0]] = k[1] if len(k) > 1 else line
        if pr.returncode not in (0, 1):
            raise SystemExit(f"mapoc_run failed ({pr.returncode}): {err}")
    return errors


def _worker(args):
    task, acfg, it, out_dir, hop = args
    try:
        return it.key, process_item_python(task, acfg, it, out_dir, hop), None
    except Exception:
        return it.key, None, traceback.format_exc()


def _eval_item(args) -> tuple[dict, list, list]:
    """Score one item -> (metrics row, [(item, metric, reason)] N/A entries, [required metrics that were N/A])."""
    it, od, icfg, required, optional = args
    row = {"item": it.key, "num_mics": it.num_mics, "fs": it.runner_fs, **{f"c_{k}": v for k, v in it.conditions.items()},
           **{f"g_{k}": v for k, v in it.group.items()}}
    if not od.exists():
        row["failed"] = 1
        return row, [], []
    icfg = {**icfg, "ambiguity": (it.conditions.get("ambiguity") or "none")}
    rij = od / "run_item.json"
    if rij.exists():                         # C++ module reports its own semantics (e.g. linear_subtractive)
        ri = json.loads(rij.read_text())
        if "linear_subtractive" in ri:
            icfg["linear_subtractive"] = bool(ri["linear_subtractive"])
    ctx = (PipelineCtx if icfg.get("task") == "pipeline" else Ctx)(it, od, icfg)
    if (od / "out.wav").exists() and not np.isfinite(ctx.out).all():   # never score NaN / inf output as a number
        row["failed"] = 1
        return row, [(it.key, "*", "non-finite output")], []
    na, req_na = [], []
    for name in required + optional:
        m = REGISTRY[name]
        if any(not it.has(k) for k in m.needs):
            na.append((it.key, name, f"missing truth {[k for k in m.needs if not it.has(k)]}"))
            continue
        try:
            row.update({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in m.fn(ctx).items()})
        except MissingTruth as e:
            # truth presence of required metrics is checked before the run (check_required); here the truth
            # exists but this item's content cannot support the metric (e.g. no far-end single talk) -> N/A
            na.append((it.key, name, str(e)))
            if name in required:
                req_na.append(name)
    return row, na, req_na


def evaluate(run_dir: Path, items: list[Item], cfg: dict, workers: int = 8) -> dict:
    task, ev = cfg["task"], cfg.get("eval", {})
    acfg = cfg[task]
    ectx = {"task": task, "linear_subtractive": task == "aec" and acfg["type"] in LINEAR_SUBTRACTIVE_AEC,
            "doa_threshold_deg": ev.get("doa_threshold_deg", 20.0),
            "doa_use_elevation": ev.get("doa_use_elevation", False)}
    jobs = [(it, run_dir / "outputs" / _safe(it.key), ectx, ev.get("required", []), ev.get("optional", []))
            for it in items]
    rows, na, req_na = [], [], {}
    with ProcessPoolExecutor(max(1, workers)) as ex:      # item order is kept (map)
        for row, n, r in ex.map(_eval_item, jobs, chunksize=4):
            rows.append(row)
            na += n
            for name in r:
                req_na[name] = req_na.get(name, 0) + 1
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
    failed = [r["item"] for r in rows if r.get("failed")]
    if failed:
        print(f"[mapoc] {run_dir.name}: {len(failed)} item(s) without valid output (missing or non-finite), "
              f"excluded from all metrics; first: {failed[0]}")
    out = {"license_classes": lic, "license_label": label, "metrics": summary, "n_items": len(items),
           "n_failed": len(failed), "failed_items": failed[:200], "not_applicable": na[:200], "n_not_applicable": len(na), "required_not_applicable": req_na,
           "protocol": protocol_status(cfg["data"]["manifest"])}
    (run_dir / "summary.json").write_text(json.dumps(out, indent=1))
    return out


def _git_rev() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or "uncommitted"
    except Exception:
        return "unknown"


def run_experiment(cfg_path: str, results_root: str | None = None, workers: int = 8, limit: int | None = None) -> Path:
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
        errors.update(process_items_cpp(task, acfg, items, run_dir, hop_ms, workers))
    run_info = {
        "config": cfg, "config_path": str(cfg_path), "git": _git_rev(), "started": t0.isoformat(),
        "seconds": (dt.datetime.now() - t0).total_seconds(), "host": platform.node(),
        "python": platform.python_version(), "fs": {"runner": fs, "native": sorted({it.native_fs for it in items})},
        "hop": hop, "n_items": len(items), "errors": errors,
    }
    (run_dir / "run.json").write_text(json.dumps(run_info, indent=1, default=str))
    if errors:
        print(f"[mapoc] {len(errors)} item(s) failed, see run.json; first:\n{next(iter(errors.values()))}")
    s = evaluate(run_dir, items, cfg, workers)
    print(f"[mapoc] {run_dir}" + (f"  [{s['license_label']}]" if s.get("license_label") else ""))
    for k, v in s["metrics"].items():
        if "mean" in v:
            ci = f" [{v['ci_lo']:.2f}, {v['ci_hi']:.2f}]" if "ci_lo" in v else ""
            print(f"  {k:24s} n={v['n']:4d} mean={v['mean']:8.3f} median={v['median']:8.3f}{ci}")
    if s["n_not_applicable"]:
        print(f"  N/A entries: {s['n_not_applicable']} (see summary.json)")
    return run_dir
