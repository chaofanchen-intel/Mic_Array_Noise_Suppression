#!/usr/bin/env python3
"""Re-run the key benchmark algorithms on a new (device) manifest with unchanged, already tuned parameters.

Every config is cloned from configs/experiments/benchmark/<template>.yaml: only `data` (the new manifest, plus a scenario
filter per task), `name` and the AEC render alignment change, so results stay comparable to the benchmark tables. AEC
parameters come from the 1x1 (_mic0) templates; on the device manifest the AEC runs M -> M (one instance per mic;
the benchmark ranking was the same for 1x1 and M -> M). At 48 kHz the linear AEC uses the untuned benchmark parameters (no 48 kHz
tuning was done).

  task      scenarios used                         templates (16 kHz / 48 kHz)
  aec       far_st, far_st_then_dt, double_talk    linear pbfdaf_vss (tuned), +pf, +pf+DF3, WebRTC AEC3, +DTLN128 (‡)
  pipeline  far_st_then_dt, double_talk            structure B (MVDR + pf | DTLN ‡, wake-word lock, BF switch); AEC -> pf
  ns        near_only                              OM-LSA, DF3, RNNoise, GTCRN ‡ (16 k)
  bf        near_only                              DAS, MVDR, mvdr_rtf, GEV (tuned), mvdr_rtf + DF3 mask
  doa       near_only                              SRP-PHAT (tuned), SRP-PHAT + DF3 mask

AEC and pipeline runs use the causal streaming alignment (align: stream, cpp/frontend/render_align.h) because the
device's render -> capture delay is unknown; the linear AEC is also run with the offline whole-file estimate
(align: estimated) as the reference point. Items of a raw (real, no component truth) manifest get no required
metrics (ERLE on far_st, DNSMOS, DoA where a position is labelled).

Usage:
  python scripts/eval_device_recordings.py --manifest ptl358h_rec_s1_mix_16k [--tasks aec,ns] [--run] [--workers 8]
Configs go to configs/experiments/device_recordings/<manifest>/, results (with --run) to results/device_recordings/<manifest>/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "configs" / "experiments" / "benchmark"
ECHO_SCEN = ["far_st", "far_st_then_dt", "double_talk"]
DT_SCEN = ["far_st_then_dt", "double_talk"]
NEAR_SCEN = ["near_only"]

# task -> list of (label, {fs: template}, scenarios, overrides)
KEY = {
    "aec": [
        ("pbfdaf_vss_tuned", {16000: "aec_pbfdaf_vss_tuned_synaec16k_mic0", 48000: "aec_pbfdaf_vss_synaec48k_mic0"}, ECHO_SCEN, {}),
        ("pbfdaf_vss_tuned_offline", {16000: "aec_pbfdaf_vss_tuned_synaec16k_mic0", 48000: "aec_pbfdaf_vss_synaec48k_mic0"},
         ECHO_SCEN, {"align": "estimated"}),
        ("cascade_pbfdaf_pf", {16000: "aec_cascade_pbfdaf_pf_synaec16k_mic0", 48000: "aec_cascade_pbfdaf_pf_synaec48k_mic0"}, ECHO_SCEN, {}),
        ("cascade_pbfdaf_pf_dfn3", {16000: "aec_cascade_pbfdaf_pf_dfn3rs_synaec16k_mic0", 48000: "aec_cascade_pbfdaf_pf_dfn3_synaec48k_mic0"},
         ECHO_SCEN, {}),
        ("webrtc_aec3", {16000: "aec_webrtc_aec3_synaec16k_mic0", 48000: "aec_webrtc_aec3_synaec48k_mic0"}, ECHO_SCEN, {"align": "none"}),
        ("cascade_pbfdaf_dtln128_research", {16000: "aec_cascade_pbfdaf_dtln128_synaec16k_mic0"}, ECHO_SCEN, {}),
    ],
    "pipeline": [
        ("pipeB_mvdr_pf_lockq_sw", {16000: "pipeB_lin_mvdr_pf_nons_lockq_sw_synaeci16k_uca6"}, DT_SCEN, {}),
        ("pipeB_mvdr_dtln_lockq_sw_research", {16000: "pipeB_lin_mvdr_dtln_nons_lockq_sw_synaeci16k_uca6"}, DT_SCEN, {}),
        ("pipe_pf_nobf", {16000: "pipe_pf_none_nons_synaeci16k_uca6"}, DT_SCEN, {}),
    ],
    "ns": [
        ("omlsa", {16000: "ns_omlsa_tuned_realman16k", 48000: "ns_omlsa_realman48k"}, NEAR_SCEN, {}),
        ("dfn3", {16000: "ns_dfn3_rs_realman16k", 48000: "ns_dfn3_realman48k"}, NEAR_SCEN, {}),
        ("rnnoise", {16000: "ns_rnnoise_rs_realman16k", 48000: "ns_rnnoise_realman48k"}, NEAR_SCEN, {}),
        ("gtcrn_research", {16000: "ns_gtcrn_realman16k"}, NEAR_SCEN, {}),
    ],
    "bf": [
        ("das", {16000: "bf_das_estimated_realman16k"}, NEAR_SCEN, {}),
        ("mvdr_tuned", {16000: "bf_mvdr_tuned_estimated_realman16k"}, NEAR_SCEN, {}),
        ("mvdr_rtf_tuned", {16000: "bf_mvdr_rtf_tuned_estimated_realman16k"}, NEAR_SCEN, {}),
        ("gev_tuned", {16000: "bf_gev_tuned_estimated_realman16k"}, NEAR_SCEN, {}),
        ("mvdr_rtf_mask_dfn3", {16000: "bf_mvdr_rtf_mask_dfn3rs_maskdoa_realman16k"}, NEAR_SCEN, {}),
    ],
    "doa": [
        ("srp_phat_tuned", {16000: "doa_srp_phat_tuned_realman16k"}, NEAR_SCEN, {}),
        ("srp_phat_mask", {16000: "doa_srp_phat_mask_realman16k"}, NEAR_SCEN, {}),
    ],
}


def manifest_facts(name: str) -> tuple[int, bool, set]:
    sys.path.insert(0, str(REPO / "python"))
    from mapoc.manifest import data_root
    path = data_root() / "manifests" / f"{name}.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        raise SystemExit(f"{path}: empty manifest")
    return int(rows[0]["runner_fs"]), rows[0]["real_or_sim"] == "real", {r["conditions"].get("scenario") for r in rows}


def make_configs(manifest: str, tasks: list[str]) -> list[Path]:
    fs, raw, scen_present = manifest_facts(manifest)
    out_dir = REPO / "configs" / "experiments" / "device_recordings" / manifest
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for task in tasks:
        for label, templates, scen, over in KEY[task]:
            tpl = templates.get(fs)
            if tpl is None:
                print(f"[rd] skip {task}/{label}: no {fs // 1000} kHz template")
                continue
            sel = [s for s in scen if s in scen_present] if not raw else None
            if sel == []:
                print(f"[rd] skip {task}/{label}: manifest has none of the scenarios {scen}")
                continue
            cfg = yaml.safe_load((BENCH / f"{tpl}.yaml").read_text())
            cfg["name"] = f"{task}_{label}_{manifest}"
            cfg["data"] = {"manifest": manifest, **({"where": {"scenario": sel}} if sel else {})}
            body = cfg[task]
            if task in ("aec", "pipeline"):
                body["align"] = over.get("align", "stream")
                if body["align"] == "none":
                    body.pop("align")
            if raw:
                cfg["eval"]["optional"] = sorted(set(cfg["eval"].get("optional", [])) | set(cfg["eval"].get("required", [])))
                cfg["eval"]["required"] = []
            p = out_dir / f"{task}_{label}.yaml"
            p.write_text(f"# generated by scripts/eval_device_recordings.py from configs/experiments/benchmark/{tpl}.yaml\n"
                         + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None, width=200))
            written.append(p)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tasks", default="aec,pipeline,ns,bf,doa")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    tasks = [t for t in a.tasks.split(",") if t]
    for t in tasks:
        if t not in KEY:
            raise SystemExit(f"unknown task {t!r} (choose from {', '.join(KEY)})")
    cfgs = make_configs(a.manifest, tasks)
    print(f"[rd] {len(cfgs)} configs -> {cfgs[0].parent if cfgs else '-'}")
    if not a.run:
        return
    res = REPO / "results" / "device_recordings" / a.manifest
    for p in cfgs:
        cmd = [sys.executable, "-m", "mapoc.cli", "run", str(p), "--results", str(res), "--workers", str(a.workers)]
        print("[rd]", " ".join(cmd[2:]))
        subprocess.run(cmd, cwd=REPO / "python", check=False)
    subprocess.run([sys.executable, "-m", "mapoc.cli", "report", *sorted(str(d) for d in res.iterdir() if d.is_dir())],
                   cwd=REPO / "python", check=False)


if __name__ == "__main__":
    main()
