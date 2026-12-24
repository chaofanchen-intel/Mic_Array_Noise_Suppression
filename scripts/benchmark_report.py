#!/usr/bin/env python3
"""Collect results/benchmark/*/metrics.csv into markdown tables (one per task), latest run per config name.

    python scripts/benchmark_report.py [results/benchmark] [--by g_array]

Cells are "mean (median)" over the items where the metric is applicable; n = items with a valid output
("+k failed": output missing or non-finite, excluded from every metric).
A run marked † was not scored under the current protocol lock (summary.json: protocol.manifest_locked and
protocol.eval_code_match); re-score it with `python -m mapoc.cli eval <run_dir>`.
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

COLS = {
    "ns": ["si_sdr_in", "si_sdr_i", "pesq_wb_in", "pesq_wb", "estoi", "dnsmos_ovrl_in", "dnsmos_ovrl",
           "dnsmos_ovrl_delta", "dnsmos_sig", "dnsmos_bak", "lsd_hb", "alg_latency_ms", "us_p99", "rtf"],
    "bf": ["nr_db", "sdi_db", "snr_gain", "si_sdr_i", "pesq_wb", "estoi", "dnsmos_ovrl", "dnsmos_ovrl_delta",
           "dnsmos_sig", "dnsmos_bak", "wng_db", "alg_latency_ms", "us_p99", "rtf"],
    "doa": ["doa_mae_deg", "doa_median_deg", "doa_acc10", "doa_acc20", "doa_recall", "doa_precision", "us_p99", "rtf"],
    "aec": ["erle_mean", "near_si_sdr_mean", "near_si_sdr_dt", "erle_double_talk", "conv_time_s", "conv_time_proxy_s",
            "reconv_time_s", "dnsmos_ovrl_in", "dnsmos_ovrl", "alg_latency_ms", "us_p99", "rtf"],
    "pipeline": ["erle_mean", "near_si_sdr_mean", "near_si_sdr_dt", "dnsmos_ovrl_in", "dnsmos_ovrl", "dnsmos_bak",
                 "alg_latency_ms", "us_p99", "rtf"],
}


def _num(x: str) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _cell(vals: list[float]) -> str:
    if not vals:
        return "–"
    m, md = st.mean(vals), st.median(vals)
    f = (lambda v: f"{v:.3f}") if abs(m) < 1 and abs(md) < 1 else (lambda v: f"{v:.1f}")
    return f"{f(m)} ({f(md)})"


def latest_runs(root: Path) -> dict[str, Path]:
    runs: dict[str, Path] = {}
    for d in sorted(root.iterdir()):           # names start with a timestamp -> last one wins
        if (d / "metrics.csv").exists() and (d / "run.json").exists():
            runs[d.name.split("_", 2)[2]] = d
    return runs


def _protocol_ok(d: Path) -> bool:
    p = json.loads((d / "summary.json").read_text()).get("protocol", {}) if (d / "summary.json").exists() else {}
    return bool(p.get("manifest_locked") and p.get("eval_code_match"))


# models whose weights are not cleared for commercial use (scripts/gen_benchmark_configs.py LICENSE_NOTE)
RESEARCH_ONLY = ("gtcrn", "ms_aec_icassp2022", "dtln_aec")


def _licence_mark(cfg: dict) -> str:
    text = json.dumps(cfg)
    return " ‡" if any(m in text for m in RESEARCH_ONLY) else ""


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    by = sys.argv[sys.argv.index("--by") + 1] if "--by" in sys.argv else None
    if by in args:
        args.remove(by)
    root = Path(args[0] if args else "results/benchmark")
    per_task: dict[str, list[tuple[str, str, Path]]] = defaultdict(list)
    for name, d in latest_runs(root).items():
        cfg = json.loads((d / "run.json").read_text())["config"]
        per_task[cfg["task"]].append((name, cfg["data"]["manifest"], d, _licence_mark(cfg)))
    for task in ("ns", "doa", "bf", "aec", "pipeline"):
        if task not in per_task:
            continue
        cols = COLS[task]
        print(f"\n### {task.upper()}\n")
        if any(t[3] for t in per_task[task]):
            print("‡ = model weights not cleared for commercial use (research / evaluation only).\n")
        print("| run | manifest | " + (f"{by} | " if by else "") + "n | " + " | ".join(cols) + " |")
        print("|" + "---|" * (len(cols) + 3 + (1 if by else 0)))
        for name, man, d, lic in sorted(per_task[task], key=lambda t: (t[1], t[0])):
            rows = list(csv.DictReader(open(d / "metrics.csv")))
            groups: dict[str, list[dict]] = defaultdict(list)
            for r in rows:
                groups[r.get(by, "") if by else ""].append(r)
            for g, rs in sorted(groups.items()):
                cells = []
                for c in cols:
                    cells.append(_cell([v for r in rs if (v := _num(r.get(c))) is not None]))
                gcol = f"{g} | " if by else ""
                mark = ("" if _protocol_ok(d) else " †") + lic
                nf = sum(1 for r in rs if _num(r.get("failed")))
                n = f"{len(rs) - nf} (+{nf} failed)" if nf else f"{len(rs)}"
                print(f"| {name}{mark} | {man} | {gcol}{n} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
