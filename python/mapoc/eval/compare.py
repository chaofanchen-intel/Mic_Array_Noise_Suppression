"""Paired comparison of runs on the same items (protocol §5: how to decide that method B beats method A).

For each metric: delta = B - A per item on the intersection of items where both have a finite value;
mean / median delta, bootstrap 95 % CI of the mean delta -- clustered by the run's eval.group_by (e.g. RealMAN
scene: items recorded in the same scene are not independent), iid when the items are independent (SYN scenes), win rate (share of items with delta > 0) and the
Wilcoxon signed-rank p-value. A difference is called significant when the CI excludes 0.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from mapoc.eval.stats import paired_diff

SKIP = {"item", "num_mics", "fs"}
# metrics where smaller is better (sign flipped in the "better" column)
LOWER_BETTER = {"doa_mae_deg", "doa_median_deg", "doa_p90_deg", "conv_time_s", "conv_time_proxy_s", "reconv_time_s",
                "reconv_time_proxy_s", "lsd", "lsd_hb", "sdi_db", "us_mean", "us_p99", "us_max", "rtf",
                "deadline_miss_pct", "alg_latency_ms", "buffering_ms", "e2e_est_ms", "doa_fp", "doa_fn"}


def _rows(run: Path) -> dict[str, dict]:
    return {r["item"]: r for r in csv.DictReader(open(run / "metrics.csv"))}


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def compare(run_a: Path, run_b: Path, metrics: list[str] | None = None, group: str | None = None) -> list[dict]:
    a, b = _rows(run_a), _rows(run_b)
    common = sorted(set(a) & set(b))
    if not common:
        raise SystemExit("no common items")
    cols = [c for c in next(iter(a.values())) if c in next(iter(b.values()))]
    if group is None:   # the run's protocol grouping (eval.group_by), iid bootstrap if none
        rj = run_a / "run.json"
        gb = json.loads(rj.read_text())["config"].get("eval", {}).get("group_by") if rj.exists() else None
        group = f"g_{gb}" if gb else None
    elif group in ("none", ""):
        group = None
    keys = metrics or [c for c in cols if c not in SKIP and not c.startswith(("c_", "g_"))]
    out = []
    for k in keys:
        va = np.array([_f(a[i].get(k)) for i in common])
        vb = np.array([_f(b[i].get(k)) for i in common])
        ok = np.isfinite(va) & np.isfinite(vb)
        if ok.sum() < 2:
            continue
        g = [a[i].get(group) for i, m in zip(common, ok) if m] if group else None
        d = paired_diff(va[ok], vb[ok], g)
        delta = vb[ok] - va[ok]
        try:
            from scipy.stats import wilcoxon
            p = float(wilcoxon(delta).pvalue) if np.any(delta != 0) else 1.0
        except ValueError:
            p = math.nan
        sign = -1.0 if k in LOWER_BETTER else 1.0
        sig = d["ci_lo"] > 0 or d["ci_hi"] < 0
        out.append({"metric": k, "n": int(ok.sum()), "a_mean": float(va[ok].mean()), "b_mean": float(vb[ok].mean()),
                    "delta_mean": d["mean"], "delta_median": d["median"], "ci_lo": d["ci_lo"], "ci_hi": d["ci_hi"],
                    "n_groups": d.get("n_groups"), "win_rate_b": float(np.mean(sign * delta > 0)), "wilcoxon_p": p,
                    "significant": bool(sig), "b_better": bool(sig and sign * d["mean"] > 0), "group": group})
    return out


def print_table(rows: list[dict], name_a: str, name_b: str) -> None:
    g = rows[0]["group"] if rows else None
    print(f"B = {name_b}  vs  A = {name_a}   (delta = B - A; CI: " + (f"cluster bootstrap over '{g}')" if g else "iid bootstrap)"))
    print("| metric | n | A | B | Δ mean [95% CI] | Δ median | B wins | Wilcoxon p | verdict |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        v = ("B better" if r["b_better"] else "A better") if r["significant"] else "n.s."
        print(f"| {r['metric']} | {r['n']} | {r['a_mean']:.3f} | {r['b_mean']:.3f} | {r['delta_mean']:+.3f} "
              f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {r['delta_median']:+.3f} | {100 * r['win_rate_b']:.0f}% | "
              f"{r['wilcoxon_p']:.2g} | {v} |")


def write_json(rows: list[dict], path: Path) -> None:
    path.write_text(json.dumps(rows, indent=1))
