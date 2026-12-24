#!/usr/bin/env python3
"""Summary table of the real-time soak runs (scripts/realtime_soak.sh): per chain x core x load x pacing, pooled over
items: compute time per block (us, p50 / p99), and for paced runs the response time (completion - arrival) after the
first second, p99 / max, and the deadline misses (block not done before the next one arrives). Budget = block length.
Scheduling: "FIFO <prio>" if the paced runs obtained SCHED_FIFO (MAPOC_RT_PRIO), else "normal"."""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
root = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results" / "realtime_soak"
runs = {}
for d in sorted(root.glob("*__*")):          # <stamp>_<chain>__<core>_<load>_<pace>; latest run per name wins
    runs[d.name.split("_", 1)[1]] = d
print(f"| chain | core | load | pacing | blocks | budget µs | compute p50 µs | compute p99 µs | response p99 µs (after 1 s) "
      f"| response max µs (after 1 s) | misses (after 1 s) | executed device | scheduling |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for name, d in sorted(runs.items()):
    chain, cond = name.split("__")
    core, load, pace = cond.split("_")
    us, resp, miss, blocks, budget, dev, prio = [], [], 0, 0, 0.0, set(), set()
    for f in sorted(d.glob("outputs/*/run_item.json")):
        j = json.loads(f.read_text())
        budget = j["budget_us"]
        blocks += j["blocks"]
        perf = np.loadtxt(f.parent / "perf.csv", delimiter=",", skiprows=1, ndmin=2)
        skip = int(round(1.0e6 / budget))     # first 1 s of blocks
        us.extend(perf[skip:, 1].tolist())
        if j.get("pace") == "realtime":
            miss += j["resp_miss_blocks_after1s"]
            resp.append((j["resp_us_p99_after1s"], j["resp_us_max_after1s"]))
            prio.add(int(j.get("rt_prio", 0)))
        for st in ("res_stats", "ns_stats"):
            s = j.get(st) or {}
            if isinstance(s, dict) and s.get("executed_device"):
                dev.add(s["executed_device"])
    if not us:
        continue
    u = np.asarray(us)
    rp99 = max(r[0] for r in resp) if resp else None
    rmax = max(r[1] for r in resp) if resp else None
    f = lambda v: "–" if v is None else f"{v:.0f}"
    print(f"| {chain} | {core} | {load} | {pace} | {blocks} | {budget:.0f} | {np.percentile(u, 50):.0f} | {np.percentile(u, 99):.0f} "
          f"| {f(rp99)} | {f(rmax)} | {miss if resp else '–'} | {'/'.join(sorted(dev)) or 'CPU'} "
          f"| {'normal' if not prio or prio == {0} else '/'.join(f'FIFO {p}' if p else 'normal' for p in sorted(prio))} |")
