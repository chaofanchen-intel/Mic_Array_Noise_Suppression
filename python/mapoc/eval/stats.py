"""Aggregation: mean / median / P90 / P95 and grouped (cluster) bootstrap CIs (report §6.2)."""
from __future__ import annotations

import numpy as np


def summarize(values, groups=None, n_boot: int = 2000, seed: int = 0, ci: float = 0.95) -> dict:
    """Summary of per-item values. If ``groups`` (e.g. room / session ids) is given, the bootstrap
    resamples whole groups so items recorded in the same room do not inflate confidence."""
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    v = v[ok]
    out = {"n": int(len(v)), "n_nan": int((~ok).sum())}
    if not len(v):
        return out
    out.update(mean=float(v.mean()), median=float(np.median(v)),
               p90=float(np.percentile(v, 90)), p95=float(np.percentile(v, 95)))
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, len(v), (n_boot, len(v)))
        boots = v[idx].mean(1)
    else:
        g = np.asarray(groups)[ok]
        uniq = np.unique(g)
        members = [v[g == u] for u in uniq]
        sums = np.array([m.sum() for m in members])
        cnts = np.array([len(m) for m in members])
        pick = rng.integers(0, len(uniq), (n_boot, len(uniq)))
        boots = sums[pick].sum(1) / cnts[pick].sum(1)
        out["n_groups"] = int(len(uniq))
    lo, hi = np.percentile(boots, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    out.update(ci_lo=float(lo), ci_hi=float(hi))
    return out


def paired_diff(a, b, groups=None, **kw) -> dict:
    """Paired comparison of two methods on the same items (b - a), with bootstrap CI."""
    return summarize(np.asarray(b, float) - np.asarray(a, float), groups, **kw)
