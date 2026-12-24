#!/usr/bin/env python3
"""Diagnostic (not a protocol metric): decompose full-chain outputs into near-end, echo, noise and an unexplained part.

For every item with near-end speech, the mic-0 output on the near-active samples (near_st | double_talk) is fitted
jointly by least squares with a 256-tap FIR on each of near_truth, echo_truth and noise_truth (mic 0; on the
interferer sets noise_truth includes the interfering talker). Printed per run, mean over items, in dB:

    SI-SDR (1-tap, as the protocol near_si_sdr), SDR with the 256-tap near-end fit,
    echo leak, noise leak (power of the fitted component relative to the fitted near-end),
    unexplained (residual not explained by any linear filter of the truths, relative to the fitted near-end)

    python scripts/chain_decomp.py syn_bench_aeci_16k ula6_d3.5cm pipe_res_none_nons_synaeci16k_ula6 ...

Run names are matched as results/benchmark/*_<name> (latest run).
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
L = 256


def _mono(p):
    return sf.read(DATA / p, always_2d=True)[0][:, 0]


def _lagmat(x):
    X = np.zeros((len(x), L))
    for k in range(L):
        X[k:, k] = x[: len(x) - k]
    return X


def _p(z):
    return float(np.mean(z ** 2) + 1e-20)


def decompose(run_dir: Path, items: list[dict]) -> np.ndarray:
    acc = []
    for m in items:
        y = sf.read(run_dir / "outputs" / f"syn_test_{m['item_id']}" / "out.wav", always_2d=True)[0][:, 0]
        s, e, v = (_mono(m["references"][k]) for k in ("near_truth", "echo_truth", "noise_truth"))
        n = min(len(y), len(s))
        y, s, e, v = y[:n], s[:n], e[:n], v[:n]
        act = json.loads((DATA / m["references"]["activity"]).read_text())
        mask = np.zeros(n, bool)
        for key in ("near_st", "double_talk"):
            for a, b in act.get(key, []):
                mask[a:min(b, n)] = True
        A = np.hstack([_lagmat(s), _lagmat(e), _lagmat(v)])[mask]
        yy = y[mask]
        w = np.linalg.lstsq(A[::4], yy[::4], rcond=None)[0]       # every 4th row: same fit, 4x faster
        ps, pe, pv = A[:, :L] @ w[:L], A[:, L:2 * L] @ w[L:2 * L], A[:, 2 * L:] @ w[2 * L:]
        art = yy - ps - pe - pv
        ss = s[mask] - s[mask].mean()
        a1 = np.dot(yy, ss) / np.dot(ss, ss)
        acc.append([10 * np.log10(_p(a1 * ss) / _p(yy - a1 * ss)), 10 * np.log10(_p(ps) / _p(yy - ps)),
                    10 * np.log10(_p(pe) / _p(ps)), 10 * np.log10(_p(pv) / _p(ps)), 10 * np.log10(_p(art) / _p(ps))])
    return np.mean(acc, 0)


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    manifest, array_id, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
    items = [json.loads(l) for l in (DATA / "manifests" / f"{manifest}.jsonl").read_text().splitlines()]
    items = [m for m in items if m["array_id"] == array_id and "near_truth" in m["references"]]
    print(f"{'run':52s} SI-SDR  SDR256  echo  noise  unexpl.  (dB, n={len(items)})")
    for r in runs:
        d = Path(sorted(glob.glob(str(ROOT / "results" / "benchmark" / f"*_{r}")))[-1])
        print(f"{r:52s} " + "  ".join(f"{x:5.1f}" for x in decompose(d, items)))


if __name__ == "__main__":
    main()
