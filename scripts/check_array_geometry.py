#!/usr/bin/env python3
"""Check a microphone array's channel order / geometry against its recordings.

For every mic pair, GCC-PHAT delays are estimated on the loudest 30 % of 64 ms frames. The 97th percentile of
|delay| x c approximates the pair distance: over a long recording sources come from many directions, so the extreme
delays approach the end-fire value d / c. Real sources are seldom exactly end-fire, so the estimate tends to read
10-20 % short; the *pattern* (which pairs are near / far) is what identifies the numbering.

    python scripts/check_array_geometry.py dipco   # S01_U03, 7 mics, expects CH7 centre + CH1..6 ring
    python scripts/check_array_geometry.py ami     # ES2008a Array1, expects sequential 8-mic UCA r = 10 cm
    python scripts/check_array_geometry.py files a.wav b.wav ...   [--fs 16000]

Prints the measured distance matrix, the matrix predicted by the adapter's geometry and their correlation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from mapoc.geometry import C_SOUND as C


def pair_distances(x: np.ndarray, fs: int, n: int = 1024, up: int = 32, pct: float = 97.0) -> np.ndarray:
    m = x.shape[0]
    fr = np.lib.stride_tricks.sliding_window_view(x, n, axis=1)[:, ::n]
    e = (fr ** 2).mean(axis=(0, 2))
    keep = e > np.percentile(e, 70)
    X = np.fft.rfft(fr[:, keep] * np.hanning(n), axis=2)
    maxlag = int(np.ceil(0.5 * fs / C)) + 2                 # 0.5 m covers any compact array
    D = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            G = X[i] * np.conj(X[j])
            G /= np.abs(G) + 1e-12
            cc = np.fft.irfft(G, n * up, axis=1)
            cc = np.concatenate([cc[:, -maxlag * up:], cc[:, :maxlag * up + 1]], axis=1)
            lag = (np.argmax(cc, axis=1) - maxlag * up) / up
            D[i, j] = D[j, i] = np.percentile(np.abs(lag), pct) / fs * C
    return D


def _load(paths: list[Path], seconds: float = 1200.0) -> tuple[np.ndarray, int]:
    fs = sf.info(paths[0]).samplerate
    x = [sf.read(p, dtype="float32", frames=int(seconds * fs))[0] for p in paths]
    n = min(len(v) for v in x)
    return np.stack([v[:n] for v in x]), fs


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "data"
    a = sys.argv[1:] or ["dipco"]
    xyz = None
    if a[0] == "dipco":
        from mapoc.datasets.dipco import MIC_XYZ as xyz
        paths = [root / f"extracted/dipco/Dipco/audio/eval/S01_U03.CH{c}.wav" for c in range(1, 8)]
    elif a[0] == "ami":
        from mapoc.datasets.ami import MIC_XYZ as xyz
        paths = [root / f"raw/ami/ES2008a.Array1-{c:02d}.wav" for c in range(1, 9)]
    else:
        paths = [Path(p) for p in a[1:] if not p.startswith("--")]
    x, fs = _load(paths)
    D = pair_distances(x, fs)
    np.set_printoptions(precision=1, suppress=True, linewidth=140)
    print("measured pair distance (cm):\n", 100 * D)
    if xyz is not None:
        P = np.asarray(xyz)
        E = np.linalg.norm(P[:, None] - P[None], axis=2)
        iu = np.triu_indices(len(P), 1)
        print("adapter geometry (cm):\n", 100 * E)
        print(f"correlation measured vs geometry: {np.corrcoef(D[iu], E[iu])[0, 1]:.3f}  "
              f"(scale measured/geometry: {np.median(D[iu] / E[iu]):.2f})")


if __name__ == "__main__":
    main()
