"""Frame-causal STFT used by the Python prototypes.

frame = 2 * hop, sqrt-Hann analysis/synthesis (perfect reconstruction at 50 % overlap).
Algorithmic latency of an STFT-domain prototype = frame length (2 * hop); the offline
implementation returns time-aligned output (no shift) so metrics need no compensation.
"""
from __future__ import annotations

import numpy as np


class Stft:
    def __init__(self, hop: int):
        self.hop = hop
        self.frame = 2 * hop
        self.win = np.sqrt(np.hanning(self.frame + 1)[:-1]).astype(np.float64)   # periodic sqrt-Hann
        self.freqs_norm = np.fft.rfftfreq(self.frame)                              # multiply by fs

    @property
    def latency(self) -> int:
        return self.frame

    def analysis(self, x: np.ndarray) -> np.ndarray:
        """x [C, N] -> X [C, T, F]; frame t covers samples [t*hop - hop, t*hop + hop)."""
        x = np.atleast_2d(x).astype(np.float64)
        n = x.shape[-1]
        T = int(np.ceil(n / self.hop)) + 1
        xp = np.pad(x, ((0, 0), (self.hop, T * self.hop - n)))
        idx = np.arange(T)[:, None] * self.hop + np.arange(self.frame)[None]
        return np.fft.rfft(xp[:, idx] * self.win, axis=-1)

    def synthesis(self, X: np.ndarray, n: int) -> np.ndarray:
        X = np.asarray(X)
        C, T, _ = X.shape
        fr = np.fft.irfft(X, n=self.frame, axis=-1) * self.win
        y = np.zeros((C, (T + 1) * self.hop))
        for t in range(T):
            y[:, t * self.hop: t * self.hop + self.frame] += fr[:, t]
        return y[:, self.hop: self.hop + n].astype(np.float32)
