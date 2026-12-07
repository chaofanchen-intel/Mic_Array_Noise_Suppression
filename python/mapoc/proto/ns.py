"""Traditional single-channel NS prototypes: Wiener / MMSE-LSA with decision-directed a-priori SNR
and a minimum-statistics-style noise tracker. Frame-causal (each frame uses only past frames)."""
from __future__ import annotations

import numpy as np
from scipy.special import exp1

from mapoc.proto.stft import Stft


class SpectralNs:
    """gain: 'wiener' | 'lsa' | 'specsub'. Applied per channel (multichannel input -> per-channel NS)."""

    def __init__(self, fs: int, hop: int, gain: str = "lsa", alpha_dd: float = 0.98, g_min_db: float = -15.0,
                 minstat_win_s: float = 1.5, bias: float = 1.5, psd_smooth: float = 0.8):
        self.fs, self.stft, self.gain = fs, Stft(hop), gain
        self.alpha, self.g_min = alpha_dd, 10 ** (g_min_db / 20)
        self.L = max(1, int(minstat_win_s * fs / hop))
        self.bias, self.beta = bias, psd_smooth

    @property
    def latency_samples(self) -> int:
        return self.stft.latency

    def process(self, x: np.ndarray) -> np.ndarray:
        X = self.stft.analysis(x)                         # [C, T, F]
        C, T, F = X.shape
        Y = np.empty_like(X)
        P = np.abs(X) ** 2
        for c in range(C):
            S = P[c, 0].copy()
            hist = np.full((self.L, F), np.inf)
            noise = P[c, : min(T, 5)].mean(0) + 1e-10    # bootstrap from the first 5 frames
            g_prev, gamma_prev = np.ones(F), np.ones(F)
            for t in range(T):
                S = self.beta * S + (1 - self.beta) * P[c, t]
                hist[t % self.L] = S
                if t >= 5:
                    noise = np.minimum(self.bias * hist.min(0), np.maximum(S, 1e-10))
                gamma = np.minimum(P[c, t] / noise, 1e4)
                xi = self.alpha * g_prev ** 2 * gamma_prev + (1 - self.alpha) * np.maximum(gamma - 1, 0)
                xi = np.maximum(xi, 10 ** (-25 / 10))
                if self.gain == "wiener":
                    g = xi / (1 + xi)
                elif self.gain == "lsa":
                    v = xi / (1 + xi) * gamma
                    g = xi / (1 + xi) * np.exp(0.5 * exp1(np.maximum(v, 1e-8)))
                elif self.gain == "specsub":
                    g = np.sqrt(np.maximum(1 - 1 / np.maximum(gamma, 1e-10), 0))
                else:
                    raise ValueError(self.gain)
                g = np.clip(g, self.g_min, 1.0)
                Y[c, t] = g * X[c, t]
                g_prev, gamma_prev = g, gamma
        return self.stft.synthesis(Y, np.atleast_2d(x).shape[-1])
