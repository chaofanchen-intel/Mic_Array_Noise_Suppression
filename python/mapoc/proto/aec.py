"""Linear AEC prototype: partitioned-block frequency-domain adaptive filter (PBFDAF, overlap-save,
constrained), M x R filters, M -> M output ("M->M per-mic AEC", report §5.4(0)).

Step normalisation (frequency-domain NLMS), per bin k:
    mu / (P_k + delta * Pavg_k + 1e-4 * mean_k(P_k)),  P_k = sum_{r,p} |X_{r,p}(k)|^2 over the filter span,
    Pavg_k = P_k smoothed with time constant avg_tau_s (~1 s).
Lessons from the smoke tests (see docs/design_review.md, R-11):
  * normalising by the current block only diverges on speech (quiet block, loud older partitions);
  * a regulariser relative to the peak bin is too small in bins where speech has little energy
    (white noise there is amplified ~1e4 and the filter never recovers);
  * the delta * Pavg_k term keeps far-end pauses from amplifying noise-driven updates.
Plain NLMS stays weak at low echo-to-noise ratio; step-size control (MDF VSS / FDKF) is a P0 item of the baseline evaluation (done: pbfdaf_vss in cpp/).

Double-talk control: 'none' (baseline), or 'oracle' (freeze adaptation on oracle double-talk samples,
isolates the effect of the DTD; never used for the headline score).

This mirrors the planned C kernel ``cpp/kernels/aec_pbfdaf.h``; tests cross-check the two.
"""
from __future__ import annotations

import numpy as np


class PbfdafAec:
    def __init__(self, fs: int, hop: int, num_mics: int, num_refs: int, filter_ms: float = 200.0,
                 mu: float = 0.6, delta: float = 0.3, avg_tau_s: float = 1.0):
        self.fs, self.B, self.M, self.R = fs, hop, num_mics, num_refs
        self.P = int(np.ceil(filter_ms * 1e-3 * fs / hop))   # partitions
        self.N = 2 * hop
        self.mu, self.delta = mu, delta
        self.avg_alpha = float(np.exp(-hop / (avg_tau_s * fs)))
        self.reset()

    @property
    def latency_samples(self) -> int:
        return 0                     # overlap-save with block = hop: output block aligned with input block

    def reset(self) -> None:
        K = self.N // 2 + 1
        self.W = np.zeros((self.M, self.R, self.P, K), complex)   # filter partitions
        self.Xh = np.zeros((self.R, self.P, K), complex)          # history of reference spectra (p=0 newest)
        self.xbuf = np.zeros((self.R, self.N))
        self.pavg = None

    def process_block(self, mic: np.ndarray, ref: np.ndarray, adapt: bool = True) -> np.ndarray:
        """mic [M, B], ref [R, B] -> error [M, B]."""
        B = self.B
        self.xbuf = np.concatenate([self.xbuf[:, B:], ref], 1)
        self.Xh = np.roll(self.Xh, 1, axis=1)
        self.Xh[:, 0] = np.fft.rfft(self.xbuf, axis=-1)
        Y = np.einsum("mrpk,rpk->mk", self.W, self.Xh)
        e = mic - np.fft.irfft(Y, n=self.N, axis=-1)[:, B:]
        pw = (np.abs(self.Xh) ** 2).sum((0, 1))                     # [K] power over the filter span
        self.pavg = pw.copy() if self.pavg is None else self.avg_alpha * self.pavg + (1 - self.avg_alpha) * pw
        if adapt:
            E = np.fft.rfft(np.concatenate([np.zeros((self.M, B)), e], 1), axis=-1)       # [M, K]
            norm = pw + self.delta * self.pavg + 1e-4 * pw.mean() + 1e-12
            G = np.einsum("mk,rpk->mrpk", E, np.conj(self.Xh)) / norm
            g = np.fft.irfft(G, n=self.N, axis=-1)
            g[..., B:] = 0                                         # gradient constraint (linear convolution)
            self.W += self.mu * np.fft.rfft(g, axis=-1)
        return e

    def process(self, mic: np.ndarray, ref: np.ndarray, freeze: np.ndarray | None = None) -> np.ndarray:
        mic, ref = np.atleast_2d(mic).astype(np.float64), np.atleast_2d(ref).astype(np.float64)
        n = mic.shape[-1]
        nb = int(np.ceil(n / self.B))
        pad = nb * self.B - n
        mic = np.pad(mic, ((0, 0), (0, pad)))
        ref = np.pad(ref, ((0, 0), (0, pad)))
        out = np.zeros_like(mic)
        for b in range(nb):
            s = slice(b * self.B, (b + 1) * self.B)
            adapt = True if freeze is None else not bool(freeze[s].any())
            out[:, s] = self.process_block(mic[:, s], ref[:, s], adapt)
        return out[:, :n].astype(np.float32)
