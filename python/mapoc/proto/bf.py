"""Beamforming prototypes (M -> 1): DAS, MPDR (MVDR with the mixture covariance, diagonal loading),
and oracle-noise MVDR (upper-bound diagnostic, needs noise truth). Steering vectors are normalised to
the reference mic so the distortionless response equals the target image at ``ref_mic`` (matches the
``clean_target`` definition and keeps SI-SDR alignment).

Shadow filtering: ``process(..., shadow={name: [M, N]})`` applies exactly the same time-varying
weights to each truth component (near / noise / echo), so output SNR gain and target distortion are
measured separately instead of being mixed into one SI-SDR number (design review R-07).
"""
from __future__ import annotations

import numpy as np

from mapoc.geometry import ArrayGeometry, steering_vector
from mapoc.proto.stft import Stft


class BfProto:
    def __init__(self, algo: str, geom: ArrayGeometry, fs: int, hop: int, ref_mic: int = 0,
                 loading: float = 0.05, cov_alpha: float = 0.98):
        if algo not in ("das", "mpdr", "mvdr_oracle_noise"):
            raise ValueError(algo)
        self.algo, self.geom, self.fs, self.stft = algo, geom, fs, Stft(hop)
        self.ref, self.loading, self.alpha = ref_mic, loading, cov_alpha
        self.freqs = self.stft.freqs_norm * fs
        self.last_weights = None

    @property
    def latency_samples(self) -> int:
        return self.stft.latency

    def steering(self, az_deg: float, el_deg: float = 0.0) -> np.ndarray:
        d = steering_vector(self.geom, self.freqs, az_deg, el_deg)     # [F, M]
        return d / d[:, self.ref: self.ref + 1]

    def process(self, x: np.ndarray, az_deg: float, el_deg: float = 0.0, noise: np.ndarray | None = None,
                shadow: dict[str, np.ndarray] | None = None):
        n = x.shape[-1]
        X = self.stft.analysis(x)                                       # [M, T, F]
        S = {k: self.stft.analysis(v) for k, v in (shadow or {}).items()}
        M, T, F = X.shape
        d = self.steering(az_deg, el_deg)
        if self.algo == "das":
            W = np.broadcast_to(d / M, (T, F, M))
        else:
            Z = X if self.algo == "mpdr" else self.stft.analysis(noise)
            R = np.tile(np.eye(M, dtype=complex), (F, 1, 1)) * 1e-6
            W = np.empty((T, F, M), complex)
            for t in range(T):                                          # causal recursive covariance
                z = Z[:, t, :].T                                        # [F, M]
                R = self.alpha * R + (1 - self.alpha) * np.einsum("fm,fn->fmn", z, np.conj(z))
                tr = np.real(np.trace(R, axis1=1, axis2=2))[:, None, None] / M
                Rinv_d = np.linalg.solve(R + self.loading * tr * np.eye(M), d[..., None])[..., 0]
                W[t] = Rinv_d / (np.einsum("fm,fm->f", np.conj(d), Rinv_d)[:, None] + 1e-12)
        self.last_weights = np.asarray(W[-1])
        apply = lambda Y: self.stft.synthesis(np.einsum("tfm,mtf->tf", np.conj(W), Y)[None], n)
        y = apply(X)
        if shadow is None:
            return y
        return y, {k: apply(v) for k, v in S.items()}
