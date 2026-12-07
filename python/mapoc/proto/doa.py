"""DoA prototypes on top of pyroomacoustics (SRP-PHAT, MUSIC, NormMUSIC, TOPS, CSSM, WAVES) plus a
pairwise GCC-PHAT least-squares estimator. Causal block processing: every ``update_s`` an estimate is
made from the last ``window_s`` of STFT frames. Output rows: {sample, t_s, sources:[{az_deg, el_deg, conf}]}
where ``sample`` is the last input sample used (the decision time)."""
from __future__ import annotations

import numpy as np

from mapoc.geometry import C_SOUND, ArrayGeometry
from mapoc.proto.stft import Stft

PRA_ALGOS = {"srp_phat": "SRP", "music": "MUSIC", "normmusic": "NormMUSIC", "tops": "TOPS",
             "cssm": "CSSM", "waves": "WAVES"}


class DoaProto:
    def __init__(self, algo: str, geom: ArrayGeometry, fs: int, hop: int, num_src: int = 1,
                 window_s: float = 0.5, update_s: float = 0.1, freq_range=(300.0, 3500.0), grid_deg: float = 1.0):
        self.algo, self.geom, self.fs, self.hop = algo, geom, fs, hop
        self.stft = Stft(hop)
        self.num_src, self.win, self.upd = num_src, int(window_s * fs / hop), max(1, int(update_s * fs / hop))
        self.freq_range = freq_range
        self.grid = np.deg2rad(np.arange(-180, 180, grid_deg))
        if algo in PRA_ALGOS:
            import pyroomacoustics as pra
            self._pra = pra.doa.algorithms[PRA_ALGOS[algo]](
                geom.mic_xyz_m.T, fs, self.stft.frame, c=C_SOUND, num_src=num_src, dim=2, azimuth=self.grid)
        elif algo != "gcc_phat":
            raise ValueError(algo)

    def _gcc_phat(self, X: np.ndarray) -> list[tuple[float, float, float]]:
        """Steered GCC-PHAT sum over all pairs on an azimuth grid (= SRP-PHAT in pair form)."""
        f = self.stft.freqs_norm * self.fs
        band = (f >= self.freq_range[0]) & (f <= self.freq_range[1])
        Xb = X[:, :, band]                                           # [M, T, Fb]
        u = np.stack([np.cos(self.grid), np.sin(self.grid), np.zeros_like(self.grid)], 1)
        tau = -(u @ self.geom.mic_xyz_m.T) / C_SOUND                 # [G, M]
        score = np.zeros(len(self.grid))
        M = X.shape[0]
        for i in range(M):
            for j in range(i + 1, M):
                cs = (Xb[i] * np.conj(Xb[j])).mean(0)
                cs /= np.abs(cs) + 1e-12
                ph = np.exp(2j * np.pi * np.outer(tau[:, i] - tau[:, j], f[band]))
                score += np.real(ph @ cs)
        order = np.argsort(score)[::-1][: self.num_src]
        return [(float(np.rad2deg(self.grid[k])), 0.0, float(score[k])) for k in order]

    def process(self, x: np.ndarray) -> list[dict]:
        X = self.stft.analysis(x)                                    # [M, T, F]
        rows = []
        for t in range(self.win, X.shape[1], self.upd):
            blk = X[:, t - self.win: t]
            if self.algo == "gcc_phat":
                est = self._gcc_phat(blk)
            else:
                self._pra.locate_sources(blk.transpose(0, 2, 1), freq_range=list(self.freq_range))
                az = np.atleast_1d(self._pra.azimuth_recon)
                est = [(float((np.rad2deg(a) + 180) % 360 - 180), 0.0, 1.0) for a in az]
            sample = min(t * self.hop + self.hop, x.shape[-1]) - 1
            rows.append({"sample": int(sample), "t_s": sample / self.fs,
                         "sources": [{"az_deg": a, "el_deg": e, "conf": c} for a, e, c in est]})
        return rows
