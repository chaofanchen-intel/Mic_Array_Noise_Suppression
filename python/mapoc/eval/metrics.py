"""Accuracy metrics (research report v2 §6.1 + design review additions).

Every function is pure numpy, takes planar arrays and returns floats / dicts.
Which truth each metric needs is declared in ``mapoc.eval.registry``.

Conventions
  * signals: [C, N] or [N] float arrays at the same fs, already latency-compensated.
  * angles in degrees; see ``mapoc.geometry`` for the coordinate frame.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

EPS = 1e-12


# ------------------------------------------------------------------ waveform / enhancement

def si_sdr(est: np.ndarray, ref: np.ndarray, zero_mean: bool = True) -> float:
    """Scale-invariant SDR (dB), Le Roux et al. 2019. 1-D inputs."""
    est = np.asarray(est, dtype=np.float64).ravel()
    ref = np.asarray(ref, dtype=np.float64).ravel()
    n = min(len(est), len(ref))
    est, ref = est[:n], ref[:n]
    if zero_mean:
        est, ref = est - est.mean(), ref - ref.mean()
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + EPS)
    target = alpha * ref
    return float(10 * np.log10((np.dot(target, target) + EPS) / (np.dot(target - est, target - est) + EPS)))


def si_sdr_i(est: np.ndarray, mix_ref_ch: np.ndarray, ref: np.ndarray) -> float:
    """SI-SDR improvement over the unprocessed reference-mic signal."""
    return si_sdr(est, ref) - si_sdr(mix_ref_ch, ref)


def stoi(est: np.ndarray, ref: np.ndarray, fs: int, extended: bool = False) -> float:
    """(E)STOI via pystoi (internally resamples to 10 kHz -> not a fullband metric)."""
    from pystoi import stoi as _stoi

    n = min(len(est), len(ref))
    return float(_stoi(np.asarray(ref[:n], np.float64), np.asarray(est[:n], np.float64), fs, extended=extended))


def pesq_wb(est: np.ndarray, ref: np.ndarray, fs: int) -> float:
    """Wide-band PESQ (ITU-T P.862.2) at 16 kHz via the `pesq` package (ITU reference C code; evaluation use).
    Other rates are resampled to 16 kHz first, so at 48 kHz this does not see > 8 kHz content."""
    from pesq import pesq as _pesq

    n = min(len(est), len(ref))
    e, r = np.asarray(est[:n], np.float64), np.asarray(ref[:n], np.float64)
    if fs != 16000:
        import soxr
        e, r = soxr.resample(e, fs, 16000, quality="VHQ"), soxr.resample(r, fs, 16000, quality="VHQ")
    return float(_pesq(16000, r, e, "wb"))


def lsd(est: np.ndarray, ref: np.ndarray, fs: int, n_fft: int | None = None, f_lo: float = 0.0,
        f_hi: float | None = None) -> float:
    """Log-spectral distance (dB) on [f_lo, f_hi]. Used as a fullband (>8 kHz) fidelity check at 48 kHz."""
    from scipy.signal import stft as _stft

    n_fft = n_fft or int(2 ** np.ceil(np.log2(0.032 * fs)))
    n = min(len(est), len(ref))
    f, _, E = _stft(est[:n], fs, nperseg=n_fft, noverlap=n_fft * 3 // 4)
    _, _, R = _stft(ref[:n], fs, nperseg=n_fft, noverlap=n_fft * 3 // 4)
    band = (f >= f_lo) & (f <= (f_hi or fs / 2))
    pe = np.log10(np.abs(E[band]) ** 2 + 1e-10)
    pr = np.log10(np.abs(R[band]) ** 2 + 1e-10)
    active = (np.abs(R) ** 2).sum(0) > 1e-3 * (np.abs(R) ** 2).sum(0).max()   # ignore silent frames
    d = np.sqrt(np.mean((10 * (pe - pr)) ** 2, axis=0))
    return float(d[active].mean()) if active.any() else float("nan")


# ------------------------------------------------------------------ AEC

def _seg_power(x: np.ndarray, win: int) -> np.ndarray:
    n = (x.shape[-1] // win) * win
    return (x[..., :n].reshape(*x.shape[:-1], -1, win) ** 2).mean(-1)


def erle(mic: np.ndarray, out: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Per-channel ERLE (dB) = 10 log10(E[d^2]/E[e^2]) over far-end single-talk samples only.

    mic, out: [C, N] (same channel semantics: per-mic AEC output vs its own mic).
    mask: [N] bool, True on far-end single-talk samples. Never pass double-talk samples here.
    """
    mic, out = np.atleast_2d(mic), np.atleast_2d(out)
    n = min(mic.shape[-1], out.shape[-1])
    mic, out = mic[:, :n], out[:, :n]
    if mask is not None:
        m = np.asarray(mask[:n], bool)
        mic, out = mic[:, m], out[:, m]
    return 10 * np.log10((np.mean(mic.astype(np.float64) ** 2, -1) + EPS) /
                         (np.mean(out.astype(np.float64) ** 2, -1) + EPS))


def erle_track(mic: np.ndarray, out: np.ndarray, fs: int, win_s: float = 0.1) -> np.ndarray:
    """Segmental ERLE (dB) per channel, [C, T]. Use only on far-end single-talk recordings."""
    win = int(win_s * fs)
    pm = _seg_power(np.atleast_2d(mic).astype(np.float64), win)
    po = _seg_power(np.atleast_2d(out).astype(np.float64), win)
    return 10 * np.log10((pm + EPS) / (po + EPS))


def convergence_time(erle_db: np.ndarray, hop_s: float, tol_db: float = 3.0, tail_frac: float = 0.25,
                     start: int = 0) -> float:
    """Time (s, from ``start`` frame) until the 0.5 s moving-average segmental ERLE first reaches
    (steady-state - tol_db), steady-state = median of the last ``tail_frac`` of the track.
    Use ``start`` at an echo-path change to obtain the re-convergence time."""
    e = np.asarray(erle_db, float)[start:]
    if len(e) < 4:
        return float("nan")
    k = max(1, int(round(0.5 / hop_s)))
    ma = np.convolve(e, np.ones(k) / k, mode="valid")
    steady = np.median(e[int(len(e) * (1 - tail_frac)):])
    idx = np.nonzero(ma >= steady - tol_db)[0]
    return float(idx[0] * hop_s) if len(idx) else float("nan")


def erle_selfcheck() -> None:
    x = np.random.default_rng(0).standard_normal((2, 1000))
    assert np.allclose(erle(x, x), 0.0), "ERLE of a signal against itself must be 0 dB"


# ------------------------------------------------------------------ DoA

def az_error(az_est, az_true) -> np.ndarray:
    """Wrapped azimuth error in degrees, in [0, 180]."""
    d = np.abs((np.asarray(az_est, float) - np.asarray(az_true, float) + 180.0) % 360.0 - 180.0)
    return d


def angular_error_3d(az_est, el_est, az_true, el_true) -> np.ndarray:
    from mapoc.geometry import unit_vector

    u, v = unit_vector(az_est, el_est), unit_vector(az_true, el_true)
    return np.rad2deg(np.arccos(np.clip(np.sum(u * v, -1), -1.0, 1.0)))


def fold_ambiguity(az, ambiguity: str, array_axis_az: float = 90.0):
    """Map azimuths onto the range the geometry can identify.

    front_back: fold to [-90, 90] about the y-z plane (linear array in a baffle, e.g. laptop bezel).
    cone: linear array along ``array_axis_az`` -> only the angle to the axis is identifiable, in [0, 180].
    """
    az = np.asarray(az, float)
    if ambiguity == "none":
        return az
    if ambiguity == "front_back":
        a = (az + 180.0) % 360.0 - 180.0
        return np.where(a > 90, 180 - a, np.where(a < -90, -180 - a, a))
    if ambiguity == "cone":
        return az_error(az, array_axis_az)          # angle to the array axis
    raise ValueError(ambiguity)


def doa_frame_scores(est: list[list[tuple[float, float]]], ref: list[list[tuple[float, float]]],
                     threshold_deg: float = 20.0, use_elevation: bool = False) -> dict:
    """Multi-source DoA scoring with per-frame Hungarian matching.

    est/ref: per frame, list of (az, el). Frames where ``ref`` is empty count only false alarms.
    Returns pooled error statistics on matched pairs (error <= threshold counts as TP; matched pairs
    above the threshold count as both FP and FN, as in DCASE location-aware detection).
    """
    errs, tp, fp, fn = [], 0, 0, 0
    for e, r in zip(est, ref):
        if not r:
            fp += len(e)
            continue
        if not e:
            fn += len(r)
            continue
        E, R = np.asarray(e, float), np.asarray(r, float)
        if use_elevation:
            C = angular_error_3d(E[:, None, 0], E[:, None, 1], R[None, :, 0], R[None, :, 1])
        else:
            C = az_error(E[:, None, 0], R[None, :, 0])
        ri, ci = linear_sum_assignment(C)
        d = C[ri, ci]
        errs.extend(d.tolist())
        ok = d <= threshold_deg
        tp += int(ok.sum())
        fp += len(e) - int(ok.sum())
        fn += len(r) - int(ok.sum())
    errs = np.asarray(errs)
    out = {"n_ref": tp + fn, "tp": tp, "fp": fp, "fn": fn,
           "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1)}
    if len(errs):
        out.update(mae_deg=float(errs.mean()), median_deg=float(np.median(errs)),
                   p90_deg=float(np.percentile(errs, 90)),
                   acc10=float(np.mean(errs <= 10)), acc20=float(np.mean(errs <= 20)))
    return out


# ------------------------------------------------------------------ beamformer diagnostics

def wng_db(w: np.ndarray, d: np.ndarray) -> np.ndarray:
    """White-noise gain per frequency: |w^H d|^2 / (w^H w). w, d: [F, M]."""
    num = np.abs(np.sum(np.conj(w) * d, -1)) ** 2
    den = np.sum(np.abs(w) ** 2, -1)
    return 10 * np.log10((num + EPS) / (den + EPS))


def directivity_index_db(w: np.ndarray, freqs: np.ndarray, mic_xyz: np.ndarray, look_az: float,
                         look_el: float = 0.0, n_dirs: int = 2000) -> np.ndarray:
    """DI per frequency against a spherically isotropic field (Fibonacci-sphere integration)."""
    from mapoc.geometry import C_SOUND, unit_vector

    i = np.arange(n_dirs) + 0.5
    el = np.rad2deg(np.arcsin(1 - 2 * i / n_dirs))
    az = np.rad2deg(np.pi * (1 + 5 ** 0.5) * i) % 360
    U = unit_vector(az, el)                                    # [D, 3]
    tau = -(U @ mic_xyz.T) / C_SOUND                           # [D, M]
    u0 = unit_vector(look_az, look_el)
    tau0 = -(mic_xyz @ u0) / C_SOUND
    di = []
    for k, f in enumerate(freqs):
        D = np.exp(-2j * np.pi * f * tau)                      # [D, M]
        resp = np.abs(D @ np.conj(w[k])) ** 2
        look = np.abs(np.exp(-2j * np.pi * f * tau0) @ np.conj(w[k])) ** 2
        di.append(10 * np.log10((look + EPS) / (resp.mean() + EPS)))
    return np.asarray(di)
