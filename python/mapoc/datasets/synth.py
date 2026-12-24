"""SYN track: deterministic multichannel scenes synthesized from public material.

Each scene = near-end talker + noise (point / diffuse-approximation) + optional echo from R
loudspeakers, captured by an arbitrary array (any M, 16 or 48 kHz) in a shoebox room
(image-source RIRs via pyroomacoustics, or externally supplied measured RIRs).

All components are stored separately, so every metric has exact truth:
  mic          = near + echo + noise                       (M ch)
  near_truth   = near-end speech at every mic               (M ch, reverberant)
  clean_target = direct + early (50 ms) near-end at ref mic (1 ch)  -> NS/BF SI-SDR target
  echo_truth   = echo at every mic                          (M ch)
  noise_truth  = noise at every mic                         (M ch; includes the interfering talker, if any)
  render_ref   = loudspeaker driving signals                (R ch, before loudspeaker nonlinearity, bulk delay
                                                              and clock drift: what the AEC gets as reference)
  doa_truth    = JSON {az, el, dist} of the near-end talker (static) in the array frame
  activity     = JSON sample masks: far_st, near_st, double_talk, silence (activity thresholds on truth)

Source audio comes from public corpora via file lists; ``speechlike()`` exists only for unit tests.
Labelled real_or_sim = "synthetic" and reported on its own leaderboard, never pooled with real data.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from mapoc.audio import read_wav, resample, write_wav
from mapoc.datasets._common import frame_activity, runs
from mapoc.geometry import ArrayGeometry


@dataclass
class SceneSpec:
    fs: int = 16000
    duration_s: float = 8.0
    room_dim: tuple[float, float, float] = (6.0, 5.0, 3.0)
    rt60_s: float = 0.3
    array_center: tuple[float, float, float] = (3.0, 2.5, 1.0)
    array_yaw_deg: float = 0.0                 # rotation of the array frame about z (room frame)
    talker_az_deg: float = 30.0                # in the array frame
    talker_el_deg: float = 10.0
    talker_dist_m: float = 1.0
    snr_db: float | None = 5.0                 # near (reverberant, ref mic) vs noise; None = no noise
    noise_kind: str = "diffuse"                # diffuse | point
    n_noise_src: int = 8
    num_refs: int = 0                          # R loudspeakers (0 = no echo)
    speaker_offsets_m: list[list[float]] = field(default_factory=lambda: [[0.05, 0.0, -0.08], [0.05, 0.25, -0.08]])
    ser_db: float | None = 0.0                 # near vs echo at ref mic (double-talk part)
    speaker_nonlinearity: str = "none"         # none | soft_clip
    ref_dbfs: float | None = -24.0             # RMS (active samples) of the playback reference; None = legacy
    echo_gain_db: float = -6.0                 # device echo-path power gain ref -> ref mic (used with ref_dbfs)
    #   legacy (None): the reference was scaled together with the echo to reach the SER, leaving the digital
    #   playback 15-25 dB below the echo it causes (unrealistic: echo-path gain >> 1; SpeexDSP-style step control
    #   assumes |h| <= 1). Default: the reference keeps a realistic playback level and only the acoustic path
    #   (echo) is scaled to reach the SER.
    far_on_s: tuple[float, float] = (0.0, 1.0)   # far-end active window as fractions of duration
    near_on_s: tuple[float, float] = (0.0, 1.0)  # near-end active window as fractions of duration
    ref_mic: int = 0
    early_ms: float = 50.0
    seed: int = 0
    # echo-path change (re-convergence tests): at this fraction of the duration the device (array + loudspeakers)
    # is moved by path_change_move_m and rotated by path_change_yaw_deg; only the echo path switches (talker /
    # noise paths are unchanged). None = no change (default, original behaviour).
    path_change_frac: float | None = None
    path_change_move_m: tuple[float, float, float] = (0.4, -0.3, 0.0)
    path_change_yaw_deg: float = 60.0
    # interfering talker (directional, speech): None = none (default, original behaviour). Placed at
    # talker_az_deg + interf_sep_deg in the array frame, scaled to interf_sir_db (near vs interferer at the ref mic,
    # near-active samples; echo instead in scenes without near end) and added to the noise (noise_truth).
    interf_sir_db: float | None = None
    interf_sep_deg: float = 90.0
    interf_dist_m: float = 1.5
    interf_el_deg: float = 0.0
    # device effects between the render reference and the echo (all off by default = original behaviour):
    #   speaker_nl_db   loudspeaker distortion: drive = HPF(x + q), q = memoryless odd (saturation) + even (asymmetry)
    #                   distortion of x, scaled to speaker_nl_db relative to x (active samples). A linear AEC cannot
    #                   model q, so its ERLE is capped near -speaker_nl_db. Small loudspeakers: about -40 .. -20 dB.
    #   speaker_hpf_hz  loudspeaker low cut (2nd-order Butterworth high-pass; linear, applied when speaker_nl_db set)
    #   ref_delay_ms    bulk delay of the echo behind the reference (driver / DSP buffers before the loudspeaker)
    #   clock_drift_ppm capture clock vs render clock: the echo is time-scaled by (1 + ppm 1e-6) (separate crystals)
    speaker_nl_db: float | None = None
    speaker_hpf_hz: float = 150.0
    ref_delay_ms: float = 0.0
    clock_drift_ppm: float = 0.0


def speechlike(n: int, fs: int, rng: np.random.Generator, f0: float = 140.0) -> np.ndarray:
    """Test-only surrogate: voiced harmonic bursts + unvoiced noise with syllable-rate AM."""
    t = np.arange(n) / fs
    f0_t = f0 * (1 + 0.1 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6)))
    ph = 2 * np.pi * np.cumsum(f0_t) / fs
    voiced = sum(np.sin(k * ph) / k for k in range(1, int(min(4000, fs / 2 - 1) / f0)))
    env = np.clip(np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, 6)), 0, None) ** 2
    env *= (np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 6)) > -0.3)
    x = env * (voiced + 0.3 * rng.standard_normal(n))
    return (x / (np.abs(x).max() + 1e-9) * 0.5).astype(np.float32)


def _speaker_distort(x: np.ndarray, fs: int, nl_db: float, hpf_hz: float) -> np.ndarray:
    """Loudspeaker model: HPF(x + q), q = saturation (odd) + asymmetry (even) distortion of x, shaped on x / rms(x)
    (level-independent) and scaled to nl_db below x on active samples; HPF = 2nd-order small-driver low cut."""
    from scipy.signal import butter, sosfilt
    sos = butter(2, hpf_hz, btype="highpass", fs=fs, output="sos")
    act = _active(x, fs)
    sig = np.sqrt(_pow(x, act)) + 1e-12
    u = x / sig
    c = 2.0                                                   # saturation knee at 2 rms
    q = sosfilt(sos, (c * np.tanh(u / c) - u) + 0.3 * u ** 2)  # HPF removes the DC of the even term
    q *= np.sqrt(10 ** (nl_db / 10) / (_pow(q, act) + 1e-20))
    return sosfilt(sos, x + sig * q).astype(np.float32)


def _delay_drift(x: np.ndarray, fs: int, delay_ms: float, ppm: float) -> np.ndarray:
    """y[n] = x((n - D) * (1 + ppm 1e-6)): bulk delay D and clock drift (time scaling), windowed-sinc interpolation."""
    n = x.shape[-1]
    t = (np.arange(n) - delay_ms * 1e-3 * fs) * (1.0 + ppm * 1e-6)
    if ppm == 0.0 and float(delay_ms * 1e-3 * fs).is_integer():
        d = int(delay_ms * 1e-3 * fs)
        return np.concatenate([np.zeros(d, x.dtype), x[: n - d]]) if d > 0 else x.copy()
    half = 16
    i0 = np.floor(t).astype(np.int64)
    frac = t - i0
    y = np.zeros(n, np.float64)
    for k in range(-half + 1, half + 1):
        idx = i0 + k
        ok = (idx >= 0) & (idx < n)
        arg = frac - k
        w = np.sinc(arg) * (0.5 + 0.5 * np.cos(np.pi * arg / half))
        y[ok] += w[ok] * x[idx[ok]]
    return y.astype(np.float32)


def _place(spec: SceneSpec, geom: ArrayGeometry):
    yaw = np.deg2rad(spec.array_yaw_deg)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    center = np.asarray(spec.array_center, float)
    mics = (Rz @ geom.mic_xyz_m.T).T + center
    from mapoc.geometry import unit_vector
    talker = center + Rz @ (spec.talker_dist_m * unit_vector(spec.talker_az_deg, spec.talker_el_deg))
    spk = [center + Rz @ np.asarray(o, float) for o in spec.speaker_offsets_m[: spec.num_refs]]
    return Rz, center, mics, talker, spk


def _check_inside(p, dim, margin=0.1):
    if np.any(p < margin) or np.any(p > np.asarray(dim) - margin):
        raise ValueError(f"position {np.round(p, 3)} outside room {dim}")


def compute_rirs(spec: SceneSpec, mics: np.ndarray, sources: list[np.ndarray]) -> list[np.ndarray]:
    """Image-source RIRs; returns per source an array [M, L]."""
    import pyroomacoustics as pra

    for p in [*mics, *sources]:
        _check_inside(p, spec.room_dim)
    e_abs, max_order = pra.inverse_sabine(spec.rt60_s, spec.room_dim)
    room = pra.ShoeBox(spec.room_dim, fs=spec.fs, materials=pra.Material(e_abs), max_order=max_order,
                       air_absorption=False)
    for s in sources:
        room.add_source(s)
    room.add_microphone_array(mics.T)
    room.compute_rir()
    out = []
    for si in range(len(sources)):
        L = max(len(room.rir[m][si]) for m in range(len(mics)))
        h = np.zeros((len(mics), L))
        for m in range(len(mics)):
            r = room.rir[m][si]
            h[m, : len(r)] = r
        out.append(h)
    return out


def _conv(x: np.ndarray, h: np.ndarray, n: int) -> np.ndarray:
    return np.stack([fftconvolve(x, hm)[:n] for hm in h]).astype(np.float32)


def _direct_early(h: np.ndarray, fs: int, early_ms: float) -> np.ndarray:
    d = int(np.argmax(np.abs(h)))
    out = np.zeros_like(h)
    end = min(len(h), d + int(early_ms * 1e-3 * fs))
    out[:end] = h[:end]
    return out


def _window_mask(n: int, frac: tuple[float, float]) -> np.ndarray:
    m = np.zeros(n, bool)
    m[int(frac[0] * n): int(frac[1] * n)] = True
    return m


def _fit(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(x) >= n:
        o = rng.integers(0, len(x) - n + 1)
        return x[o: o + n]
    return np.tile(x, int(np.ceil(n / len(x))))[:n]


def _pow(x, mask=None) -> float:
    x = np.asarray(x, np.float64)
    if mask is not None and mask.any():
        x = x[mask]
    return float(np.mean(x ** 2) + 1e-20)


def _active(x: np.ndarray, fs: int) -> np.ndarray:
    """Level-reference activity: 20 ms frames within 40 dB of the loudest; incomplete last frame inactive."""
    return frame_activity(x, fs, tail=False)


def generate_scene(spec: SceneSpec, geom: ArrayGeometry, near_src: np.ndarray,
                   far_src: list[np.ndarray] | None = None, noise_src: list[np.ndarray] | None = None,
                   interf_src: np.ndarray | None = None) -> dict:
    """Return a dict of planar float32 arrays + metadata. Inputs are mono signals at spec.fs."""
    rng = np.random.default_rng(spec.seed)
    fs, n = spec.fs, int(spec.duration_s * spec.fs)
    _, _, mics, talker, spk = _place(spec, geom)

    srcs = [talker, *spk]
    noise_pos = []
    if spec.snr_db is not None:
        k = 1 if spec.noise_kind == "point" else spec.n_noise_src
        lo, hi = np.full(3, 0.3), np.asarray(spec.room_dim) - 0.3
        noise_pos = [rng.uniform(lo, hi) for _ in range(k)]
    interf_pos = []
    if spec.interf_sir_db is not None:
        from mapoc.geometry import unit_vector
        Rz, center = _place(spec, geom)[:2]
        interf_pos = [center + Rz @ (spec.interf_dist_m * unit_vector(spec.talker_az_deg + spec.interf_sep_deg,
                                                                        spec.interf_el_deg))]
    rirs = compute_rirs(spec, mics, srcs + noise_pos + interf_pos)
    h_talk, h_spk = rirs[0], rirs[1: 1 + len(spk)]
    h_noise = rirs[1 + len(spk): 1 + len(spk) + len(noise_pos)]

    near_dry = _fit(near_src, n, rng) * _window_mask(n, spec.near_on_s)
    near = _conv(near_dry, h_talk, n)
    near_on = _active(near[spec.ref_mic], fs)          # level references use active samples only
    target = _conv(near_dry, _direct_early(h_talk[spec.ref_mic], fs, spec.early_ms)[None], n)[0]
    r = spec.ref_mic

    out = {"near_truth": near, "clean_target": target[None]}
    echo = np.zeros_like(near)
    ref = np.zeros((0, n), np.float32)
    if spec.num_refs:
        assert far_src and len(far_src) >= spec.num_refs
        fmask = _window_mask(n, spec.far_on_s)
        ref = np.stack([_fit(f, n, rng) * fmask for f in far_src[: spec.num_refs]]).astype(np.float32)
        if spec.ref_dbfs is not None:
            for j in range(ref.shape[0]):
                ref[j] *= np.sqrt(10 ** (spec.ref_dbfs / 10) / _pow(ref[j], _active(ref[j], fs)))
        drive = np.tanh(2.0 * ref) / 2.0 if spec.speaker_nonlinearity == "soft_clip" else ref
        if spec.speaker_nl_db is not None:
            drive = np.stack([_speaker_distort(drive[j], fs, spec.speaker_nl_db, spec.speaker_hpf_hz)
                              for j in range(drive.shape[0])])
        if spec.ref_delay_ms or spec.clock_drift_ppm:
            drive = np.stack([_delay_drift(drive[j], fs, spec.ref_delay_ms, spec.clock_drift_ppm)
                              for j in range(drive.shape[0])])
        for j in range(spec.num_refs):
            echo += _conv(drive[j], h_spk[j], n)
        if spec.path_change_frac is not None:
            from dataclasses import replace
            moved = replace(spec, array_center=tuple(np.asarray(spec.array_center) + np.asarray(spec.path_change_move_m)),
                            array_yaw_deg=spec.array_yaw_deg + spec.path_change_yaw_deg)
            _, _, mics2, _, spk2 = _place(moved, geom)
            h_spk2 = compute_rirs(spec, mics2, spk2)
            c = int(spec.path_change_frac * n)
            for j in range(spec.num_refs):
                echo[:, c:] += _conv(drive[j], h_spk2[j], n)[:, c:] - _conv(drive[j], h_spk[j], n)[:, c:]
        if spec.ref_dbfs is not None:
            # fixed device echo path: pyroomacoustics RIRs are 1/d (no 1/4pi), i.e. +22 dB at 8 cm -> normalise the
            # loudspeaker->mic gain (one scalar for all mics, also after a path change); SER then sets the near end.
            c0 = int(spec.path_change_frac * n) if spec.path_change_frac is not None else n
            pe = _pow(echo[r, :c0], _active(echo[r, :c0], fs))
            pr = float(np.mean([_pow(ref[j, :c0], _active(ref[j, :c0], fs)) for j in range(ref.shape[0])]))
            echo *= np.sqrt(10 ** (spec.echo_gain_db / 10) * pr / pe)
            if spec.ser_db is not None and near_on.any():
                gn = np.sqrt(_pow(echo[r], _active(echo[r], fs)) * 10 ** (spec.ser_db / 10) / _pow(near[r], near_on))
                near = near * gn
                target = target * gn
                out.update(near_truth=near, clean_target=target[None])
        elif spec.ser_db is not None and near_on.any():
            g = np.sqrt(_pow(near[r], near_on) / _pow(echo[r], _active(echo[r], fs)) / 10 ** (spec.ser_db / 10))
            echo *= g
            ref *= g  # legacy: reference scaled with the echo (keeps the path gain ~ RIR gain)
    noise = np.zeros_like(near)
    if spec.snr_db is not None:
        for j, h in enumerate(h_noise):
            src = _fit(noise_src[j % len(noise_src)], n, rng) if noise_src else rng.standard_normal(n)
            noise += _conv(src.astype(np.float32), h, n)
        # SNR is near-end (active samples) vs noise; scenes without near-end use echo-to-noise (ENR) instead
        lvl = _pow(near[r], near_on) if near_on.any() else _pow(echo[r], _active(echo[r], fs))
        noise *= np.sqrt(lvl / _pow(noise[r]) / 10 ** (spec.snr_db / 10))
    interf = np.zeros_like(near)
    if spec.interf_sir_db is not None:
        assert interf_src is not None, "interf_sir_db needs an interferer signal"
        ri = np.random.default_rng([spec.seed, 3])         # own stream: the rest of the scene is unchanged
        interf = _conv(_fit(interf_src, n, ri).astype(np.float32), rirs[-1], n)
        lvl = _pow(near[r], near_on) if near_on.any() else _pow(echo[r], _active(echo[r], fs))
        interf *= np.sqrt(lvl / _pow(interf[r], _active(interf[r], fs)) / 10 ** (spec.interf_sir_db / 10))
        noise = noise + interf
    mic = near + echo + noise
    peak = np.abs(mic).max()
    scale = 0.9 / peak if peak > 0.9 else 1.0
    out.update(mic=mic * scale, near_truth=near * scale, clean_target=out["clean_target"] * scale,
               echo_truth=echo * scale, noise_truth=noise * scale, render_ref=ref * scale)

    near_act = _active(near[r], fs)
    far_act = _active(echo[r], fs) if spec.num_refs else np.zeros(n, bool)
    az, el = float(spec.talker_az_deg), float(spec.talker_el_deg)       # array frame by construction
    out["meta"] = {
        "spec": asdict(spec), "array_id": geom.id,
        "doa_truth": {"static": True, "sources": [{"az_deg": az, "el_deg": el, "dist_m": spec.talker_dist_m}]},
        "activity": {"far_st": (far_act & ~near_act), "near_st": (near_act & ~far_act),
                     "double_talk": (far_act & near_act)},
        "path_change_sample": (int(spec.path_change_frac * n) if spec.num_refs and spec.path_change_frac is not None
                               else None),
        "achieved": {
            "snr_db": (10 * np.log10(_pow(near[r], near_on) / _pow(noise[r]))
                       if spec.snr_db is not None and near_on.any() else None),
            "enr_db": (10 * np.log10(_pow(echo[r], far_act) / _pow(noise[r]))
                       if spec.snr_db is not None and far_act.any() else None),
            "ser_db": (10 * np.log10(_pow(near[r], near_on) / _pow(echo[r], far_act))
                       if spec.num_refs and near_on.any() and far_act.any() else None),
            "sir_db": (10 * np.log10(_pow(near[r], near_on) / _pow(interf[r], _active(interf[r], fs)))
                       if spec.interf_sir_db is not None and near_on.any() else None),
        },
    }
    return out


def write_scene(scene: dict, out_dir: Path, rel_to: Path) -> dict[str, str]:
    """Write WAVs/JSON for one scene; return the manifest ``references`` dict (+ 'mic')."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fs = scene["meta"]["spec"]["fs"]
    paths = {}
    for k in ("mic", "near_truth", "clean_target", "echo_truth", "noise_truth", "render_ref"):
        x = scene[k]
        if x.size == 0 or (k != "mic" and not np.any(x)):
            continue
        write_wav(out_dir / f"{k}.wav", x, fs)
        paths[k] = str((out_dir / f"{k}.wav").relative_to(rel_to))
    (out_dir / "doa_truth.json").write_text(json.dumps(scene["meta"]["doa_truth"]))
    paths["doa_truth"] = str((out_dir / "doa_truth.json").relative_to(rel_to))
    act = {k: runs(v) for k, v in scene["meta"]["activity"].items()}
    act["num_samples"] = int(scene["mic"].shape[-1])
    (out_dir / "activity.json").write_text(json.dumps(act))
    paths["activity"] = str((out_dir / "activity.json").relative_to(rel_to))
    return paths


def load_mono_list(files: list[str | Path], fs: int) -> list[np.ndarray]:
    out = []
    for f in files:
        x, sr = read_wav(f)
        out.append(resample(x[:1], sr, fs)[0])
    return out
