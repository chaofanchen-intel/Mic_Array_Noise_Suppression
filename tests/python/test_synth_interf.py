"""SYN generator: optional interfering talker (interf_* scene keys)."""
from pathlib import Path

import numpy as np
import pytest

from mapoc.datasets.synth import SceneSpec, generate_scene, speechlike
from mapoc.geometry import ArrayGeometry

REPO = Path(__file__).resolve().parents[2]
pytest.importorskip("pyroomacoustics")


def _scene(**kw):
    fs, n = 16000, 3 * 16000
    rng = np.random.default_rng(1)
    near, far, intf = (speechlike(2 * n, fs, rng, f0=f) for f in (120.0, 220.0, 170.0))
    noise = [rng.standard_normal(2 * n).astype(np.float32) * 0.1]
    geom = ArrayGeometry.load(REPO / "configs" / "arrays" / "uca6_r4.63cm.yaml")
    spec = SceneSpec(fs=fs, duration_s=3.0, rt60_s=0.3, snr_db=20.0, num_refs=1, ser_db=0.0, seed=7,
                     talker_az_deg=30.0, **kw)
    return generate_scene(spec, geom, near, [far], noise, intf if "interf_sir_db" in kw else None)


def test_interferer_adds_to_noise_only_and_hits_sir():
    a = _scene()
    b = _scene(interf_sir_db=5.0, interf_sep_deg=90.0, interf_dist_m=1.5)
    # output peak normalisation may differ: recover the scale from the near-end, which is otherwise unchanged
    g = np.dot(b["near_truth"].ravel(), a["near_truth"].ravel()) / np.dot(a["near_truth"].ravel(), a["near_truth"].ravel())
    np.testing.assert_allclose(b["near_truth"], g * a["near_truth"], atol=1e-6)
    np.testing.assert_allclose(b["echo_truth"], g * a["echo_truth"], atol=1e-6)
    interf = b["noise_truth"] - g * a["noise_truth"]
    assert np.mean(interf ** 2) > 10 * np.mean((g * a["noise_truth"]) ** 2)    # 5 dB SIR vs 20 dB SNR background
    np.testing.assert_allclose(b["mic"], b["near_truth"] + b["echo_truth"] + b["noise_truth"], atol=1e-6)
    assert b["meta"]["achieved"]["sir_db"] == pytest.approx(5.0, abs=1e-3)
    assert a["meta"]["achieved"]["sir_db"] is None


def test_interferer_direction_differs_from_target():
    """Inter-mic lag of the interferer (mic 0 vs mic 3, opposite ends of the ring) matches its azimuth, not the target's."""
    a = _scene()
    b = _scene(interf_sir_db=0.0, interf_sep_deg=90.0, interf_dist_m=1.5)
    g = np.dot(b["near_truth"].ravel(), a["near_truth"].ravel()) / np.dot(a["near_truth"].ravel(), a["near_truth"].ravel())
    x = b["noise_truth"] - g * a["noise_truth"]
    fs, c, d = 16000, 343.0, 2 * 0.0463
    up = 8                                   # sub-sample lag by FFT interpolation
    X0, X3 = np.fft.rfft(x[0], up * len(x[0])), np.fft.rfft(x[3], up * len(x[3]))
    cc = np.fft.irfft(X0 * np.conj(X3) / (np.abs(X0 * np.conj(X3)) + 1e-12))
    m = int(np.ceil(d / c * fs * up)) + 2
    lags = np.r_[np.arange(0, m), np.arange(-m, 0)]
    lag = lags[np.argmax(np.r_[cc[:m], cc[-m:]])] / (fs * up)
    # mic 0 at +x, mic 3 at -x: a source at azimuth az reaches mic 0 earlier by d*cos(az)/c (lag of x0 vs x3 negative)
    expect_i = -d * np.cos(np.deg2rad(30.0 + 90.0)) / c
    expect_t = -d * np.cos(np.deg2rad(30.0)) / c
    assert abs(lag - expect_i) < abs(lag - expect_t)
