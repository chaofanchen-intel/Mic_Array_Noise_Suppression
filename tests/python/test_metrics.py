import numpy as np
import pytest

from mapoc.eval import metrics as M
from mapoc.eval.stats import summarize
from mapoc.geometry import steering_vector, uniform_circular


def test_si_sdr_scale_invariant_and_known_value():
    rng = np.random.default_rng(0)
    s = rng.standard_normal(16000)
    n = rng.standard_normal(16000)
    assert M.si_sdr(3.0 * s, s) > 100
    est = s + 0.1 * n                       # SNR 20 dB
    assert M.si_sdr(est, s) == pytest.approx(20.0, abs=0.3)
    assert M.si_sdr(5 * est, s) == pytest.approx(M.si_sdr(est, s), abs=1e-6)


def test_si_sdr_i():
    rng = np.random.default_rng(1)
    s, n = rng.standard_normal(8000), rng.standard_normal(8000)
    assert M.si_sdr_i(s + 0.1 * n, s + n, s) == pytest.approx(20.0, abs=0.5)


def test_erle_selfcheck_and_value():
    M.erle_selfcheck()
    rng = np.random.default_rng(2)
    d = rng.standard_normal((3, 4800))
    e = d * 0.1                              # 20 dB
    assert np.allclose(M.erle(d, e), 20.0)
    mask = np.zeros(4800, bool); mask[:2400] = True
    e2 = e.copy(); e2[:, 2400:] = d[:, 2400:]  # outside mask: no cancellation, must be ignored
    assert np.allclose(M.erle(d, e2, mask), 20.0)


def test_convergence_time():
    hop = 0.1
    track = np.concatenate([np.linspace(0, 30, 20), np.full(80, 30.0)])
    t = M.convergence_time(track, hop)
    assert 1.0 <= t <= 2.0


def test_az_error_wrap_and_ambiguity():
    assert M.az_error(179, -179) == pytest.approx(2)
    assert M.az_error(-90, 90) == pytest.approx(180)
    assert M.fold_ambiguity(150, "front_back") == pytest.approx(30)
    assert M.fold_ambiguity(-150, "front_back") == pytest.approx(-30)
    # cone around the y axis: az=30 and az=150 are indistinguishable for a ULA along y
    assert M.fold_ambiguity(30, "cone") == pytest.approx(M.fold_ambiguity(150, "cone"))


def test_angular_error_3d():
    assert M.angular_error_3d(0, 0, 0, 90) == pytest.approx(90)
    assert M.angular_error_3d(10, 20, 10, 20) == pytest.approx(0, abs=1e-5)


def test_doa_frame_scores_multisource():
    ref = [[(0, 0), (90, 0)], [(0, 0)], []]
    est = [[(85, 0), (3, 0)], [(60, 0)], [(10, 0)]]
    s = M.doa_frame_scores(est, ref, threshold_deg=20)
    assert s["tp"] == 2 and s["fn"] == 1 and s["fp"] == 2
    assert s["median_deg"] == pytest.approx(5)


def test_wng_das_equals_10log10_M():
    g = uniform_circular(6, 0.05)
    f = np.array([500.0, 2000.0])
    d = steering_vector(g, f, 30.0)
    w = d / g.num_mics                        # delay-and-sum
    assert np.allclose(M.wng_db(w, d), 10 * np.log10(6), atol=1e-6)


def test_di_omni_single_mic_is_zero():
    w = np.ones((1, 1), complex)
    di = M.directivity_index_db(w, np.array([1000.0]), np.zeros((1, 3)), 0.0)
    assert di[0] == pytest.approx(0, abs=1e-6)


def test_lsd_identity_zero():
    x = np.random.default_rng(3).standard_normal(48000)
    assert M.lsd(x, x, 48000) == pytest.approx(0, abs=1e-6)


def test_grouped_bootstrap_wider_than_iid():
    rng = np.random.default_rng(4)
    groups = np.repeat(np.arange(5), 40)
    v = rng.normal(0, 0.1, 200) + np.repeat(rng.normal(0, 3, 5), 40)
    iid, grp = summarize(v), summarize(v, groups)
    assert (grp["ci_hi"] - grp["ci_lo"]) > (iid["ci_hi"] - iid["ci_lo"])


def _speech_16k():
    """3 s of real speech (LibriSpeech, if downloaded) else None."""
    from mapoc.manifest import data_root
    lst = data_root() / "lists" / "librispeech_test-clean_near_dev_rel.txt"
    if not lst.exists():
        return None
    import soundfile as sf
    x, fs = sf.read(str(data_root() / lst.read_text().split()[0]))
    return x[: 3 * fs].astype(np.float64) if fs == 16000 else None


def test_pesq_identity_and_order():
    pytest = __import__("pytest")
    pytest.importorskip("pesq")
    x = _speech_16k()
    if x is None:
        pytest.skip("LibriSpeech not available")
    rng = np.random.default_rng(0)
    n = rng.standard_normal(len(x)) * np.std(x)
    assert M.pesq_wb(x, x, 16000) > 4.4
    assert M.pesq_wb(x + 0.1 * n, x, 16000) > M.pesq_wb(x + 1.0 * n, x, 16000)


def test_dnsmos_range_and_clean_beats_noisy():
    pytest = __import__("pytest")
    pytest.importorskip("onnxruntime")
    from mapoc.eval.dnsmos import dnsmos
    x = _speech_16k()
    if x is None:
        pytest.skip("LibriSpeech not available")
    n = np.random.default_rng(1).standard_normal(len(x)) * np.std(x)
    c, d = dnsmos(x, 16000), dnsmos(x + n, 16000)
    for v in (*c.values(), *d.values()):
        assert 1.0 <= v <= 5.0
    assert c["dnsmos_bak"] > d["dnsmos_bak"] + 0.5 and c["dnsmos_ovrl"] > d["dnsmos_ovrl"]


def test_compare_paired(tmp_path):
    from mapoc.eval.compare import compare
    rng = np.random.default_rng(2)
    base = rng.standard_normal(60)
    for name, off in (("a", 0.0), ("b", 0.5)):
        d = tmp_path / name
        d.mkdir()
        rows = ["item,g_room,si_sdr_i,us_p99"] + [f"i{i},r{i % 6},{base[i] + off + 0.05 * rng.standard_normal()},{10 + off}"
                                                for i in range(60)]
        (d / "metrics.csv").write_text("\n".join(rows) + "\n")
    r = {x["metric"]: x for x in compare(tmp_path / "a", tmp_path / "b", group="g_room")}
    assert r["si_sdr_i"]["b_better"] and r["si_sdr_i"]["group"] == "g_room" and r["si_sdr_i"]["n_groups"] == 6
    assert r["us_p99"]["significant"] and not r["us_p99"]["b_better"]      # lower is better for compute time
