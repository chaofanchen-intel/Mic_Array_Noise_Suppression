"""AI modules through OvModel (C++ mapoc_run) against the upstream contracts run directly in Python OpenVINO.

Checks state binding, native-block adaptation inside the 10 ms runner, latency compensation, reset between files,
and (mask-MVDR) the alignment of the delayed beamformer path. MAPOC_RUN overrides the executable."""
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mapoc.audio import read_wav, write_wav

REPO = Path(__file__).resolve().parents[2]
EXE = Path(os.environ.get("MAPOC_RUN", REPO / "build" / "mapoc_run"))
XML = REPO / "models/omz/noise-suppression-denseunet-ll-0001/FP32/noise-suppression-denseunet-ll-0001.xml"
GTCRN = REPO / "models/gtcrn/stream_onnx_models_gtcrn_simple.onnx"
MSAEC = REPO / "models/ms_aec_icassp2022/baseline_icassp2022_dec-baseline-model-icassp2022.onnx"
DTLNAEC = REPO / "models/dtln_aec"
DFN3 = REPO / "models/dfn3/dfn3_stream.onnx"
DFN3_FP16 = REPO / "models/dfn3/dfn3_stream_fp16.onnx"
ov = pytest.importorskip("openvino")


def _has_npu() -> bool:
    """NPU present? Queried directly: Core().available_devices also enumerates the GPU, and the GPU runtime on some
    machines aborts the process while doing so (seen with kernel 7.0 / compute-runtime on the PTL 358H)."""
    try:
        ov.Core().get_property("NPU", "FULL_DEVICE_NAME")
        return True
    except Exception:
        return False


def _upstream(x: np.ndarray) -> np.ndarray:
    """Model README loop: 128-sample patches, states from the previous call (zeros first), output shifted by 'delay'."""
    cm = ov.Core().compile_model(str(XML), "CPU", {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 1})
    req = cm.create_infer_request()
    st = {i.get_any_name(): np.zeros(i.shape, np.float32) for i in cm.inputs if i.get_any_name() != "input"}
    n = len(x)
    delay = None
    pad = np.concatenate([x, np.zeros(384 + 128, np.float32)])
    out = []
    for s in range(0, n + 384, 128):
        res = req.infer({"input": pad[None, s:s + 128], **st})
        st = {k: res[cm.output(k.replace("inp_", "out_"))] for k in st}
        out.append(res[cm.output("output")][0])
        delay = int(np.asarray(res[cm.output("delay")]).ravel()[0])
    return np.concatenate(out)[delay:delay + n]


@pytest.mark.skipif(not (EXE.exists() and XML.exists()), reason="C++ not built or model not downloaded")
def test_denseunet_cpp_matches_upstream_loop(tmp_path):
    fs, n = 16000, 16000 * 3
    rng = np.random.default_rng(1)
    t = np.arange(n) / fs
    x = (0.2 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 2 * t) > 0) + 0.05 * rng.standard_normal(n))
    x = x.astype(np.float32)
    write_wav(tmp_path / "mic.wav", x[None], fs)
    (tmp_path / "aux.txt").write_text("ref_mic 0\n")
    fl = "".join(f"i{k}\t{tmp_path/'mic.wav'}\t-\t{tmp_path/f'out{k}'}\t{tmp_path/'aux.txt'}\n" for k in range(2))
    (tmp_path / "fl.tsv").write_text(fl)
    subprocess.run([str(EXE), "--task", "ns", "--type", "denseunet_ll", "--filelist", str(tmp_path / "fl.tsv"),
                    "--hop-ms", "10", "--params", "threads=1"], check=True)
    y0, _ = read_wav(tmp_path / "out0" / "out.wav")
    y1, _ = read_wav(tmp_path / "out1" / "out.wav")
    ref = _upstream(x)
    assert y0.shape == (1, n)
    assert np.array_equal(y0, y1), "second file differs: states not reset between files"
    err = np.abs(y0[0] - ref).max() / np.abs(ref).max()
    assert err < 1e-4, err
    # it is a denoiser: the stationary noise between the tone bursts is reduced
    gap = (np.sin(2 * np.pi * 2 * t) <= 0)
    gap[: fs // 2] = False
    assert np.mean(y0[0][gap] ** 2) < 0.3 * np.mean(x[gap] ** 2)


def _win(n):
    return np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)   # periodic sqrt-Hann


def _run(tmp_path, task, typ, mic, fs, ref=None, params="threads=1", aux="ref_mic 0\n", hop_ms=10):
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_wav(tmp_path / "mic.wav", mic, fs)
    r = "-"
    if ref is not None:
        write_wav(tmp_path / "ref.wav", ref, fs)
        r = str(tmp_path / "ref.wav")
    (tmp_path / "aux.txt").write_text(aux)
    (tmp_path / "fl.tsv").write_text(f"i\t{tmp_path/'mic.wav'}\t{r}\t{tmp_path/'out'}\t{tmp_path/'aux.txt'}\n")
    subprocess.run([str(EXE), "--task", task, "--type", typ, "--filelist", str(tmp_path / "fl.tsv"),
                    "--hop-ms", str(hop_ms), "--params", params], check=True)
    return read_wav(tmp_path / "out" / "out.wav")[0]


def _noisy(n, fs, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    return (0.2 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 2 * t) > 0)
            + 0.05 * rng.standard_normal(n)).astype(np.float32)


@pytest.mark.skipif(not (EXE.exists() and GTCRN.exists()), reason="C++ not built or model not downloaded")
def test_gtcrn_cpp_matches_upstream_frames(tmp_path):
    fs, n, H = 16000, 16000 * 3, 256
    x = _noisy(n, fs, 2)
    y = _run(tmp_path, "ns", "gtcrn", x[None], fs)[0]
    # upstream stream loop (gtcrn_stream.py): one STFT frame per call, three caches; causal framing, sqrt-Hann OLA
    cm = ov.Core().compile_model(str(GTCRN), "CPU", {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 1})
    st = {i.get_any_name(): np.zeros(i.shape, np.float32) for i in cm.inputs if i.get_any_name() != "mix"}
    w = _win(2 * H)
    xp = np.concatenate([np.zeros(H, np.float32), x, np.zeros(2 * H, np.float32)])
    ola = np.zeros(len(xp) + 2 * H)
    for k in range((n + H) // H + 1):   # every output sample gets both overlapping frames
        X = np.fft.rfft(xp[k * H:k * H + 2 * H] * w)
        res = cm({"mix": np.stack([X.real, X.imag], -1).astype(np.float32)[None, :, None, :], **st})
        st = {k2: res[cm.output(k2 + "_out")] for k2 in st}
        E = res[cm.output("enh")][0, :, 0]
        ola[k * H:k * H + 2 * H] += np.fft.irfft(E[:, 0] + 1j * E[:, 1]) * w
    ref = ola[H:H + n]                  # xp index = input index + H; streaming emits it one hop later (latency)
    err = np.abs(y - ref).max() / np.abs(ref).max()
    assert err < 1e-4, err


@pytest.mark.skipif(not (EXE.exists() and DFN3.exists()), reason="C++ not built or DF3 not exported")
def test_dfn3_cpp_matches_exported_graph(tmp_path):
    """DF3 export contract (scripts/export_dfn3.py): 480 in -> 480 out, X -> new_X, zero states = initial state,
    constant 'delay'. The export itself checks the graph against the official offline df.enhance()."""
    fs, n, H = 48000, 48000 * 3, 480
    x = _noisy(n, fs, 6)
    y = _run(tmp_path, "ns", "dfn3", x[None], fs, params="threads=1,level_dbfs=0")[0]
    core = ov.Core()
    model = core.read_model(str(DFN3))      # names as exported (compiled ports may carry internal aliases)
    st = {i.get_any_name(): np.zeros(i.get_shape(), np.float32) for i in model.inputs
          if i.get_any_name() != "input_frame"}
    cm = core.compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 1})
    xp = np.concatenate([x, np.zeros(4 * H, np.float32)])
    out = []
    for s in range(0, n + 4 * H, H):
        res = cm({"input_frame": xp[s:s + H], **st})
        st = {k: res[cm.output("new_" + k)] for k in st}
        out.append(res[cm.output("enhanced_audio_frame")])
    d = int(np.asarray(res[cm.output("delay")]).ravel()[0])
    assert d == 3 * H
    ref = np.concatenate(out)[d:d + n]
    err = np.abs(y - ref).max() / np.abs(ref).max()
    assert err < 1e-4, err
    gap = (np.sin(2 * np.pi * 2 * np.arange(n) / fs) <= 0)
    gap[: fs // 2] = False
    assert np.mean(y[gap] ** 2) < 0.3 * np.mean(x[gap] ** 2)


@pytest.mark.skipif(not (EXE.exists() and DFN3.exists()), reason="C++ not built or DF3 not exported")
def test_dfn3_level_normaliser(tmp_path):
    """Default dfn3 normalises the input to -26 dBFS and undoes the gain on the output: a copy 34 dB quieter gives
    the same output 34 dB quieter (once the 1 s running level has settled), and is not muted as the raw model is."""
    fs, n = 48000, 48000 * 4
    x = _noisy(n, fs, 7)                                  # about -20 dBFS
    q = (x * 0.02).astype(np.float32)                     # -34 dB
    y = _run(tmp_path / "a", "ns", "dfn3", x[None], fs)[0]
    yq = _run(tmp_path / "b", "ns", "dfn3", q[None], fs)[0]
    raw = _run(tmp_path / "c", "ns", "dfn3", q[None], fs, params="threads=1,level_dbfs=0")[0]
    s = slice(2 * fs, n)
    err = np.sum((yq[s] / 0.02 - y[s]) ** 2) / np.sum(y[s] ** 2)
    assert err < 1e-3, err
    assert np.mean(yq[s] ** 2) > 10 * np.mean(raw[s] ** 2)


@pytest.mark.skipif(not (EXE.exists() and DFN3_FP16.exists()), reason="C++ not built or DF3 fp16 not exported")
def test_dfn3_fp16_graph(tmp_path):
    """export --fp16 is the same model rescaled into the FP16 range: in f32 it equals the plain graph; on the NPU
    (FP16 compute) it stays close to the CPU f32 output, where the plain graph collapses (about 6 dB SNR)."""
    fs, n = 48000, 48000 * 3
    x = _noisy(n, fs, 8)
    y = _run(tmp_path / "a", "ns", "dfn3", x[None], fs)[0]
    yf = _run(tmp_path / "b", "ns", "dfn3", x[None], fs, params=f"threads=1,model={DFN3_FP16}")[0]
    snr = lambda a, b: 10 * np.log10(np.sum(a ** 2) / np.sum((a - b) ** 2))
    assert snr(y, yf) > 60, snr(y, yf)
    if _has_npu():
        yn = _run(tmp_path / "c", "ns", "dfn3", x[None], fs, params="device=NPU")[0]   # default: the fp16 graph
        assert snr(y, yn) > 20, snr(y, yn)


@pytest.mark.skipif(not (EXE.exists() and MSAEC.exists()), reason="C++ not built or model not downloaded")
def test_ms_aec_cpp_matches_upstream_enhance(tmp_path):
    fs, n, H = 16000, 16000 * 4, 160
    rng = np.random.default_rng(3)
    far = (0.1 * rng.standard_normal(n)).astype(np.float32)
    h = rng.standard_normal(300) * np.exp(-np.arange(300) / 50) * 0.3
    mic = (np.convolve(far, h)[:n] + 1e-3 * rng.standard_normal(n)).astype(np.float32)
    y = _run(tmp_path, "aec", "ms_aec_icassp2022", mic[None], fs, ref=far[None])[0]
    # upstream baseline/icassp2022/enhance.py DECModel.enhance (onnxruntime replaced by OpenVINO)
    cm = ov.Core().compile_model(str(MSAEC), "CPU", {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 1})
    w = np.sqrt(np.hanning(2 * H + 1)[:-1]).astype(np.float32)
    xm, xf = np.pad(mic, (H, 0)), np.pad(far, (H, 0))
    h1 = np.zeros((1, 1, 322), np.float32)
    h2 = np.zeros((1, 1, 322), np.float32)
    back = np.zeros(len(xm) + 2 * H)
    lp = lambda s: np.log10(np.maximum(s ** 2, 1e-12))
    for i in range(0, len(xm) - 2 * H, H):
        cm_ = np.fft.rfft(xm[i:i + 2 * H] * w, 2 * H)
        cf = np.fft.rfft(xf[i:i + 2 * H] * w)
        feat = (np.concatenate([lp(np.abs(cm_)), lp(np.abs(cf))]) / 20.0).astype(np.float32)[None, None]
        res = cm({"input": feat, "h01": h1, "h02": h2})
        mask, h1, h2 = res[cm.output("output")][0, 0], res[cm.output("hn1")], res[cm.output("hn2")]
        back[i:i + 2 * H] += np.fft.irfft(mask * cm_, 2 * H) * w
    ref = back[H:H + n]
    m = n - 2 * H                        # upstream stops one frame before the end
    err = np.abs(y[:m] - ref[:m]).max() / np.abs(ref[:m]).max()
    assert err < 1e-3, err
    assert np.mean(y[fs:m] ** 2) < 0.1 * np.mean(mic[fs:m] ** 2)    # far-end single talk: echo suppressed


def _dtln_aec_upstream(mic, far, units, lead=384):
    """upstream run_aec.py process_file (tflite.Interpreter replaced by OpenVINO; ports by TFLite index;
    the final whole-file peak normalisation is left out, it is not causal). Upstream pads lead = 384 zeros in front:
    three silent warm-up frames for the LSTMs, and its output stays 384 samples late after its own trim.
    lead = 0 is the plain streaming loop (what a real-time device runs), output aligned with the input."""
    L, H = 512, 128
    core = ov.Core()
    cfg = {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 1}
    m1, m2 = (core.compile_model(str(DTLNAEC / f"dtln_aec_{units}_{k}.tflite"), "CPU", cfg) for k in (1, 2))
    pre, post = np.zeros(lead), np.zeros(2 * (L - H) - lead)
    audio, lpb = np.concatenate([pre, mic, post]), np.concatenate([pre, far, post])
    s1 = np.zeros(m1.inputs[1].shape, np.float32)
    s2 = np.zeros(m2.inputs[1].shape, np.float32)
    ib, il, ob = np.zeros(L, np.float32), np.zeros(L, np.float32), np.zeros(L, np.float32)
    out = np.zeros(len(audio))
    for idx in range((len(audio) - (L - H)) // H):
        ib[:-H], ib[-H:] = ib[H:], audio[idx * H:idx * H + H]
        il[:-H], il[-H:] = il[H:], lpb[idx * H:idx * H + H]
        X = np.fft.rfft(ib).astype(np.complex64)
        mag = np.abs(X).reshape(1, 1, -1).astype(np.float32)
        lmag = np.abs(np.fft.rfft(il).astype(np.complex64)).reshape(1, 1, -1).astype(np.float32)
        r1 = m1([mag, s1, lmag])
        mask, s1 = r1[m1.outputs[0]], r1[m1.outputs[1]]
        est = np.fft.irfft(X * mask).reshape(1, 1, -1).astype(np.float32)
        r2 = m2([est, s2, il.reshape(1, 1, -1)])
        blk, s2 = r2[m2.outputs[0]], r2[m2.outputs[1]]
        ob[:-H], ob[-H:] = ob[H:], 0
        ob += np.squeeze(blk)
        out[idx * H:idx * H + H] = ob[:H]
    return out[L - H:L - H + len(mic)]


@pytest.mark.skipif(not (EXE.exists() and (DTLNAEC / "dtln_aec_128_1.tflite").exists()),
                    reason="C++ not built or model not downloaded")
def test_dtln_aec_cpp_matches_upstream_run_aec(tmp_path):
    fs, n = 16000, 16000 * 4
    rng = np.random.default_rng(4)
    far = (0.1 * rng.standard_normal(n)).astype(np.float32)
    h = rng.standard_normal(300) * np.exp(-np.arange(300) / 50) * 0.3
    mic = (np.convolve(far, h)[:n] + 1e-3 * rng.standard_normal(n)).astype(np.float32)
    for units in (128, 512):
        y = _run(tmp_path / str(units), "aec", "dtln_aec", mic[None], fs, ref=far[None],
                 params=f"threads=1,units={units}")[0]
        ref = _dtln_aec_upstream(mic, far, units, lead=0)
        err = np.abs(y - ref).max() / np.abs(ref).max()
        assert err < 1e-3, (units, err)
        assert np.mean(y[fs:] ** 2) < 0.1 * np.mean(mic[fs:] ** 2), units   # far-end single talk: echo removed


@pytest.mark.skipif(not (EXE.exists() and (DTLNAEC / "dtln_aec_128_1.tflite").exists()),
                    reason="C++ not built or model not downloaded")
def test_cascade_aec_is_linear_then_res(tmp_path):
    """cascade = linear AEC, then the RES stage on its output with the same far end. res=none at the RES block is
    pbfdaf_vss at that block; the full cascade equals dtln_aec run on the saved pbfdaf output."""
    fs, n = 16000, 16000 * 4
    rng = np.random.default_rng(5)
    far = (0.1 * rng.standard_normal(n)).astype(np.float32)
    h = rng.standard_normal(300) * np.exp(-np.arange(300) / 50) * 0.3
    near = 0.05 * np.sin(2 * np.pi * 300 * np.arange(n) / fs) * (np.arange(n) > 2 * fs)
    mic = (np.convolve(far, h)[:n] + near + 1e-3 * rng.standard_normal(n)).astype(np.float32)
    lin = _run(tmp_path / "lin", "aec", "pbfdaf_vss", mic[None], fs, ref=far[None], params="filter_ms=200", hop_ms=8)
    none = _run(tmp_path / "none", "aec", "cascade", mic[None], fs, ref=far[None], params="res=none", hop_ms=8)
    assert np.array_equal(lin, none)
    res = _run(tmp_path / "res", "aec", "dtln_aec", lin, fs, ref=far[None], params="units=128", hop_ms=8)
    cas = _run(tmp_path / "cas", "aec", "cascade", mic[None], fs, ref=far[None], params="res=dtln_aec,res_units=128")
    # the last 384 samples (RES latency) come from the runner's end-of-stream flush, where the cascade's linear stage
    # still subtracts its echo estimate from the zero-padded capture; the two-pass run had cut the linear output at n
    m = n - 384
    cas, res = cas[0], res[0]
    err = np.abs(cas[:m] - res[:m]).max() / np.abs(res[:m]).max()
    assert err < 1e-5, err


@pytest.mark.skipif(not (EXE.exists() and GTCRN.exists()), reason="C++ not built or model not downloaded")
def test_mask_mvdr_output_is_aligned(tmp_path):
    """mask-MVDR delays the array path by D = L_ns + B_ns - gcd(B_ns, hop); the runner must compensate it, so the
    output is time-aligned with the ref mic (the BF passes a broadside talker almost unchanged)."""
    fs, n, M = 16000, 16000 * 3, 4
    s = _noisy(n, fs, 4)
    rng = np.random.default_rng(5)
    mic = np.stack([s + 0.02 * rng.standard_normal(n).astype(np.float32) for _ in range(M)])
    geo = "".join(f"mic {0.03*np.cos(2*np.pi*m/M):.6f} {0.03*np.sin(2*np.pi*m/M):.6f} 0.000000\n" for m in range(M))
    y = _run(tmp_path, "bf", "mvdr_rtf", mic, fs, params="noise_cov=mask,mask_ns=gtcrn",
             aux="ref_mic 0\nsteer 0 0 90\n" + geo)[0]
    ri = __import__("json").loads((tmp_path / "out" / "run_item.json").read_text())
    assert ri["mask_delay_samples"] == 256 + 256 - 32 and ri["latency_samples"] == 160 + 480
    lags = np.arange(-400, 401)
    xc = [np.dot(s[fs + max(0, -l):n - max(0, l)], y[fs + max(0, l):n - max(0, -l)][: n - fs - abs(l)]) for l in lags]
    assert lags[int(np.argmax(xc))] == 0


@pytest.mark.skipif(not (EXE.exists() and GTCRN.exists() and (DTLNAEC / "dtln_aec_128_1.tflite").exists()),
                    reason="C++ not built or model not downloaded")
def test_pipeline_chain_and_alignment(tmp_path):
    """task pipeline chains the single modules: with stateless later stages (DAS, no NS) it equals the AEC run fed to
    the BF run by hand. Stateful later stages (MVDR, GTCRN) see the earlier stages' start-up output inside the chain,
    as a device would, so they are only checked for alignment: output vs talker cross-correlation peak at lag 0 with
    latency = L_aec + L_bf + D_ns + L_ns. MonoBlockAdapter itself: C++ test Pipeline.MonoBlockAdapterDelay."""
    fs, n, M = 16000, 16000 * 4, 4
    rng = np.random.default_rng(9)
    far = (0.1 * rng.standard_normal(n)).astype(np.float32)
    s = _noisy(n, fs, 10)
    echo = [np.convolve(far, rng.standard_normal(200) * np.exp(-np.arange(200) / 40) * 0.2)[:n] for _ in range(M)]
    mic = np.stack([s + echo[m] + 0.01 * rng.standard_normal(n) for m in range(M)]).astype(np.float32)
    geo = "".join(f"mic {0.03*np.cos(2*np.pi*m/M):.6f} {0.03*np.sin(2*np.pi*m/M):.6f} 0.000000\n" for m in range(M))
    aux = "ref_mic 0\nsteer 0 0 90\n" + geo
    aecp = "aec=cascade,aec_res=dtln_aec,aec_res_units=128"
    y = _run(tmp_path / "p", "pipeline", "pipeline", mic, fs, ref=far[None], aux=aux, params=aecp + ",bf=das,ns=none")[0]
    a = _run(tmp_path / "a", "aec", "cascade", mic, fs, ref=far[None], params="res=dtln_aec,res_units=128")
    b = _run(tmp_path / "b", "bf", "das", a, fs, aux=aux, hop_ms=8)[0]
    m = n - 512
    assert np.abs(y[:m] - b[:m]).max() < 1e-6 * np.abs(b[:m]).max()
    y = _run(tmp_path / "q", "pipeline", "pipeline", mic, fs, ref=far[None], aux=aux, params=aecp + ",bf=mvdr,ns=gtcrn")[0]
    ri = __import__("json").loads((tmp_path / "q" / "out" / "run_item.json").read_text())
    assert ri["block_samples"] == 128 and ri["latency_samples"] == 384 + 128 + (256 - 128) + 256
    lags = np.arange(-300, 301)
    xc = [np.dot(s[fs + max(0, -l):n - 1000 - max(0, l)], y[fs + max(0, l):n - 1000 - max(0, -l)]) for l in lags]
    assert lags[int(np.argmax(xc))] == 0


@pytest.mark.skipif(not (EXE.exists() and (DTLNAEC / "dtln_aec_128_1.tflite").exists()),
                    reason="C++ not built or model not downloaded")
def test_pipeline_structure_b_res_on_beam(tmp_path):
    """Structure B (res=): linear AEC per mic -> BF -> RES on the beam, the chain at the RES block. Inside the chain the
    beam is L_bf late, so the RES render reference is delayed by L_bf too. With DAS (stateless) and a silent lead-in
    (so the BF's first block is exactly zero) the chain equals: pbfdaf per mic, DAS, then dtln_aec on the beam with
    L_bf zeros in front of beam and far end."""
    fs, n, M, lead = 16000, 16000 * 4, 4, 8000
    rng = np.random.default_rng(11)
    far = (0.1 * rng.standard_normal(n)).astype(np.float32)
    s = _noisy(n, fs, 12)
    echo = [np.convolve(far, rng.standard_normal(200) * np.exp(-np.arange(200) / 40) * 0.2)[:n] for _ in range(M)]
    mic = np.stack([s + echo[m] + 0.01 * rng.standard_normal(n) for m in range(M)]).astype(np.float32)
    mic[:, :lead] = 0
    far[:lead] = 0
    geo = "".join(f"mic {0.03*np.cos(2*np.pi*m/M):.6f} {0.03*np.sin(2*np.pi*m/M):.6f} 0.000000\n" for m in range(M))
    aux = "ref_mic 0\nsteer 0 0 90\n" + geo
    y = _run(tmp_path / "p", "pipeline", "pipeline", mic, fs, ref=far[None], aux=aux,
             params="aec=pbfdaf_vss,aec_filter_ms=200,bf=das,res=dtln_aec,res_units=128")[0]
    ri = __import__("json").loads((tmp_path / "p" / "out" / "run_item.json").read_text())
    assert ri["block_samples"] == 128 and ri["latency_bf"] == 128 and ri["latency_samples"] == 128 + 384
    a = _run(tmp_path / "a", "aec", "pbfdaf_vss", mic, fs, ref=far[None], params="filter_ms=200", hop_ms=8)
    b = _run(tmp_path / "b", "bf", "das", a, fs, aux=aux, hop_ms=8)[0]
    z = np.zeros(128, np.float32)
    r = _run(tmp_path / "r", "aec", "dtln_aec", np.concatenate([z, b])[None], fs,
             ref=np.concatenate([z, far])[None], params="units=128", hop_ms=8)[0][128:]
    m = n - 1024      # end-of-stream flush differs (the chain pads its input, the two-pass run its intermediate)
    err = np.abs(y[:m] - r[:m]).max() / np.abs(r[:m]).max()
    assert err < 1e-5, err


@pytest.mark.skipif(not (EXE.exists() and (DTLNAEC / "dtln_aec_128_1.tflite").exists()),
                    reason="C++ not built or model not downloaded")
def test_pipeline_bf_switch(tmp_path):
    """BF switch (sw=, structure B): sw=log leaves the beam path bit-identical; with the weight pinned to 0 the output
    is the second RES on the ref mic, i.e. dtln_aec on pbfdaf ch 0 delayed by L_bf (same render delay as the beam)."""
    fs, n, M, lead = 16000, 16000 * 4, 4, 8000
    rng = np.random.default_rng(13)
    far = (0.1 * rng.standard_normal(n)).astype(np.float32)
    s = _noisy(n, fs, 14)
    echo = [np.convolve(far, rng.standard_normal(200) * np.exp(-np.arange(200) / 40) * 0.2)[:n] for _ in range(M)]
    mic = np.stack([s + echo[m] + 0.01 * rng.standard_normal(n) for m in range(M)]).astype(np.float32)
    mic[:, :lead] = 0
    far[:lead] = 0
    geo = "".join(f"mic {0.03*np.cos(2*np.pi*m/M):.6f} {0.03*np.sin(2*np.pi*m/M):.6f} 0.000000\n" for m in range(M))
    aux = "ref_mic 0\nsteer 0 0 90\n" + geo
    base = "aec=pbfdaf_vss,aec_filter_ms=200,bf=das,res=dtln_aec,res_units=128"
    y0 = _run(tmp_path / "p", "pipeline", "pipeline", mic, fs, ref=far[None], aux=aux, params=base)[0]
    yl = _run(tmp_path / "l", "pipeline", "pipeline", mic, fs, ref=far[None], aux=aux, params=base + ",sw=log")[0]
    assert np.array_equal(y0, yl)
    log = [__import__("json").loads(l) for l in (tmp_path / "l" / "out" / "switch.jsonl").read_text().splitlines()]
    assert log and all(e["w"] == 1.0 for e in log)
    yz = _run(tmp_path / "z", "pipeline", "pipeline", mic, fs, ref=far[None], aux=aux,
              params=base + ",sw=gain,sw_lo=1000,sw_hi=2000,sw_w0=0")[0]
    a = _run(tmp_path / "a", "aec", "pbfdaf_vss", mic, fs, ref=far[None], params="filter_ms=200", hop_ms=8)
    z = np.zeros(128, np.float32)
    r = _run(tmp_path / "r", "aec", "dtln_aec", np.concatenate([z, a[0]])[None], fs,
             ref=np.concatenate([z, far])[None], params="units=128", hop_ms=8)[0][128:]
    m = n - 1024
    err = np.abs(yz[:m] - r[:m]).max() / np.abs(r[:m]).max()
    assert err < 1e-5, err
