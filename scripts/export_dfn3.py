#!/usr/bin/env python3
"""Export DeepFilterNet3 (official weights) as one stateful streaming ONNX graph for the C++ runner (ns type dfn3).

The graph is torchDF's pure-torch streaming DF3 (STFT, ERB / complex features with their running norms, encoder,
ERB decoder, DF decoder, ERB gains, deep filter, ISTFT): 480 samples in -> 480 samples out at 48 kHz, every state
input X paired with the output new_X (the contract of cpp/ns/omz_ns.cpp). Two changes for the runner:
  * states are stored as offsets from their initial value, so an all-zero state is the initial state
    (OvModel::reset_states() zeroes states; DF3's two feature-norm states do not start at zero);
  * a constant output "delay" carries the input -> output shift, measured here against the official offline
    df.enhance() on a real file (expected 1440 samples = 480 STFT + 2 x 480 lookahead = 30 ms).

torch and deepfilternet are not project dependencies; run this in a throwaway Python 3.11 env:

    uv venv -p 3.11 /tmp/dfx/venv
    VIRTUAL_ENV=/tmp/dfx/venv uv pip install torch==2.3.1 torchaudio==2.3.1 deepfilternet==0.5.6 "numpy<2" \\
        onnx==1.16.2 onnxruntime==1.18.1 soundfile
    python scripts/fetch_models.py                       # pinned DF3 weights + torchDF script, checksummed
    /tmp/dfx/venv/bin/python -I scripts/export_dfn3.py   # -> models/dfn3/dfn3_stream.onnx (+ .json report)

    /tmp/dfx/venv/bin/python -I scripts/export_dfn3.py --fp16   # -> models/dfn3/dfn3_stream_fp16.onnx (NPU)

--fp16 writes the same model reformulated for FP16 devices (the NPU computes in FP16 only). torchDF scales the
spectrum by 1/960, so bin powers span 1e-10 (the ERB eps) .. 0.06; below FP16's smallest normal (6.1e-5) the eps
flushes to zero and log10 gives -inf / NaN. The FP16 graph carries the spectrum scaled by SPEC_SCALE = 800 (powers
6.4e-5 .. 4e4, inside the FP16 normal range) and compensates every use exactly: ERB dB - 20 log10 S, unit-norm
output / sqrt(S) (its state is S times larger), synthesis / S. The ERB mean-norm state (about -75 dB, FP16 spacing
0.06, too coarse for its 1 % per-frame update) is computed as an offset from its initial value. In exact arithmetic
the output is unchanged; the export checks it against the plain graph (SNR > 60 dB in f32).

The checks fail the export (exit 1) if the streaming graph does not reproduce the offline model or if onnxruntime
does not reproduce torch. OpenVINO loading is checked afterwards by the C++ tests / mapoc_latency.
"""
import argparse
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from typing import Tuple

from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "models" / "dfn3"
OPSET = 17
STATES = ["erb_norm_state", "band_unit_norm_state", "analysis_mem", "synthesis_mem", "rolling_erb_buf",
          "rolling_feat_spec_buf", "rolling_c0_buf", "rolling_spec_buf_x", "rolling_spec_buf_y", "enc_hidden",
          "erb_dec_hidden", "df_dec_hidden"]


class OffsetStates(nn.Module):
    """Stored state = true state - initial state, so zeros are the initial state. Adds the constant 'delay'."""

    def __init__(self, inner: nn.Module, init_erb: Tensor, init_band: Tensor, delay: int):
        super().__init__()
        self.inner = inner
        self.register_buffer("init_erb", init_erb.clone())
        self.register_buffer("init_band", init_band.clone())
        self.register_buffer("delay_samples", torch.tensor([float(delay)]))

    def forward(self, input_frame: Tensor, erb_norm_state: Tensor, band_unit_norm_state: Tensor,
                analysis_mem: Tensor, synthesis_mem: Tensor, rolling_erb_buf: Tensor, rolling_feat_spec_buf: Tensor,
                rolling_c0_buf: Tensor, rolling_spec_buf_x: Tensor, rolling_spec_buf_y: Tensor, enc_hidden: Tensor,
                erb_dec_hidden: Tensor, df_dec_hidden: Tensor):
        o = self.inner(input_frame, erb_norm_state + self.init_erb, band_unit_norm_state + self.init_band,
                       analysis_mem, synthesis_mem, rolling_erb_buf, rolling_feat_spec_buf, rolling_c0_buf,
                       rolling_spec_buf_x, rolling_spec_buf_y, enc_hidden, erb_dec_hidden, df_dec_hidden)
        return (o[0], o[1] - self.init_erb, o[2] - self.init_band, o[3], o[4], o[5], o[6], o[7], o[8], o[9], o[10],
                o[11], o[12], self.delay_samples * 1.0)


SPEC_SCALE = 800.0


class OffsetStatesFp16(nn.Module):
    """OffsetStates for the FP16 graph: the ERB norm state goes in and out as an offset (the patched
    band_mean_norm_erb works on offsets); the unit-norm state offset is relative to the scaled initial state."""

    def __init__(self, inner: nn.Module, init_erb: Tensor, init_band: Tensor, delay: int):
        super().__init__()
        self.inner = inner
        inner.register_buffer("init_erb", init_erb.clone())
        self.register_buffer("init_band", init_band.clone() * SPEC_SCALE)
        self.register_buffer("delay_samples", torch.tensor([float(delay)]))

    def forward(self, input_frame: Tensor, erb_norm_state: Tensor, band_unit_norm_state: Tensor,
                analysis_mem: Tensor, synthesis_mem: Tensor, rolling_erb_buf: Tensor, rolling_feat_spec_buf: Tensor,
                rolling_c0_buf: Tensor, rolling_spec_buf_x: Tensor, rolling_spec_buf_y: Tensor, enc_hidden: Tensor,
                erb_dec_hidden: Tensor, df_dec_hidden: Tensor):
        o = self.inner(input_frame, erb_norm_state, band_unit_norm_state + self.init_band,
                       analysis_mem, synthesis_mem, rolling_erb_buf, rolling_feat_spec_buf, rolling_c0_buf,
                       rolling_spec_buf_x, rolling_spec_buf_y, enc_hidden, erb_dec_hidden, df_dec_hidden)
        return (o[0], o[1], o[2] - self.init_band, o[3], o[4], o[5], o[6], o[7], o[8], o[9], o[10],
                o[11], o[12], self.delay_samples * 1.0)


def frame_analysis_fp16(self, input_frame: Tensor, analysis_mem: Tensor) -> Tuple[Tensor, Tensor]:
    buf = torch.cat([analysis_mem, input_frame]) * self.window
    return torch.matmul(buf, self.rfft_w).view(-1, 2) * (self.wnorm * self.spec_scale), input_frame


def erb_fp16(self, input_data: Tensor, erb_eps: float = 1e-10) -> Tensor:
    p = torch.sum(input_data ** 2, dim=-1).matmul(self.forward_erb_matrix)      # S^2 x true band power
    return 10.0 * torch.log10(p + erb_eps * self.spec_scale * self.spec_scale) - self.spec_scale_db


def band_mean_norm_erb_fp16(self, xs: Tensor, erb_norm_state: Tensor, alpha: float,
                            denominator: float = 40.0) -> Tuple[Tensor, Tensor]:
    # erb_norm_state is the offset from init_erb; same recursion as torchDF, rewritten on offsets
    d = xs - self.init_erb
    new_off = erb_norm_state + (d - erb_norm_state) * (1 - alpha)
    return (d - new_off) / denominator, new_off


def band_unit_norm_fp16(self, xs: Tensor, band_unit_norm_state: Tensor, alpha: float) -> Tuple[Tensor, Tensor]:
    # xs and the state are S times the true values; the output is divided by sqrt(S) to stay unchanged
    xs_abs = torch.linalg.norm(xs, dim=-1, keepdim=True)
    new_state = xs_abs * (1 - alpha) + band_unit_norm_state * alpha
    return xs / new_state.sqrt() / self.spec_scale_sqrt, new_state


def frame_synthesis_fp16(self, x: Tensor, synthesis_mem: Tensor) -> Tuple[Tensor, Tensor]:
    x = torch.einsum("fi,fij->j", x, self.irfft_matrix) * (self.fft_size / self.spec_scale) * self.window
    x_first, x_second = torch.split(x, [self.frame_size, self.window_size - self.frame_size])
    return x_first + synthesis_mem, x_second.view(self.window_size - self.frame_size)


def frame_analysis(self, input_frame: Tensor, analysis_mem: Tensor) -> Tuple[Tensor, Tensor]:
    """torchDF frame_analysis with the rfft as one matmul by the exact DFT matrix: the ONNX DFT op that torchDF
    exports is converted with a different output rank by OpenVINO 2026.5 (Concat / MatMul shape errors)."""
    buf = torch.cat([analysis_mem, input_frame]) * self.window
    return torch.matmul(buf, self.rfft_w).view(-1, 2) * self.wnorm, input_frame


def stream(model: nn.Module, x: np.ndarray, hop: int, states: list[Tensor]) -> np.ndarray:
    st = [s.clone() for s in states]
    pad = np.concatenate([x, np.zeros(4 * hop + (-len(x)) % hop, np.float32)])
    out = []
    with torch.no_grad():
        for i in range(0, len(pad), hop):
            o = model(torch.from_numpy(pad[i:i + hop]), *st)
            out.append(o[0].numpy())
            st = list(o[1:13])
    return np.concatenate(out)


def snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    return float(10 * np.log10(np.sum(ref ** 2) / max(np.sum((ref - est) ** 2), 1e-20)))


def lag_of(ref: np.ndarray, y: np.ndarray, max_lag: int = 4096) -> int:
    n = len(ref)
    return int(np.argmax([np.dot(ref[: n - L], y[L:n]) for L in range(max_lag)]))


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fp16", action="store_true", help="FP16-safe reformulation (NPU), see module doc")
    ap.add_argument("--out", type=Path, default=None, help="default models/dfn3/dfn3_stream[_fp16].onnx")
    ap.add_argument("--wav", type=Path, default=ROOT / "data/extracted/dns-challenge/V5_dev_testset/Track1_Headset/noisy/"
                    "A122PMN7S5SU33_F_Baby_Regular_HS_Desk_Neighbor_fid27.wav",
                    help="48 kHz check file (channel 0 is used); real noisy speech at a normal level")
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args()
    a.out = a.out or MD / ("dfn3_stream_fp16.onnx" if a.fp16 else "dfn3_stream.onnx")
    torch.set_num_threads(1)

    base = MD / "DeepFilterNet3"
    if not (base / "config.ini").exists():
        with zipfile.ZipFile(MD / "DeepFilterNet3.zip") as z:
            z.extractall(MD)
    sys.path.insert(0, str(MD))
    from df.enhance import enhance, init_df  # noqa: E402
    from torch_df_streaming_minimal import TorchDFMinimalPipeline  # noqa: E402

    pipe = TorchDFMinimalPipeline(model_base_dir=str(base), device="cpu")
    hop, fs = pipe.hop_size, pipe.sample_rate
    inner = pipe.torch_streaming_model.eval()
    n_fft = int(pipe.fft_size)
    rfft = torch.view_as_real(torch.fft.rfft(torch.eye(n_fft, dtype=torch.float64))).reshape(n_fft, -1)
    inner.register_buffer("rfft_w", rfft.to(torch.float32))           # [960, 481 * 2], (re, im) interleaved
    type(inner).frame_analysis = frame_analysis
    init = [s.clone() for s in pipe.states]
    zeros = [torch.zeros_like(s) for s in init]

    x, xfs = sf.read(a.wav, dtype="float32", always_2d=True)
    assert xfs == fs, f"{a.wav}: {xfs} Hz, need {fs}"
    x = np.ascontiguousarray(x[: int(a.seconds * fs), 0])
    # a quiet file is suppressed to ~silence by both implementations and the comparison means nothing
    assert np.sqrt(np.mean(x ** 2)) > 0.01, f"{a.wav}: level too low for the check (RMS < -40 dBFS)"

    # 1) streaming torch (true initial states) against the official offline model
    model, df_state, _ = init_df(model_base_dir=str(base), config_allow_defaults=True)
    with torch.no_grad():
        ref = enhance(model.eval(), df_state, torch.from_numpy(x)[None]).squeeze(0).numpy()
    y = stream(inner, x, hop, init)
    delay = lag_of(ref, y)
    snr_off = snr_db(ref[: len(x) - delay], y[delay: len(x)])
    print(f"streaming vs offline df.enhance: delay {delay} samples ({1000 * delay / fs:.1f} ms), SNR {snr_off:.1f} dB")

    # 2) offset-state wrapper, zero states == true initial states (--fp16: plus the scaled reformulation)
    if a.fp16:
        import types
        f16 = types.new_class("TorchDFFp16", (type(inner),))
        for fn in (frame_analysis_fp16, erb_fp16, frame_synthesis_fp16, band_mean_norm_erb_fp16, band_unit_norm_fp16):
            fn.__name__ = fn.__qualname__ = fn.__name__[:-len("_fp16")]   # TorchScript keys methods by __name__
            setattr(f16, fn.__name__, fn)
        inner.__class__ = f16
        inner.spec_scale = SPEC_SCALE        # float attributes (TorchScript does not read module globals)
        inner.spec_scale_db = 20.0 * math.log10(SPEC_SCALE)
        inner.spec_scale_sqrt = math.sqrt(SPEC_SCALE)
        w = OffsetStatesFp16(inner, init[0], init[1], delay).eval()
    else:
        w = OffsetStates(inner, init[0], init[1], delay).eval()
    yw = stream(w, x, hop, zeros)
    snr_wrap = snr_db(y, yw)
    print(f"offset-state wrapper{' (fp16 reformulation, f32)' if a.fp16 else ''} vs streaming: SNR {snr_wrap:.1f} dB")

    # 3) ONNX export (scripted, as in torchDF) and onnxruntime check
    import onnx
    import onnxruntime as ort
    a.out.parent.mkdir(parents=True, exist_ok=True)
    feats = (torch.zeros(hop), *zeros)
    torch.onnx.export(torch.jit.script(w), feats, str(a.out), input_names=["input_frame", *STATES],
                      output_names=["enhanced_audio_frame", *[f"new_{s}" for s in STATES], "delay"],
                      opset_version=OPSET)
    g = onnx.load(str(a.out))
    # torch folds the constant 'delay' and drops its output name; restore it
    old = g.graph.output[-1].name
    if old != "delay":
        for nd in g.graph.node:
            nd.output[:] = ["delay" if o == old else o for o in nd.output]
        for ini in g.graph.initializer:
            if ini.name == old:
                ini.name = "delay"
        g.graph.output[-1].name = "delay"
        onnx.save(g, str(a.out))
    onnx.checker.check_model(g, full_check=True)
    assert [o.name for o in g.graph.output][-1] == "delay"
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(a.out), so, providers=["CPUExecutionProvider"])
    st = [s.numpy() for s in zeros]
    pad = np.concatenate([x, np.zeros(4 * hop + (-len(x)) % hop, np.float32)])
    yo = []
    for i in range(0, len(pad), hop):
        o = sess.run(None, {"input_frame": pad[i:i + hop], **dict(zip(STATES, st))})
        yo.append(o[0])
        st = o[1:13]
    yo = np.concatenate(yo)
    snr_ort = snr_db(yw, yo)
    print(f"onnxruntime vs torch: SNR {snr_ort:.1f} dB, delay output {float(o[13][0]):.0f}")

    ok = snr_off > 20 and snr_wrap > (60 if a.fp16 else 80) and snr_ort > 60 and delay == hop + 2 * hop
    rep = {"onnx": a.out.name, "sha256": sha256(a.out), "fs": fs, "hop": hop, "delay_samples": delay,
           "fp16_reformulation": a.fp16, "spec_scale": SPEC_SCALE if a.fp16 else 1.0,
           "check_wav": str(a.wav.relative_to(ROOT)) if a.wav.is_relative_to(ROOT) else str(a.wav),
           "check_seconds": a.seconds, "snr_stream_vs_offline_db": snr_off, "snr_wrapper_vs_stream_db": snr_wrap,
           "snr_ort_vs_torch_db": snr_ort, "passed": ok, "torch": torch.__version__, "onnx": onnx.__version__,
           "onnxruntime": ort.__version__, "weights": "DeepFilterNet3.zip sha256 " + sha256(MD / "DeepFilterNet3.zip"),
           "torchdf": "torch_df_streaming_minimal.py sha256 " + sha256(MD / "torch_df_streaming_minimal.py"),
           "license": "MIT OR Apache-2.0 (DeepFilterNet3 code and weights)"}
    a.out.with_suffix(".json").write_text(json.dumps(rep, indent=1) + "\n")
    print(("PASSED" if ok else "FAILED") + f" -> {a.out} ({a.out.stat().st_size / 1e6:.1f} MB), report "
          f"{a.out.with_suffix('.json').name}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
