"""DNSMOS P.835 (SIG / BAK / OVRL), non-intrusive: no clean reference needed -> usable on real recordings.

Model: Microsoft DNS-Challenge `DNSMOS/DNSMOS/sig_bak_ovr.onnx` (vendored in eval/3rdparty/dnsmos, CC BY 4.0,
see LICENSE there). Scoring follows the official `dnsmos_local.py` exactly for the primary model: 16 kHz input,
9.01 s windows with 1 s hop (short clips are tiled), raw scores mapped by the non-personalised calibration
polynomials, averaged over windows. The P.808 head of the reference script (needs librosa) is not computed.
DNSMOS was trained on 16 kHz single-channel speech; it is a proxy for listening tests, not ground truth.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parent / "3rdparty" / "dnsmos" / "sig_bak_ovr.onnx"
FS = 16000
INPUT_LENGTH = 9.01
_P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
_P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1          # runs inside per-item worker processes
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL), so, providers=["CPUExecutionProvider"])


def dnsmos(x: np.ndarray, fs: int) -> dict:
    """x: 1-D signal at fs -> {'dnsmos_sig', 'dnsmos_bak', 'dnsmos_ovrl'}."""
    x = np.asarray(x, np.float64)
    if fs != FS:
        import soxr
        x = soxr.resample(x, fs, FS, quality="VHQ")
    n = int(INPUT_LENGTH * FS)
    while len(x) < n:
        x = np.append(x, x)
    hops = int(np.floor(len(x) / FS) - INPUT_LENGTH) + 1
    sess = _session()
    s, b, o = [], [], []
    for i in range(hops):
        seg = x[i * FS: i * FS + n]
        if len(seg) < n:
            continue
        sig, bak, ovr = sess.run(None, {"input_1": seg.astype(np.float32)[None, :]})[0][0]
        s.append(_P_SIG(sig)); b.append(_P_BAK(bak)); o.append(_P_OVR(ovr))
    return {"dnsmos_sig": float(np.mean(s)), "dnsmos_bak": float(np.mean(b)), "dnsmos_ovrl": float(np.mean(o))}
