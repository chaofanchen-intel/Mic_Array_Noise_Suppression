"""C++ kernel vs Python twin (same algorithm, float32 vs float64): outputs must agree closely."""
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mapoc.audio import read_wav, write_wav
from mapoc.eval import metrics as M
from mapoc.proto.aec import PbfdafAec

EXE = Path(__file__).resolve().parents[2] / "build" / "mapoc_run"


@pytest.mark.skipif(not EXE.exists(), reason="C++ not built")
def test_pbfdaf_cpp_matches_python(tmp_path):
    fs, n, M_ = 16000, 16000 * 4, 3
    rng = np.random.default_rng(0)
    ref = (0.1 * rng.standard_normal(n)).astype(np.float32)[None]
    h = rng.standard_normal((M_, 400)) * np.exp(-np.arange(400) / 80)
    mic = np.stack([np.convolve(ref[0], hm)[:n] for hm in h]).astype(np.float32)
    mic += 1e-3 * rng.standard_normal(mic.shape).astype(np.float32)
    write_wav(tmp_path / "mic.wav", mic, fs)
    write_wav(tmp_path / "ref.wav", ref, fs)
    (tmp_path / "fl.tsv").write_text(f"x\t{tmp_path/'mic.wav'}\t{tmp_path/'ref.wav'}\t{tmp_path/'out'}\n")
    subprocess.run([str(EXE), "--task", "aec", "--type", "pbfdaf", "--filelist", str(tmp_path / "fl.tsv"),
                    "--hop-ms", "10", "--params", "filter_ms=100,mu=0.6,delta=0.3"], check=True)
    y_cpp, _ = read_wav(tmp_path / "out" / "out.wav")
    y_py = PbfdafAec(fs, 160, M_, 1, filter_ms=100, mu=0.6, delta=0.3).process(mic, ref)
    assert y_cpp.shape == y_py.shape
    e_cpp, e_py = M.erle(mic[:, fs:], y_cpp[:, fs:]), M.erle(mic[:, fs:], y_py[:, fs:])
    assert np.all(e_py > 30)
    assert np.allclose(e_cpp, e_py, atol=1.0), (e_cpp, e_py)
    # first second (before float32 round-off accumulates): near sample-identical
    d = np.abs(y_cpp[:, :fs] - y_py[:, :fs]).max() / np.abs(mic).max()
    assert d < 1e-3, d
    assert (tmp_path / "out" / "perf.csv").exists()
