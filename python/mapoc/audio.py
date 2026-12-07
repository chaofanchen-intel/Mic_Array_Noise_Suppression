"""Audio I/O helpers. Internal layout everywhere is planar float32: ``x[channels, samples]``."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf


def read_wav(path: str | Path, channels: list[int] | None = None) -> tuple[np.ndarray, int]:
    x, fs = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.T  # [C, N]
    if channels is not None:
        x = x[channels]
    return np.ascontiguousarray(x), fs


def write_wav(path: str | Path, x: np.ndarray, fs: int, subtype: str = "FLOAT") -> None:
    x = np.atleast_2d(np.asarray(x, dtype=np.float32))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x.T, fs, subtype=subtype)


def resample(x: np.ndarray, fs_in: int, fs_out: int, quality: str = "VHQ") -> np.ndarray:
    """Resample planar audio with soxr (record as resampler='soxr_vhq')."""
    if fs_in == fs_out:
        return x
    import soxr

    x = np.atleast_2d(x)
    y = soxr.resample(x.T, fs_in, fs_out, quality=quality)
    return np.ascontiguousarray(np.atleast_2d(y.T).astype(np.float32))


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def align_length(*xs: np.ndarray) -> list[np.ndarray]:
    n = min(x.shape[-1] for x in xs)
    return [x[..., :n] for x in xs]
