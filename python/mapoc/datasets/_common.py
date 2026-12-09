"""Shared helpers for real-data adapters (header checks, download-log hashes, delay estimation, safe unzip)."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf

from mapoc.manifest import data_root


def check_header(path: Path, fs: int | None = None, channels: int | None = None,
                 subtypes: tuple[str, ...] | None = None) -> sf._SoundFileInfo:
    """Verify an audio header before anything goes into a manifest (architecture §2.1)."""
    if str(path).endswith(".partial"):
        raise ValueError(f"refusing to read partial download {path}")
    i = sf.info(str(path))
    errs = []
    if fs is not None and i.samplerate != fs:
        errs.append(f"fs={i.samplerate} != {fs}")
    if channels is not None and i.channels != channels:
        errs.append(f"channels={i.channels} != {channels}")
    if subtypes is not None and i.subtype not in subtypes:
        errs.append(f"subtype={i.subtype} not in {subtypes}")
    if errs:
        raise ValueError(f"{path}: " + "; ".join(errs))
    return i


def download_hashes(*status_logs: str) -> dict[str, str]:
    """path/file -> sha256 from data/downloads/*.status.jsonl (status == complete)."""
    out = {}
    for name in status_logs:
        p = data_root() / "downloads" / name
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "complete" and r.get("sha256"):
                out[r.get("path") or r.get("file")] = r["sha256"]
    return out


def gcc_phat_delay(ref: np.ndarray, mic: np.ndarray, max_lag: int, min_lag: int = 0) -> tuple[int, float]:
    """Lag (samples) by which ``mic`` lags ``ref``, searched in [min_lag, max_lag]; and a peak-to-median
    confidence (>~10: clear single bulk delay)."""
    n = len(ref) + len(mic)
    nfft = 1 << int(np.ceil(np.log2(n)))
    X = np.fft.rfft(mic, nfft) * np.conj(np.fft.rfft(ref, nfft))
    cc = np.fft.irfft(X / (np.abs(X) + 1e-12), nfft)
    lags = np.arange(min_lag, max_lag + 1)
    v = np.abs(cc[lags % nfft])
    k = int(np.argmax(v))
    return int(lags[k]), float(v[k] / (np.median(v) + 1e-12))


def frame_activity(x: np.ndarray, fs: int, rel_db: float = -40.0, win_s: float = 0.02,
                   hangover_s: float = 0.0, tail: bool | None = None) -> np.ndarray:
    """Sample mask: 20 ms frames whose power is within ``rel_db`` of the loudest frame, with hangover.
    The incomplete last frame takes ``tail`` (None: the state of the last full frame)."""
    win = int(win_s * fs)
    nf = len(x) // win
    p = (np.asarray(x[: nf * win], np.float64).reshape(nf, win) ** 2).mean(1)
    act = p > p.max() * 10 ** (rel_db / 10)
    h = int(round(hangover_s / win_s))
    if h:
        a = act.copy()
        for k in range(1, h + 1):
            a[k:] |= act[:-k]
        act = a
    m = np.repeat(act, win)
    if tail is None:
        tail = bool(act[-1]) if nf else False
    return np.pad(m, (0, len(x) - len(m)), constant_values=tail)


def runs(mask: np.ndarray) -> list[list[int]]:
    """Boolean mask -> [[start, end), ...] sample intervals (compact JSON)."""
    d = np.diff(np.concatenate([[0], np.asarray(mask, np.int8), [0]]))
    return np.stack([np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]], 1).tolist()


def write_activity(path: Path, n: int, **masks: np.ndarray | list) -> None:
    """activity.json in the evaluator format; far_st / near_st / double_talk are always present."""
    out = {k: [] for k in ("far_st", "near_st", "double_talk")}
    for k, v in masks.items():
        out[k] = v if isinstance(v, list) else runs(v)
    out["num_samples"] = int(n)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))


def safe_member_path(name: str) -> PurePosixPath:
    """Archive member path, refused if absolute or containing '..' (zip, rar, tar)."""
    pp = PurePosixPath(name)
    if pp.is_absolute() or ".." in pp.parts:
        raise ValueError(f"unsafe archive member path {name!r}")
    return pp


def safe_extract(zf: zipfile.ZipFile, member: str, dest_dir: Path, flat: bool = True) -> Path:
    """Extract one member without trusting its path (no absolute paths / '..'; never executes anything);
    skipped when a file of the same size is already there."""
    pp = safe_member_path(member)
    out = dest_dir / (pp.name if flat else pp)
    info = zf.getinfo(member)
    if out.exists() and out.stat().st_size == info.file_size:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with zf.open(member) as src, open(tmp, "wb") as dst:        # zipfile checks the CRC on read
        while b := src.read(1 << 20):
            dst.write(b)
    tmp.rename(out)
    return out
