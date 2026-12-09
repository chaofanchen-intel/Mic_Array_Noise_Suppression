"""Microsoft AEC Challenge real test sets -> AEC-A manifests (single mic, R=1, loopback reference).

Real recordings: mic (1 ch) + loopback ``lpb`` (1 ch), no near-end / echo truth.
  * far-end single talk  -> activity.far_st = whole clip (ERLE valid; official challenge convention)
  * double talk          -> no far_st / near_st / double_talk labels (``unlabelled`` = whole clip);
                            ERLE is N/A, needs AECMOS (not available yet). Included so runs cover DT.
Each subset's files are header-checked (fs, 1 ch, PCM_16) and their SHA-256 compared with the download log
before an item is written. The mic/lpb bulk delay is estimated with GCC-PHAT and recorded (not applied).

License: repo MIT covers code only; audio terms follow upstream sources -> license_class "unknown".

    python -m mapoc.datasets.aec_challenge                       # default subsets / sizes
    python -m mapoc.datasets.aec_challenge --subset test_icassp2022 --fs 16000 --n 8
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from mapoc.audio import read_wav, resample, sha256_file, write_wav
from mapoc.datasets._common import check_header, download_hashes, gcc_phat_delay, write_activity
from mapoc.manifest import Item, data_root, write_manifest

RAW = Path("raw/aec-challenge/audio-only")
LICENSE = ("Microsoft AEC Challenge real test audio; GitHub repo MIT applies to code only, "
           "audio rights per upstream sources (README) - not confirmed")

# manifest key -> (directory, native fs, release label)
SUBSETS = {
    "test_icassp2022": ("test_set_icassp2022", 48000, "AEC Challenge ICASSP 2022 test set"),
    "test_interspeech2021": ("test_set_interspeech2021", 16000, "AEC Challenge Interspeech 2021 test set"),
    "test_icassp2021": ("test_set", 16000, "AEC Challenge ICASSP 2021 test set (clean/noisy)"),
    "blind_icassp2023": ("blind_test_set_icassp2023", 48000, "AEC Challenge ICASSP 2023 blind test set"),
    "blind_icassp2022": ("blind_test_set_icassp2022", 48000, "AEC Challenge ICASSP 2022 blind test set"),
    "blind_interspeech2021": ("blind_test_set_interspeech2021", 16000, "AEC Challenge Interspeech 2021 blind test set"),
}
DEFAULT_BUILDS = [("test_icassp2022", 48000), ("test_icassp2022", 16000), ("test_interspeech2021", 16000),
                  ("test_icassp2021", 16000), ("blind_icassp2023", 48000)]

NAME_RE = re.compile(r"^(?P<guid>.+?)_(?P<scen>farend[-_]singletalk|doubletalk|nearend[-_]singletalk)"
                     r"(?P<move>[-_]with[-_]movement)?_(?P<role>mic_c|mic|lpb|enrl)\.wav$")
SCEN = {"farend_singletalk": "far_st", "doubletalk": "double_talk", "nearend_singletalk": "near_st"}


def scan(subset_dir: Path) -> dict[tuple, dict[str, Path]]:
    """(cond, guid, scenario, movement) -> {'mic': path, 'lpb': path}; cond = parent folder (clean/noisy/...)."""
    clips: dict[tuple, dict[str, Path]] = defaultdict(dict)
    for f in sorted(subset_dir.rglob("*")):
        if f.suffix == ".partial" or not f.is_file():
            continue
        m = NAME_RE.match(f.name)
        if not m:
            continue
        role = "mic" if m["role"] in ("mic", "mic_c") else m["role"]
        scen = SCEN[m["scen"].replace("-", "_")]
        cond = f.parent.name if f.parent.name in ("clean", "noisy") else "real"
        clips[(cond, m["guid"], scen, bool(m["move"]))][role] = f
    return clips


def select(clips: dict, n_per_variant: int, seed: int) -> list[tuple]:
    """n clips per (scenario, movement) variant among far_st / double_talk clips that have mic + lpb."""
    rng = np.random.default_rng(seed)
    by_var = defaultdict(list)
    for k, v in clips.items():
        if k[2] in ("far_st", "double_talk") and "mic" in v and "lpb" in v:
            by_var[(k[2], k[3])].append(k)
    out = []
    for var in sorted(by_var):
        ks = sorted(by_var[var])
        idx = sorted(rng.choice(len(ks), min(n_per_variant, len(ks)), replace=False))
        out += [ks[i] for i in idx]
    return out


def _band_db(x: np.ndarray, fs: int, f_lo: float = 8000.0) -> float | None:
    """Energy above f_lo relative to total (dB); None when fs/2 <= f_lo."""
    if fs / 2 <= f_lo:
        return None
    X = np.abs(np.fft.rfft(x.astype(np.float64))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / fs)
    return float(10 * np.log10(X[f >= f_lo].sum() / (X.sum() + 1e-20) + 1e-20))


def build(subset: str, runner_fs: int, n_per_variant: int = 8, seed: int = 2026, name: str | None = None) -> Path:
    sdir, native_fs, release = SUBSETS[subset]
    root = data_root()
    name = name or f"aecc_{subset}_{runner_fs // 1000}k"
    out_dir = root / "derived" / name
    hashes = download_hashes("aec-test.status.jsonl")
    clips = scan(root / RAW / sdir)
    sel = select(clips, n_per_variant, seed)
    items, delays = [], []
    for key in sel:
        cond, guid, scen, move = key
        files = clips[key]
        raw_sha = {}
        for role in ("mic", "lpb"):
            check_header(files[role], fs=native_fs, channels=1, subtypes=("PCM_16",))
            rel = "datasets/" + str(files[role].relative_to(root / RAW))
            h = sha256_file(files[role])
            if rel in hashes and hashes[rel] != h:
                raise ValueError(f"{files[role]}: sha256 mismatch vs download log")
            raw_sha[role] = "verified" if rel in hashes else "not_in_log"
        mic, _ = read_wav(files["mic"])
        lpb, _ = read_wav(files["lpb"])
        len_diff = int(lpb.shape[-1] - mic.shape[-1])
        n0 = mic.shape[-1]
        lpb = np.pad(lpb, ((0, 0), (0, max(0, n0 - lpb.shape[-1]))))[:, :n0]   # align to mic length (start-aligned)
        # bulk delay mic vs loopback, estimated at 16 kHz (search -50 ms .. +1 s)
        m16, r16 = resample(mic, native_fs, 16000)[0], resample(lpb, native_fs, 16000)[0]
        d, conf = gcc_phat_delay(r16, m16, max_lag=16000, min_lag=-800) if np.any(r16) else (None, 0.0)
        hb = _band_db(mic[0], native_fs), _band_db(lpb[0], native_fs)
        resampler = "none"
        if runner_fs != native_fs:
            mic, lpb = resample(mic, native_fs, runner_fs), resample(lpb, native_fs, runner_fs)
            resampler = "soxr_vhq"
        n = mic.shape[-1]
        lpb = lpb[:, :n]
        item_id = f"{cond}_{scen}{'_move' if move else ''}_{guid}"
        idir = out_dir / item_id
        sub = "PCM_16" if resampler == "none" else "FLOAT"
        write_wav(idir / "mic.wav", mic, runner_fs, subtype=sub)
        write_wav(idir / "render_ref.wav", lpb, runner_fs, subtype=sub)
        if scen == "far_st":
            write_activity(idir / "activity.json", n, far_st=[[0, n]])
        else:
            write_activity(idir / "activity.json", n, unlabelled=[[0, n]])
        refs = {"render_ref": str((idir / "render_ref.wav").relative_to(root)),
                "activity": str((idir / "activity.json").relative_to(root))}
        mic_rel = str((idir / "mic.wav").relative_to(root))
        if d is not None:
            delays.append(d / 16.0)
        items.append(Item(
            dataset="aec_challenge", release=release, split=sdir, item_id=item_id, license=LICENSE,
            real_or_sim="real", license_class="unknown", mic=mic_rel, native_fs=native_fs, runner_fs=runner_fs,
            resampler=resampler, array_id="aecc_single_mic", num_mics=1, channel_ids=[0], mic_xyz_m=None,
            sync="approximate", num_refs=1, references=refs, ref_mic=0,
            conditions={
                "scenario": scen, "echo_path_change": move, "noise_condition": cond,
                "erle_valid": scen == "far_st", "has_near_truth": False,
                "activity_source": "whole clip far_st (far-end single-talk recording)" if scen == "far_st"
                else "none (real double talk: no near-end truth; ERLE N/A, AECMOS needed)",
                "est_bulk_delay_ms": None if d is None else d / 16.0, "est_bulk_delay_conf": round(conf, 1),
                "lpb_minus_mic_len_samples": len_diff,
                "mic_energy_above_8k_db": hb[0], "lpb_energy_above_8k_db": hb[1],
                "raw_sha256": raw_sha, "num_sources": 1, "moving_source": move,
            },
            group={"session": guid, "room": guid},
            sha256={"mic": sha256_file(idir / "mic.wav"), "render_ref": sha256_file(idir / "render_ref.wav")},
            download_date=dt.date.today().isoformat(), seed=seed,
            render_ref_source="dataset_loopback",
        ))
    mpath = root / "manifests" / f"{name}.jsonl"
    n = write_manifest(items, mpath)
    dl = np.array(delays)
    print(f"[mapoc] {name}: {n} items -> {mpath}; bulk delay ms: "
          f"min {dl.min():.1f} median {np.median(dl):.1f} max {dl.max():.1f}" if len(dl) else "")
    return mpath


def main(argv=None):
    ap = argparse.ArgumentParser("mapoc.datasets.aec_challenge")
    ap.add_argument("--subset", choices=sorted(SUBSETS), help="default: " + ", ".join(f"{s}@{f}" for s, f in DEFAULT_BUILDS))
    ap.add_argument("--fs", type=int, help="runner fs (default: native)")
    ap.add_argument("--n", type=int, default=8, help="clips per variant (far_st, far_st+move, dt, dt+move)")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    builds = [(a.subset, a.fs or SUBSETS[a.subset][1])] if a.subset else DEFAULT_BUILDS
    for s, fs in builds:
        build(s, fs, a.n, a.seed)


if __name__ == "__main__":
    main()
