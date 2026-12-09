"""SMARD (Single- and Multichannel Audio Recordings Database, AAU, Nielsen et al. 2014) -> AEC-B manifests.

Room B5-108 (7.34 x 8.09 x 2.87 m). Each configuration XYZW.zip holds 48 kHz / 24-bit mono FLACs
``<signal>_ch<k>_<label>.flac`` for 21 inputs: UCA A (ch1-6), loudspeaker loopback (ch8), UCA B (ch9-14),
dummy (unconnected input, ch16), ULA C (ch17-23). Config digit X = loudspeaker type (0 B&K OmniPower 4296,
1 B&K OmniSource 4295, 2 directional), Y = loudspeaker position; W = array placement: in W=1 configs
UCA A (r = 4 cm) is horizontal, in W=0 configs UCA B (r = 6 cm) is horizontal.

AEC-B uses the horizontal 6-mic UCA A of the W=1 configs (array fixed at room (5.385, 3.000, 1.059) m):
  mic        = UCA_1A..UCA_6A (ch1..ch6)                         6 ch
  render_ref = ch8, the electrical loudspeaker feed recorded by the same interface (noise floor -101 dBFS,
               same as the unconnected input) -> sample-synchronous loopback, R = 1
  activity   = far_st where the loopback, delayed by the estimated bulk delay, is within 40 dB of its peak
               (20 ms frames, 100 ms hangover); no near-end talker exists (far-end only)
Speech excitations (anechoic TSP sentences CA02_03, FA03_09, MD24_04 and EBU SQAM 50 male English) are used.

Array frame: origin = UCA A centroid, +x = towards UCA_1A (room +y), +y = room -x, +z = up (right-handed;
UCA has no physical front). Channel order and handedness are checked per item by GCC-PHAT TDOAs of the
loudspeaker against the geometry (``conditions.tdoa_rms_err_samples``).

License: not declared on the SMARD site -> license_class "unknown".

    python -m mapoc.datasets.smard            # extract + build smard_uca_sub6_48k and smard_uca_sub6_16k
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from mapoc.audio import read_wav, resample, sha256_file, write_wav
from mapoc.datasets._common import check_header, download_hashes, frame_activity, gcc_phat_delay, safe_extract, \
    write_activity
from mapoc.geometry import ArrayGeometry, C_SOUND
from mapoc.manifest import Item, data_root, write_manifest

REPO = Path(__file__).resolve().parents[3]
RAW = Path("raw/smard")
EXTRACTED = Path("extracted/smard")
ARRAY_ID = "smard_uca_sub6"
CONFIGS = ["0021", "0121", "1021", "1121", "2021", "2121"]          # W=1: UCA A horizontal
SPEECH = ["CA02_03", "FA03_09", "MD24_04", "50_male_speech_english"]
MIC_CH, REF_CH = [1, 2, 3, 4, 5, 6], 8
LICENSE = "SMARD (Aalborg University); no license stated on the official site - rights not confirmed"
LS_NAMES = {"0": "B&K OmniPower 4296 (omni)", "1": "B&K OmniSource 4295 (omni)", "2": "directional loudspeaker"}
# rotation room -> array frame: array x = room y, array y = -room x
ROT = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def parse_setup(text: str) -> dict:
    pos = {m.group(1): (int(m.group(2)), np.array([float(m.group(i)) for i in (3, 4, 5)]))
           for m in re.finditer(r"(\S+) Ch\. (\d+) \(([\d.]+) m, ([\d.]+) m, ([\d.]+) m\)", text)}
    room = [float(re.search(rf"- {k}: ([\d.]+) m", text).group(1)) for k in ("width", "length", "height")]
    ls = [(k, v) for k, v in pos.items() if v[0] == REF_CH]
    return {
        "pos": pos, "room_dim_m": room, "loudspeaker": ls[0][0], "ls_room": ls[0][1][1],
        "temperature_c": float(re.search(r"temperature: ([\d.]+)", text).group(1)),
        "fs": int(re.search(r"Sample rate: (\d+)", text).group(1)),
        "spl_on_db": float(re.search(r"SPL w\. source on: ([\d.]+)", text).group(1)),
        "date": re.search(r"Date and time: (.*)", text).group(1).strip(),
        "inputs": re.findall(r"^(artificial|music|speech)/(\S+)$", text, re.M),
    }


def uca_room_xyz(setup: dict) -> np.ndarray:
    P = []
    for i, ch in enumerate(MIC_CH, 1):
        c, xyz = setup["pos"][f"UCA_{i}A"]
        assert c == ch, f"UCA_{i}A is ch{c}, expected ch{ch}"
        P.append(xyz)
    return np.array(P)


def array_frame(setup: dict) -> tuple[np.ndarray, np.ndarray]:
    """(mic xyz in the array frame [6,3], room centroid)."""
    P = uca_room_xyz(setup)
    if np.ptp(P[:, 2]) > 1e-3:
        raise ValueError("UCA A is not horizontal in this configuration (use a W=1 config)")
    c = P.mean(0)
    return (P - c) @ ROT.T, c


def extract(configs=CONFIGS, signals=SPEECH, verify_zip: bool = True) -> Path:
    root = data_root()
    hashes = download_hashes("w1-audio-followup.status.jsonl")
    out = root / EXTRACTED
    for cfg in configs:
        zpath = root / RAW / f"{cfg}.zip"
        cdir = out / cfg
        stamp = cdir / ".zip_sha256"
        if verify_zip and not (stamp.exists() and stamp.read_text().strip() == hashes.get(zpath.name)):
            h = sha256_file(zpath)
            if zpath.name in hashes and hashes[zpath.name] != h:
                raise ValueError(f"{zpath}: sha256 mismatch vs download log")
            cdir.mkdir(parents=True, exist_ok=True)
            stamp.write_text(h)
        with zipfile.ZipFile(zpath) as z:
            for n in z.namelist():
                b = n.rsplit("/", 1)[-1]
                m = re.match(r"(.+)_ch(\d+)_\S+\.flac$", b)
                if b in ("setup.txt", "setup.png") or (m and m.group(1) in signals
                                                     and int(m.group(2)) in MIC_CH + [REF_CH]):
                    safe_extract(z, n, cdir)
    return out


def _files(cdir: Path, signal: str) -> dict[int, Path]:
    out = {}
    for f in cdir.glob(f"{signal}_ch*_*.flac"):
        m = re.match(rf"{re.escape(signal)}_ch(\d+)_", f.name)
        if m:
            out[int(m.group(1))] = f
    return out


def _tdoa_check(mic: np.ndarray, ref: np.ndarray, xyz_room: np.ndarray, ls: np.ndarray, c: float, fs: int):
    """Per-mic delay vs loopback (1/16-sample resolution) compared with the geometric path lengths."""
    U, est = 16, []
    nfft = 1 << int(np.ceil(np.log2(2 * len(ref))))
    R = np.conj(np.fft.rfft(ref, nfft))
    for m in mic:
        X = np.fft.rfft(m, nfft) * R
        cc = np.fft.irfft(X / (np.abs(X) + 1e-12), nfft * U)
        est.append(np.argmax(np.abs(cc[: fs * U])) / U)
    est = np.array(est)
    geo = np.linalg.norm(xyz_room - ls, axis=1) / c * fs
    err = (est - est.mean()) - (geo - geo.mean())
    return est, geo, float(np.sqrt(np.mean(err ** 2)))


def build(runner_fs: int = 48000, configs=CONFIGS, signals=SPEECH, name: str | None = None) -> Path:
    root = data_root()
    geom = ArrayGeometry.load(REPO / "configs" / "arrays" / f"{ARRAY_ID}.yaml")
    name = name or f"{ARRAY_ID}_{runner_fs // 1000}k"
    out_dir = root / "derived" / name
    items = []
    for cfg in configs:
        cdir = root / EXTRACTED / cfg
        setup = parse_setup((cdir / "setup.txt").read_text())
        native_fs = setup["fs"]
        xyz, cen = array_frame(setup)
        if np.abs(xyz - geom.mic_xyz_m).max() > 1e-3:
            raise ValueError(f"{cfg}: UCA A geometry differs from configs/arrays/{ARRAY_ID}.yaml")
        c = 331.3 + 0.606 * setup["temperature_c"]
        ls_arr = ROT @ (setup["ls_room"] - cen)
        dist = float(np.linalg.norm(ls_arr))
        for sig in signals:
            fl = _files(cdir, sig)
            missing = [ch for ch in MIC_CH + [REF_CH] if ch not in fl]
            if missing:
                raise FileNotFoundError(f"{cfg}/{sig}: channels {missing} not extracted")
            infos = [check_header(fl[ch], fs=native_fs, channels=1, subtypes=("PCM_24",)) for ch in MIC_CH + [REF_CH]]
            if len({i.frames for i in infos}) != 1:
                raise ValueError(f"{cfg}/{sig}: channel lengths differ")
            mic = np.concatenate([read_wav(fl[ch])[0] for ch in MIC_CH])
            ref = read_wav(fl[REF_CH])[0]
            # bulk delay loopback -> mics (mean over mics) and geometry cross-check
            est, geo, tdoa_err = _tdoa_check(mic.astype(np.float64), ref[0].astype(np.float64),
                                             uca_room_xyz(setup), setup["ls_room"], c, native_fs)
            d0, conf = gcc_phat_delay(ref[0], mic[0], max_lag=native_fs // 4)
            bulk = float(est.mean())
            resampler = "none"
            if runner_fs != native_fs:
                mic, ref = resample(mic, native_fs, runner_fs), resample(ref, native_fs, runner_fs)
                resampler = "soxr_vhq"
            n = min(mic.shape[-1], ref.shape[-1])
            mic, ref = mic[:, :n], ref[:, :n]
            dl = int(round(bulk * runner_fs / native_fs))
            far = frame_activity(np.concatenate([np.zeros(dl, np.float32), ref[0]])[:n], runner_fs,
                                 rel_db=-40.0, hangover_s=0.1)
            item_id = f"{cfg}_{sig}"
            idir = out_dir / item_id
            sub = "PCM_24" if resampler == "none" else "FLOAT"
            write_wav(idir / "mic.wav", mic, runner_fs, subtype=sub)
            write_wav(idir / "render_ref.wav", ref, runner_fs, subtype=sub)
            write_activity(idir / "activity.json", n, far_st=far)
            refs = {"render_ref": str((idir / "render_ref.wav").relative_to(root)),
                    "activity": str((idir / "activity.json").relative_to(root))}
            items.append(Item(
                dataset="smard", release=f"SMARD config {cfg} ({setup['date']})", split="all", item_id=item_id,
                license=LICENSE, real_or_sim="real", license_class="unknown",
                mic=str((idir / "mic.wav").relative_to(root)), native_fs=native_fs, runner_fs=runner_fs,
                resampler=resampler, array_id=geom.id, num_mics=geom.num_mics, channel_ids=list(MIC_CH),
                mic_xyz_m=geom.mic_xyz_m.tolist(), aperture_m=geom.aperture_m, sync="sample_synchronous",
                num_refs=1, references=refs, ref_mic=0,
                conditions={
                    "scenario": "far_st", "excitation": sig, "excitation_kind": "speech",
                    "loudspeaker": setup["loudspeaker"], "loudspeaker_type": LS_NAMES[cfg[0]],
                    "loudspeaker_az_deg": float(np.degrees(np.arctan2(ls_arr[1], ls_arr[0]))),
                    "loudspeaker_el_deg": float(np.degrees(np.arcsin(ls_arr[2] / dist))),
                    "loudspeaker_dist_m": dist,
                    "est_bulk_delay_samples_native": bulk, "est_bulk_delay_ms": bulk / native_fs * 1e3,
                    "acoustic_delay_ms": float(geo.mean() / native_fs * 1e3),
                    "excess_delay_ms": float((bulk - geo.mean()) / native_fs * 1e3),
                    "est_bulk_delay_conf": round(conf, 1), "tdoa_rms_err_samples": round(tdoa_err, 3),
                    "activity_source": "loopback delayed by est. bulk delay, -40 dB rel. peak, 20 ms frames, 100 ms hangover",
                    "room": "B5-108", "room_dim_m": setup["room_dim_m"], "temperature_c": setup["temperature_c"],
                    "spl_on_db": setup["spl_on_db"], "has_near_truth": False, "erle_valid": True,
                    "num_sources": 1, "moving_source": False, "ambiguity": geom.ambiguity,
                },
                group={"room": "B5-108", "config": cfg, "loudspeaker": cfg[0] + cfg[1]},
                sha256={"mic": sha256_file(idir / "mic.wav"), "render_ref": sha256_file(idir / "render_ref.wav")},
                download_date=dt.date.today().isoformat(), render_ref_source="dataset_loopback",
            ))
            print(f"  {item_id}: bulk {bulk:.1f} smp ({bulk / native_fs * 1e3:.2f} ms), "
                  f"excess {(bulk - geo.mean()) / native_fs * 1e3:+.2f} ms, tdoa rms err {tdoa_err:.2f} smp")
    mpath = root / "manifests" / f"{name}.jsonl"
    n = write_manifest(items, mpath)
    (out_dir / "build.json").write_text(json.dumps({"configs": list(configs), "signals": list(signals)}))
    print(f"[mapoc] {name}: {n} items -> {mpath}")
    return mpath


def main(argv=None):
    ap = argparse.ArgumentParser("mapoc.datasets.smard")
    ap.add_argument("--fs", type=int, nargs="*", default=[48000, 16000])
    ap.add_argument("--configs", nargs="*", default=CONFIGS)
    ap.add_argument("--signals", nargs="*", default=SPEECH)
    ap.add_argument("--no-verify-zip", action="store_true")
    a = ap.parse_args(argv)
    extract(a.configs, a.signals, verify_zip=not a.no_verify_zip)
    for fs in a.fs:
        build(fs, a.configs, a.signals)


if __name__ == "__main__":
    main()
