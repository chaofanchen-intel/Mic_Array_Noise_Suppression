"""RealMAN test-set adapter (CC BY 4.0 -> commercial_ok).

Source: HF mirror of AISHELL/RealMAN (``data/raw/realman-test-*``). Conventions verified against the
official repo (external/RealMAN, see docs/datasets/realman.md):

* Each utterance is stored as 32 single-channel FLACs ``<name>_CH<k>.flac`` (48 kHz). Channel geometry is
  ``audiowu_high_array_geometry()`` in external/RealMAN/baselines/SSL/utils_.py: CH0 = array centre,
  CH1-8 / CH9-16 / CH17-24 = 8-mic rings of radius 3 / 6 / 9 cm with mic k at angle 45*(k-1) deg CCW from +x,
  CH25-27 on the x axis, CH28-31 vertical.
* ``dp_speech`` = direct-path target at CH0 ("0-channel direct path speech", README).
* Labels: ``angle(deg)`` is the azimuth in [0, 360) in the geometry frame above; moving-source labels are a
  comma list at 10 Hz (label k covers [k*0.1, (k+1)*0.1) s of the file, as in the official SSL loader).
  ``ele`` (deg) and ``distance`` (m) use -10000 for "not annotated".

Stages (all idempotent)::

    python -m mapoc.datasets.realman extract            # selective RAR extraction -> data/extracted/realman/
    python -m mapoc.datasets.realman build --fs 48000   # -> manifests/realman_test_sub6_48k.jsonl
    python -m mapoc.datasets.realman build --fs 16000   # -> manifests/realman_test_sub6_16k.jsonl (soxr VHQ)
    python -m mapoc.datasets.realman verify             # alignment + SRP-PHAT DoA sanity check
    python -m mapoc.datasets.realman all                # extract + build 48k/16k + verify
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf

from mapoc.audio import resample, sha256_file, write_wav
from mapoc.datasets._common import check_header, safe_member_path
from mapoc.geometry import ArrayGeometry
from mapoc.manifest import Item, data_root, write_manifest

REPO = Path(__file__).resolve().parents[3]
FS_NATIVE = 48000
LABEL_RATE_HZ = 10
MISSING = -10000.0
REF_CHANNEL = 0                        # dp_speech corresponds to CH0 (array centre)

# default selection (seeded, deterministic): static utterances per scene and a small moving subset
STATIC_SCENES = ["OfficeRoom2", "Cafeteria1", "LivingRoom4", "Classroom3", "UndergroundParking2", "BasketballCourt1"]
N_STATIC_PER_SCENE = 50
MOVING_SCENES = ["OfficeRoom2", "Cafeteria1", "LivingRoom4", "Classroom3", "BadmintonCourt2"]
N_MOVING_PER_SCENE = 10
SEED = 358

RELEASE = "RealMAN 2024.10.12 test (HF AISHELL/RealMAN mirror)"
LICENSE = "CC BY 4.0 (RealMAN, Audio-WestlakeU & AISHELL; attribution required)"


# ------------------------------------------------------------------ geometry

def label_to_frame_az(angle_deg: float) -> float:
    """RealMAN 'angle(deg)' -> project azimuth (CCW from +x, (-180, 180]). Verified by SRP-PHAT (see verify())."""
    a = (float(angle_deg) + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def load_array(array_id: str) -> ArrayGeometry:
    return ArrayGeometry.load(REPO / "configs" / "arrays" / f"{array_id}.yaml")


# ------------------------------------------------------------------ paths / labels

def ext_root() -> Path:
    return data_root() / "extracted" / "realman" / "test"


def raw(kind: str) -> Path:
    return data_root() / "raw" / f"realman-test-{kind}"


def read_labels() -> dict[str, dict]:
    """key = '<Scene>/<static|moving>/<spk>/<name>' (no extension)."""
    out = {}
    for kind in ("static", "moving"):
        with open(raw("labels") / f"test_{kind}_source_location.csv", newline="") as f:
            for r in csv.DictReader(f):
                p = PurePosixPath(r["filename"])            # test/ma_noisy_speech/<Scene>/<kind>/<spk>/<name>.flac
                scene, k, spk = p.parts[2], p.parts[3], p.parts[4]
                assert k == kind, r["filename"]
                key = f"{scene}/{kind}/{spk}/{p.stem}"
                parse = (lambda s: [float(v) for v in s.split(",")]) if kind == "moving" else float
                out[key] = {"scene": scene, "kind": kind, "speaker": spk, "name": p.stem,
                            "az": parse(r["angle(°)"]), "dist": parse(r["distance"]), "ele": parse(r["ele"]),
                            "real_st": int(r["real_st"]), "real_ed": int(r["real_ed"])}
    return out


def select(labels: dict[str, dict]) -> list[str]:
    rng = np.random.default_rng(SEED)
    sel = []
    for kind, scenes, n in (("static", STATIC_SCENES, N_STATIC_PER_SCENE), ("moving", MOVING_SCENES, N_MOVING_PER_SCENE)):
        for sc in scenes:
            keys = sorted(k for k, v in labels.items() if v["scene"] == sc and v["kind"] == kind)
            if kind == "static":         # skip utterances without full position annotation
                keys = [k for k in keys if labels[k]["ele"] != MISSING and labels[k]["dist"] != MISSING]
            idx = rng.choice(len(keys), min(n, len(keys)), replace=False)
            sel += [keys[i] for i in sorted(idx)]
    return sel


# ------------------------------------------------------------------ extraction

def _extract_members(archive: Path, wanted: set[str], dst: Path) -> int:
    """Stream ``archive`` (RAR5 via libarchive) and write only ``wanted`` members under ``dst``."""
    import libarchive

    if archive.name.endswith(".partial") or not archive.is_file():
        raise FileNotFoundError(archive)
    todo = {w for w in wanted if not (dst / w).exists()}
    if not todo:
        return 0
    n = 0
    with libarchive.file_reader(str(archive)) as a:
        for e in a:
            if e.pathname not in todo:
                continue
            out = dst / safe_member_path(e.pathname)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(out.suffix + ".tmp")
            with open(tmp, "wb") as f:
                for blk in e.get_blocks():
                    f.write(blk)
            tmp.rename(out)
            todo.discard(e.pathname)
            n += 1
            if not todo:
                break
    if todo:
        raise RuntimeError(f"{archive.name}: {len(todo)} members not found, e.g. {sorted(todo)[:3]}")
    return n


def extract(channels: list[int] | None = None) -> None:
    """Extract the selected utterances. By default all 32 channels (so other sub-arrays are cheap)."""
    labels = read_labels()
    sel = select(labels)
    chans = list(range(32)) if channels is None else channels
    by_scene = defaultdict(list)
    for k in sel:
        by_scene[labels[k]["scene"]].append(k)
    root = ext_root()
    tot = 0
    for sc, keys in sorted(by_scene.items()):
        n1 = _extract_members(raw("ma-noisy-speech") / f"{sc}.rar", {f"{k}_CH{c}.flac" for k in keys for c in chans},
                              root / "ma_noisy_speech")
        n2 = _extract_members(raw("dp-speech") / f"{sc}.rar", {f"{k}.flac" for k in keys}, root / "dp_speech")
        # test_raw ma_speech: the speech-only array recording that ma_noisy_speech was mixed from (noisy = speech + noise)
        n3 = _extract_members(raw("raw-ma-speech") / f"{sc}.rar", {f"{k}_CH{c}.flac" for k in keys for c in chans},
                              root / "ma_speech")
        tot += n1 + n2 + n3
        print(f"[realman] {sc}: {len(keys)} utts, extracted {n1} mixture + {n2} dp + {n3} raw-speech files")
    (root / "selection.json").write_text(json.dumps({"seed": SEED, "channels": chans, "keys": sel}, indent=1))
    print(f"[realman] extracted {tot} new files under {root}")


# ------------------------------------------------------------------ build

def _read_channels(key: str, chans: list[int], kind: str = "ma_noisy_speech") -> tuple[np.ndarray, str]:
    xs, subtype = [], None
    for c in chans:
        p = ext_root() / kind / f"{key}_CH{c}.flac"
        info = check_header(p, fs=FS_NATIVE, channels=1, subtypes=(subtype,) if subtype else None)
        subtype = subtype or info.subtype
        xs.append(sf.read(str(p), dtype="float32")[0])
    n = {len(x) for x in xs}
    if len(n) != 1:
        raise ValueError(f"{key}: channel lengths differ {n}")
    return np.stack(xs), subtype


def _read_dp(key: str) -> tuple[np.ndarray, str]:
    p = ext_root() / "dp_speech" / f"{key}.flac"
    info = check_header(p, fs=FS_NATIVE, channels=1)
    return sf.read(str(p), dtype="float32")[0], info.subtype


def vad_runs(dp: np.ndarray, fs: int, win_s: float = 0.02, floor_db: float = -40.0) -> list[list[int]]:
    """Target-active sample runs from the dp target: 20 ms frames whose energy is within 40 dB of the 99th
    percentile frame energy; gaps < 200 ms bridged, runs < 100 ms dropped."""
    w = int(win_s * fs)
    nf = len(dp) // w
    if nf == 0:
        return []
    e = 10 * np.log10((dp[: nf * w].reshape(nf, w) ** 2).mean(1) + 1e-12)
    act = e > np.percentile(e, 99) + floor_db
    runs, s = [], None
    for i, a in enumerate(np.append(act, False)):
        if a and s is None:
            s = i
        elif not a and s is not None:
            runs.append([s * w, i * w])
            s = None
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < 0.2 * fs:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [r for r in merged if r[1] - r[0] >= 0.1 * fs]


def doa_truth(lab: dict, fs: int, n: int) -> dict:
    if lab["kind"] == "static":
        el = None if lab["ele"] == MISSING else float(lab["ele"])
        d = None if lab["dist"] == MISSING else float(lab["dist"])
        return {"static": True, "sources": [{"az_deg": round(label_to_frame_az(lab["az"]), 3),
                                             "el_deg": el if el is None else round(el, 3),
                                             "dist_m": d if d is None else round(d, 3)}]}
    frames = []
    for k, (a, e) in enumerate(zip(lab["az"], lab["ele"])):
        s = k * fs // LABEL_RATE_HZ
        if s >= n:
            break
        frames.append([int(s), [[round(label_to_frame_az(a), 3), None if e == MISSING else round(e, 3)]]])
    return {"static": False, "fs": fs, "label_rate_hz": LABEL_RATE_HZ, "frames": frames,
            "note": "label k holds for samples [k, k+1)*fs/10 (official SSL loader convention)"}


def build(fs: int, array_id: str = "realman_sub6", name: str | None = None) -> Path:
    geom = load_array(array_id)
    chans = list(geom.channel_ids)
    if REF_CHANNEL not in chans:
        raise ValueError(f"{array_id}: must contain CH{REF_CHANNEL} (dp_speech reference mic)")
    ref_mic = chans.index(REF_CHANNEL)
    name = name or f"realman_test_{array_id.removeprefix('realman_')}_{fs // 1000}k"
    root = data_root()
    out_dir = root / "derived" / name
    labels = read_labels()
    keys = json.loads((ext_root() / "selection.json").read_text())["keys"]
    scene_info = json.loads((raw("metadata") / "scene_info.json").read_text())
    items = []
    for key in keys:
        lab = labels[key]
        x, subtype = _read_channels(key, chans)
        sp, _ = _read_channels(key, chans, "ma_speech")
        dp, _ = _read_dp(key)
        if len(dp) != x.shape[1] or sp.shape != x.shape:
            raise ValueError(f"{key}: dp {len(dp)} / speech {sp.shape} vs mixture {x.shape}")
        nz = x - sp                                     # exact: ma_noisy_speech = ma_speech + noise (verified)
        if fs != FS_NATIVE:
            x, dp = resample(x, FS_NATIVE, fs), resample(dp, FS_NATIVE, fs)[0]
            sp, nz = resample(sp, FS_NATIVE, fs), resample(nz, FS_NATIVE, fs)
            wsub = "FLOAT"
        else:
            wsub = subtype                     # bit-exact copy of the selected channels
        item_id = key.split("/")[-1].removeprefix("TEST_")
        d = out_dir / item_id
        write_wav(d / "mic.wav", x, fs, subtype=wsub)
        write_wav(d / "clean_target.wav", dp, fs, subtype="FLOAT")
        write_wav(d / "near_truth.wav", sp, fs, subtype=wsub)
        # at 48 kHz the difference of two PCM_16 files is exactly representable in PCM_16 (if in range)
        nsub = wsub if wsub == "PCM_16" and np.abs(nz).max() < 0.999 else "FLOAT"
        write_wav(d / "noise_truth.wav", nz, fs, subtype=nsub)
        p_s, p_n = float(np.mean(sp[ref_mic] ** 2)), float(np.mean(nz[ref_mic] ** 2))
        (d / "doa_truth.json").write_text(json.dumps(doa_truth(lab, fs, x.shape[1])))
        act = {"num_samples": int(x.shape[1]), "near_st": vad_runs(dp, fs), "double_talk": [],
               "source": "energy VAD on dp_speech (within 40 dB of peak, 20 ms frames)"}
        (d / "activity.json").write_text(json.dumps(act))
        refs = {k: str((d / f).relative_to(root)) for k, f in
                (("clean_target", "clean_target.wav"), ("near_truth", "near_truth.wav"),
                 ("noise_truth", "noise_truth.wav"), ("doa_truth", "doa_truth.json"), ("activity", "activity.json"))}
        mic = str((d / "mic.wav").relative_to(root))
        si = scene_info.get(lab["scene"], {})
        t60 = si.get("T60")
        moving = lab["kind"] == "moving"
        cond = {"scene": lab["scene"], "scene_type": si.get("scene_type"), "moving_source": moving,
                "rt60_s": float(t60) if t60 not in (None, "None") else None, "snr_db": round(10 * np.log10(p_s / max(p_n, 1e-20)), 2),
                "num_sources": 1, "ambiguity": geom.ambiguity,
                "snr_def": "10log10(|near_truth|^2/|noise_truth|^2) at ref mic over the whole file",
                "noise": "real recorded scene noise (official ma_noisy_speech mix)"}
        if not moving:
            t = doa_truth(lab, fs, x.shape[1])["sources"][0]
            cond.update(talker_az_deg=t["az_deg"], talker_el_deg=t["el_deg"], talker_dist_m=t["dist_m"])
        items.append(Item(
            dataset="realman", release=RELEASE, split="test", item_id=item_id, license=LICENSE,
            real_or_sim="real", license_class="commercial_ok", mic=mic, native_fs=FS_NATIVE, runner_fs=fs,
            resampler="none" if fs == FS_NATIVE else "soxr_vhq", array_id=geom.id, num_mics=geom.num_mics,
            channel_ids=chans, mic_xyz_m=geom.mic_xyz_m.tolist(), aperture_m=geom.aperture_m,
            references=refs, target_def=f"direct_path@CH{REF_CHANNEL} (official dp_speech)", ref_mic=ref_mic,
            conditions=cond, group={"scene": lab["scene"], "speaker": lab["speaker"]},
            sha256={"mic": sha256_file(root / mic), **{k: sha256_file(root / v) for k, v in refs.items()}},
            download_date="2026-12-07",
        ))
    mpath = root / "manifests" / f"{name}.jsonl"
    n = write_manifest(items, mpath)
    print(f"[realman] wrote {n} items -> {mpath}")
    return mpath


# ------------------------------------------------------------------ verification

def _lag(a: np.ndarray, b: np.ndarray, max_lag: int, fs: int, band=(200.0, 6000.0)) -> tuple[float, float]:
    """Lag of b relative to a (positive: b is delayed) by band-limited GCC-PHAT with parabolic sub-sample
    refinement, and the peak-to-median ratio. Plain cross-correlation is not used: on voiced speech its peak is
    broad and pitch-periodic, which biases it by several samples."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    A, B = np.fft.rfft(a.astype(np.float64), n), np.fft.rfft(b.astype(np.float64), n)
    f = np.fft.rfftfreq(n, 1 / fs)
    cs = np.conj(A) * B
    cs = np.where((f >= band[0]) & (f <= band[1]), cs / (np.abs(cs) + 1e-12), 0)
    r = np.fft.irfft(cs, n)
    r = np.concatenate([r[-max_lag:], r[: max_lag + 1]])
    k = int(np.clip(np.argmax(r), 1, len(r) - 2))
    y0, y1, y2 = r[k - 1], r[k], r[k + 1]
    den = y0 - 2 * y1 + y2
    return float(k - max_lag + (0.5 * (y0 - y2) / den if den != 0 else 0.0)), float(y1 / (np.median(np.abs(r)) + 1e-12))


def verify(manifest: str | None = None, n_static: int = 60, n_moving: int = 20) -> dict:
    from mapoc.manifest import read_manifest
    from mapoc.proto.doa import DoaProto

    root = data_root()
    mpath = Path(manifest).resolve() if manifest else root / "manifests" / "realman_test_sub6_48k.jsonl"
    items = list(read_manifest(mpath))
    labels = read_labels()
    rng = np.random.default_rng(1)
    stat = [it for it in items if not it.conditions["moving_source"]]
    mov = [it for it in items if it.conditions["moving_source"]]
    pick = [stat[i] for i in rng.choice(len(stat), min(n_static, len(stat)), replace=False)] + \
           [mov[i] for i in rng.choice(len(mov), min(n_moving, len(mov)), replace=False)]
    rep = {"manifest": str(mpath.relative_to(root)), "alignment": [], "mix": [], "doa": []}
    for it in pick:
        rd = lambda key: sf.read(str(it.path(key)), dtype="float32", always_2d=True)[0].T
        x, sp, nz, dp = rd(it.mic), rd(it.references["near_truth"]), rd(it.references["noise_truth"]), \
            rd(it.references["clean_target"])[0]
        fs, r0 = it.runner_fs, it.ref_mic
        # (1) dp target vs the speech-only recording (and vs the mixture) at the ref mic: GCC-PHAT lag, +-10 ms
        lag_c, pk_c = _lag(dp, sp[r0], int(0.01 * fs), fs)
        lag_m, pk_m = _lag(dp, x[r0], int(0.01 * fs), fs)
        g = float(dp @ sp[r0] / (dp @ dp))
        rep["alignment"].append({"item": it.item_id, "moving": it.conditions["moving_source"],
                                 "lag_vs_speech": round(lag_c, 2), "peak_ratio": round(pk_c, 1),
                                 "lag_vs_mixture": round(lag_m, 2),
                                 "dp_share_of_speech_db": round(float(10 * np.log10(g * g * (dp @ dp) / (sp[r0] @ sp[r0]))), 2)})
        # (2) mixture decomposition: noise_truth uncorrelated with near_truth
        rep["mix"].append({"item": it.item_id, "corr_noise_speech": round(float(np.corrcoef(nz[r0], sp[r0])[0, 1]), 4),
                           "snr_db": it.conditions["snr_db"]})
        # (3) SRP-PHAT DoA on mixture and on the speech-only recording vs doa_truth
        truth = json.loads(it.path(it.references["doa_truth"]).read_text())
        act = json.loads(it.path(it.references["activity"]).read_text())
        mask = np.zeros(x.shape[1], bool)
        for s, e in act["near_st"]:
            mask[s:e] = True
        geom = ArrayGeometry(it.array_id, np.asarray(it.mic_xyz_m), it.channel_ids)
        res = {"item": it.item_id, "moving": not truth["static"], "scene": it.conditions["scene"],
               "snr_db": it.conditions["snr_db"]}
        for tag, sig in (("mix", x), ("speech", sp)):
            rows = DoaProto("srp_phat", geom, fs, hop=fs // 100, window_s=0.5, update_s=0.1,
                            freq_range=(300.0, 4000.0)).process(sig)
            err, err_cw = [], []
            for r in rows:
                if not mask[r["sample"]]:
                    continue
                if truth["static"]:
                    t_az = truth["sources"][0]["az_deg"]
                else:
                    fr = [f for f in truth["frames"] if f[0] <= r["sample"] - fs // 4]   # centre of 0.5 s window
                    if not fr:
                        continue
                    t_az = fr[-1][1][0][0]
                e_az = r["sources"][0]["az_deg"]
                err.append(abs((e_az - t_az + 180) % 360 - 180))
                err_cw.append(abs((e_az + t_az + 180) % 360 - 180))   # would-be error if labels were clockwise
            if err:
                res[f"{tag}_median_err_deg"] = round(float(np.median(err)), 1)
                res[f"{tag}_acc20"] = round(float(np.mean(np.asarray(err) <= 20)), 3)
                res[f"{tag}_median_err_if_cw_deg"] = round(float(np.median(err_cw)), 1)
        rep["doa"].append(res)

    def agg(rows, key, fn=np.median):
        v = [r[key] for r in rows if key in r]
        return round(float(fn(v)), 2) if v else None

    summ = {"n_items": len(pick), "lag_unit": f"samples @ {items[0].runner_fs} Hz"}
    for mv, tag in ((False, "static"), (True, "moving")):
        for key in ("lag_vs_speech", "lag_vs_mixture"):
            v = np.array([a[key] for a in rep["alignment"] if a["moving"] == mv])
            if len(v):
                summ[f"{key}_{tag}"] = {"median": round(float(np.median(v)), 2),
                                        "p10_p90": np.percentile(v, [10, 90]).round(2).tolist(),
                                        "frac_abs_le1": round(float(np.mean(np.abs(v) <= 1)), 2),
                                        "max_abs": round(float(np.abs(v).max()), 2)}
    summ.update({
            "max_abs_corr_noise_speech": agg(rep["mix"], "corr_noise_speech", lambda v: np.max(np.abs(v)))})
    for mv, tag in ((False, "static"), (True, "moving")):
        rows = [d for d in rep["doa"] if d["moving"] == mv]
        for sig in ("mix", "speech"):
            summ[f"doa_{tag}_{sig}_median_err_deg"] = agg(rows, f"{sig}_median_err_deg")
            summ[f"doa_{tag}_{sig}_mean_acc20"] = agg(rows, f"{sig}_acc20", np.mean)
        summ[f"doa_{tag}_speech_median_err_if_labels_cw_deg"] = agg(rows, "speech_median_err_if_cw_deg")
    rep["summary"] = summ
    out = root / "derived" / mpath.stem / "verify.json"
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["summary"], indent=1))
    print(f"[realman] verification report -> {out}")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mapoc.datasets.realman", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "build", "verify", "all"])
    ap.add_argument("--fs", type=int, default=FS_NATIVE, help="runner fs for 'build' (48000 or 16000)")
    ap.add_argument("--array", default="realman_sub6", help="configs/arrays/<id>.yaml (must contain CH0)")
    ap.add_argument("--manifest", default=None, help="manifest to verify")
    a = ap.parse_args(argv)
    if a.stage in ("extract", "all"):
        extract()
    if a.stage == "build":
        build(a.fs, a.array)
    if a.stage == "all":
        for fs in (48000, 16000):
            build(fs, a.array)
    if a.stage in ("verify", "all"):
        verify(a.manifest)


if __name__ == "__main__":
    main()
