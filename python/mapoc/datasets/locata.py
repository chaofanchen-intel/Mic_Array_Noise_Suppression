"""LOCATA challenge dev set adapter (ODC-By 1.0 -> commercial_ok).

Source: ``data/raw/locata/dev.zip`` (Zenodo 10.5281/zenodo.3630471). Conventions follow the official LOCATA
I/O + evaluation code (external/sap_locata_io, external/sap_locata_eval; see docs/datasets/locata.md):

* Per recording/array directory: ``audio_array_<arr>.wav`` (48 kHz, column k = mic k+1),
  ``audio_array_timestamps_<arr>.txt`` (absolute time of every audio sample), ``position_array_<arr>.txt`` and
  ``position_source_<src>.txt`` (OptiTrack, ~120 Hz: position p, rotation R, mic positions, all in room
  coordinates), ``required_time.txt`` (evaluation timestamps + valid flag), ``VAD_<arr>_<src>.txt`` (per array
  sample, source activity at the array).
* Array-local source vector ``v = R^T (h - p)`` (get_truth.m). In the LOCATA local frame the array looks along
  local +y (LOCATA azimuth 0 = +y, ``mycart2sph.m``: az = atan2(y, x) - 90 deg, el = colatitude).
  Project frame (+x front, +y left, +z up): ``x' = y_loc, y' = -x_loc, z' = z_loc`` (rotation of -90 deg about z),
  so project azimuth == LOCATA azimuth and project elevation = 90 deg - LOCATA colatitude.
* Tasks (LOCATA): 1 single static source, 2 multiple static, 3 single moving, 4 multiple moving (static arrays);
  5/6 moving arrays -> skipped here (the array frame moves).

Stages::

    python -m mapoc.datasets.locata extract              # dicit + benchmark2, tasks 1-4 -> data/extracted/locata/
    python -m mapoc.datasets.locata build --array dicit  # -> manifests/locata_dev_dicit.jsonl (7-mic centre ULA)
    python -m mapoc.datasets.locata build --array benchmark2
    python -m mapoc.datasets.locata verify               # SRP-PHAT sanity check vs doa_truth
    python -m mapoc.datasets.locata all
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import soundfile as sf

from mapoc.audio import sha256_file, write_wav
from mapoc.datasets._common import runs, safe_extract
from mapoc.geometry import ArrayGeometry, az_el
from mapoc.manifest import Item, data_root, write_manifest

REPO = Path(__file__).resolve().parents[3]
FS = 48000
TASKS = (1, 2, 3, 4)                 # static-array tasks only
ARRAYS = ("dicit", "benchmark2")
GRID_S = 0.01                        # doa_truth frame grid (10 ms)
RELEASE = "LOCATA v1 final release, dev (Zenodo 3630471)"
LICENSE = "ODC-By 1.0 (LOCATA challenge; attribution required)"
TASK_DEF = {1: "single static source, static array", 2: "multiple static sources, static array",
            3: "single moving source, static array", 4: "multiple moving sources, static array"}
# array id in configs/arrays -> (LOCATA array name, 0-based channel indices into audio_array_<arr>.wav or None=all)
ARRAY_CFG = {"dicit": ("locata_dicit_sub7", "dicit"), "benchmark2": ("locata_benchmark2", "benchmark2")}

# LOCATA local frame -> project frame (x' = y, y' = -x, z' = z)
T_LOC2PROJ = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def ext_root() -> Path:
    return data_root() / "extracted" / "locata"


def zip_path() -> Path:
    return data_root() / "raw" / "locata" / "dev.zip"


# ------------------------------------------------------------------ extraction

def extract(arrays=ARRAYS, tasks=TASKS) -> None:
    zp = zip_path()
    if zp.name.endswith(".partial") or not zp.is_file():
        raise FileNotFoundError(zp)
    dst = ext_root()
    n = nb = 0
    with zipfile.ZipFile(zp) as z:
        for info in z.infolist():
            p = PurePosixPath(info.filename)
            if info.is_dir() or len(p.parts) != 5:
                continue
            _, task, _, arr, _ = p.parts
            if arr not in arrays or int(task.removeprefix("task")) not in tasks:
                continue
            safe_extract(z, info.filename, dst, flat=False)
            n += 1
            nb += info.file_size
    print(f"[locata] {n} files ({nb / 1e9:.2f} GB) under {dst}")


# ------------------------------------------------------------------ parsing

def _tod(cols: np.ndarray) -> np.ndarray:
    """year month day hour minute second -> seconds since the recording day's midnight (one recording = one day)."""
    return cols[:, 3] * 3600.0 + cols[:, 4] * 60.0 + cols[:, 5]


def _table(path: Path) -> tuple[list[str], np.ndarray]:
    with open(path) as f:
        head = f.readline().split()
    return head, np.loadtxt(path, skiprows=1, ndmin=2)


def _first_last_line(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    with open(path, "rb") as f:
        f.readline()
        first = np.array(f.readline().split(), float)
        n = 1 + sum(1 for _ in f)
        f.seek(max(0, f.tell() - 200))
        last = np.array(f.read().splitlines()[-1].split(), float)
    return first, last, n


class Recording:
    def __init__(self, d: Path, arr: str):
        self.dir, self.arr = d, arr
        self.task = int(d.parts[-3].removeprefix("task"))
        self.rec = int(d.parts[-2].removeprefix("recording"))
        self.wav = d / f"audio_array_{arr}.wav"
        info = sf.info(str(self.wav))
        self.fs, self.nch, self.n, self.subtype = info.samplerate, info.channels, info.frames, info.subtype
        f, l, nts = _first_last_line(d / f"audio_array_timestamps_{arr}.txt")
        self.t0 = float(_tod(f[None])[0])
        self.ts_check = {"n_timestamps": nts, "n_samples": self.n,
                         "fs_from_timestamps": (nts - 1) / (float(_tod(l[None])[0]) - self.t0)}
        h, a = _table(d / f"position_array_{arr}.txt")
        self.t_pos = _tod(a)
        self.arr_p = a[:, 6:9]
        self.arr_R = a[:, 12:21].reshape(-1, 3, 3)
        self.mics = a[:, 21:].reshape(len(a), -1, 3)
        _, rt = _table(d / "required_time.txt")
        self.valid = rt[:, 6].astype(bool)
        if not np.allclose(_tod(rt), self.t_pos):
            raise ValueError(f"{d}: required_time and position_array timestamps differ")
        self.sources = {}
        for p in sorted(d.glob("position_source_*.txt")):
            name = p.stem.removeprefix("position_source_")
            _, s = _table(p)
            if not np.allclose(_tod(s), self.t_pos):
                raise ValueError(f"{p}: timestamps differ from array positions")
            vad = np.loadtxt(d / f"VAD_{arr}_{name}.txt", skiprows=1).astype(bool)
            if len(vad) != self.n:
                raise ValueError(f"{d}: VAD length {len(vad)} != {self.n}")
            self.sources[name] = {"pos": s[:, 6:9], "vad": vad,
                                  "close_talk": d / f"audio_source_{name}.wav"}

    # array pose must be static for tasks 1-4
    def static_pose(self) -> tuple[np.ndarray, np.ndarray, dict]:
        p, R = np.median(self.arr_p[self.valid], 0), self.arr_R[self.valid]
        Rm = R[len(R) // 2]
        dev_p = float(np.abs(self.arr_p[self.valid] - p).max())
        dev_R = float(np.degrees(np.arccos(np.clip((np.einsum("tij,ij->t", R, Rm) - 1) / 2, -1, 1))).max())
        if dev_p > 0.02 or dev_R > 1.0:
            raise ValueError(f"{self.dir}: array moves (dp={dev_p:.3f} m, dR={dev_R:.2f} deg)")
        return p, Rm, {"array_pos_max_dev_m": round(dev_p, 4), "array_rot_max_dev_deg": round(dev_R, 3)}

    def local_mics(self, p, R) -> np.ndarray:
        """Mic positions in the LOCATA local array frame (median over frames)."""
        m = np.median(self.mics[self.valid], 0)
        return (R.T @ (m - p).T).T


def to_proj(v_loc: np.ndarray) -> np.ndarray:
    return v_loc @ T_LOC2PROJ.T


def array_geometry(rec: Recording, array_id: str, chans: list[int] | None) -> tuple[ArrayGeometry, np.ndarray, np.ndarray]:
    """Project-frame geometry of the selected channels; origin = centroid of the selected mics.
    Returns (geom, centroid in room coords, R)."""
    p, R, _ = rec.static_pose()
    loc = rec.local_mics(p, R)
    ch = list(range(rec.nch)) if chans is None else chans
    loc = loc[ch]
    c_loc = loc.mean(0)
    xyz = to_proj(loc - c_loc)
    amb = "cone" if np.allclose(xyz[:, [0, 2]], 0, atol=1e-3) else "none"
    centroid_room = p + R @ c_loc
    return ArrayGeometry(array_id, xyz, ch, amb, f"LOCATA dev {rec.arr} position_array (median pose)"), centroid_room, R


def source_dirs(rec: Recording, centroid: np.ndarray, R: np.ndarray, name: str, t: np.ndarray):
    """Interpolate source position at absolute times t -> (az, el, dist) in the project frame."""
    pos = rec.sources[name]["pos"]
    tp = rec.t_pos[rec.valid]
    h = np.stack([np.interp(t, tp, pos[rec.valid][:, k]) for k in range(3)], 1)
    v = to_proj((R.T @ (h - centroid).T).T)
    az, el = az_el(v)
    return az, el, np.linalg.norm(v, axis=1)


def build(array: str = "dicit") -> Path:
    array_id, arr = ARRAY_CFG[array]
    cfg = ArrayGeometry.load(REPO / "configs" / "arrays" / f"{array_id}.yaml")
    chans = list(cfg.channel_ids)
    name = f"locata_dev_{array}"
    root = data_root()
    out_dir = root / "derived" / name
    items = []
    for d in sorted((ext_root() / "dev").glob(f"task*/recording*/{arr}")):
        rec = Recording(d, arr)
        if rec.task not in TASKS:
            continue
        if rec.fs != FS:
            raise ValueError(f"{d}: fs={rec.fs}")
        if abs(rec.ts_check["fs_from_timestamps"] - FS) > 1.0 or rec.ts_check["n_timestamps"] != rec.n:
            raise ValueError(f"{d}: timestamps inconsistent {rec.ts_check}")
        geom, centroid, R = array_geometry(rec, array_id, chans if len(chans) < rec.nch else None)
        # the yaml geometry must agree with this recording's measured geometry (< 1 cm)
        if np.abs(geom.mic_xyz_m - cfg.mic_xyz_m).max() > 0.01:
            raise ValueError(f"{d}: measured geometry deviates from configs/arrays/{array_id}.yaml "
                             f"by {np.abs(geom.mic_xyz_m - cfg.mic_xyz_m).max():.3f} m")
        _, _, pose = rec.static_pose()
        item_id = f"task{rec.task}_rec{rec.rec}_{arr}"
        idir = out_dir / item_id
        idir.mkdir(parents=True, exist_ok=True)
        if len(chans) < rec.nch:
            x, _ = sf.read(str(rec.wav), dtype="float32", always_2d=True)
            write_wav(idir / "mic.wav", x[:, chans].T, FS, subtype="FLOAT")
            mic = str((idir / "mic.wav").relative_to(root))
        else:
            mic = str(rec.wav.relative_to(root))           # full array: use the extracted file, no copy
        # ---- truth on a regular 10 ms grid of array samples
        step = int(GRID_S * FS)
        s_idx = np.arange(0, rec.n, step)
        t_abs = rec.t0 + s_idx / FS
        tp = rec.t_pos[rec.valid]
        ok = (t_abs >= tp[0]) & (t_abs <= tp[-1])
        dirs = {s: source_dirs(rec, centroid, R, s, t_abs) for s in rec.sources}
        frames = []
        for k in np.flatnonzero(ok):
            act = [[round(float(dirs[s][0][k]), 2), round(float(dirs[s][1][k]), 2)]
                   for s in rec.sources if rec.sources[s]["vad"][s_idx[k]]]
            frames.append([int(s_idx[k]), act])
        moving = rec.task in (3, 4)
        if rec.task == 1:
            (s,) = rec.sources
            az, el, dist = (v[ok] for v in dirs[s])
            spread = float(np.ptp(np.unwrap(np.radians(az))) * 180 / np.pi)
            if spread > 5:
                raise ValueError(f"{d}: task 1 source not static (az spread {spread:.1f} deg)")
            truth = {"static": True, "sources": [{"az_deg": round(float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(az)))))), 2),
                                                  "el_deg": round(float(np.median(el)), 2),
                                                  "dist_m": round(float(np.median(dist)), 3)}]}
        else:
            truth = {"static": False, "fs": FS, "frames": frames,
                     "note": "10 ms grid of array samples; only VAD-active sources listed; frames outside the "
                             "OptiTrack-valid span omitted",
                     "source_names": list(rec.sources)}
        (idir / "doa_truth.json").write_text(json.dumps(truth))
        vad_any = np.zeros(rec.n, bool)
        for s in rec.sources.values():
            vad_any |= s["vad"]
        act = {"num_samples": rec.n, "near_st": runs(vad_any), "double_talk": [],
               "source": f"official VAD_{arr}_<src>.txt (union over sources)",
               "per_source": {s: runs(v["vad"]) for s, v in rec.sources.items()}}
        (idir / "activity.json").write_text(json.dumps(act))
        refs = {"doa_truth": str((idir / "doa_truth.json").relative_to(root)),
                "activity": str((idir / "activity.json").relative_to(root))}
        if len(rec.sources) == 1:
            (s,) = rec.sources.values()
            refs["close_talk"] = str(s["close_talk"].relative_to(root))
        cond = {"task": rec.task, "task_def": TASK_DEF[rec.task], "moving_source": moving, "moving_array": False,
                "num_sources": len(rec.sources), "sources": list(rec.sources), "ambiguity": geom.ambiguity,
                "rt60_s": 0.55, "room": "Computing lab, Humboldt-Universitaet Berlin (LOCATA)",
                "duration_s": round(rec.n / FS, 2), **pose}
        if rec.task == 1:
            src = truth["sources"][0]
            cond.update(talker_az_deg=src["az_deg"], talker_el_deg=src["el_deg"], talker_dist_m=src["dist_m"])
        items.append(Item(
            dataset="locata", release=RELEASE, split="dev", item_id=item_id, license=LICENSE,
            real_or_sim="real", license_class="commercial_ok", mic=mic, native_fs=FS, runner_fs=FS,
            array_id=geom.id, num_mics=geom.num_mics, channel_ids=list(geom.channel_ids),
            mic_xyz_m=geom.mic_xyz_m.round(6).tolist(), aperture_m=geom.aperture_m, references=refs,
            target_def=None, ref_mic=None, conditions=cond,
            group={"task": f"task{rec.task}", "recording": f"task{rec.task}_rec{rec.rec}",
                   "talker": "+".join(rec.sources)},
            sha256={"mic": sha256_file(root / mic), **{k: sha256_file(root / v) for k, v in refs.items()}},
            download_date="2026-12-07",
        ))
        print(f"[locata] {item_id}: {rec.n / FS:.1f} s, {len(rec.sources)} src, {len(frames)} frames")
    mpath = root / "manifests" / f"{name}.jsonl"
    n = write_manifest(items, mpath)
    print(f"[locata] wrote {n} items -> {mpath}")
    return mpath


def write_array_configs() -> None:
    """(Re)generate configs/arrays/locata_*.yaml from task1/recording1 measured geometry."""
    sel = {"dicit": [3, 4, 5, 6, 8, 9, 10], "benchmark2": None}
    for array, (array_id, arr) in ARRAY_CFG.items():
        rec = Recording(ext_root() / "dev" / "task1" / "recording1" / arr, arr)
        geom, _, _ = array_geometry(rec, array_id, sel[array])
        if array == "dicit":
            geom.source = ("LOCATA DICIT 15-ch planar array, 7 central mics of the nested ULA (LOCATA mic 4,5,6,7,9,10,11 = "
                           "0-based wav channels 3,4,5,6,8,9,10; spacing 8,4,4,4,4,8 cm); geometry measured from "
                           "dev task1/recording1 position_array_dicit.txt, rotated to the project frame")
        else:
            geom.source = ("LOCATA benchmark2 12-ch robot-head array (all channels); geometry measured from dev "
                           "task1/recording1 position_array_benchmark2.txt, rotated to the project frame")
        hdr = "# Project frame: origin = centroid of these mics, +x = LOCATA look direction (local +y), +z up.\n"
        (REPO / "configs" / "arrays" / f"{array_id}.yaml").write_text(hdr + geom.to_yaml())
        print(f"[locata] wrote configs/arrays/{array_id}.yaml (M={geom.num_mics}, aperture {geom.aperture_m:.3f} m)")


# ------------------------------------------------------------------ verification

def verify(arrays=ARRAYS) -> dict:
    from mapoc.manifest import read_manifest
    from mapoc.proto.doa import DoaProto

    root = data_root()
    rep = {}
    for array in arrays:
        mpath = root / "manifests" / f"locata_dev_{array}.jsonl"
        res = []
        for it in read_manifest(mpath):
            x, fs = sf.read(str(it.path(it.mic)), dtype="float32", always_2d=True)
            x = x.T
            if x.shape[0] != it.num_mics:
                raise ValueError(f"{it.item_id}: {x.shape[0]} ch != num_mics {it.num_mics}")
            geom = ArrayGeometry(it.array_id, np.asarray(it.mic_xyz_m), it.channel_ids, it.conditions["ambiguity"])
            rows = DoaProto("srp_phat", geom, fs, hop=fs // 100, window_s=0.3, update_s=0.1,
                            num_src=1, freq_range=(300.0, 4000.0)).process(x)
            truth = json.loads(it.path(it.references["doa_truth"]).read_text())
            if truth["static"]:
                fr_s = None
            else:
                fr_s = np.array([f[0] for f in truth["frames"]])
            act = json.loads(it.path(it.references["activity"]).read_text())
            mask = np.zeros(x.shape[1], bool)
            for s, e in act["near_st"]:
                mask[s:e] = True
            err, err_m = [], []
            for r in rows:
                c = r["sample"] - int(0.15 * fs)           # centre of the analysis window
                if c < 0 or not mask[r["sample"]] or not mask[c]:
                    continue
                if fr_s is None:
                    tr = [(s["az_deg"], s["el_deg"]) for s in truth["sources"]]
                else:
                    k = np.searchsorted(fr_s, c, side="right") - 1
                    if k < 0:
                        continue
                    tr = truth["frames"][k][1]
                if not tr:
                    continue
                e_az = r["sources"][0]["az_deg"]
                if geom.ambiguity == "cone":            # linear array along y: fold to the front half-plane
                    fold = lambda a: float(np.degrees(np.arcsin(np.sin(np.radians(a)))))
                else:
                    fold = lambda a: float(a)
                err.append(min(abs((fold(e_az) - fold(t[0]) + 180) % 360 - 180) for t in tr))
                # control: the error we would get with a mirrored (clockwise) azimuth convention
                err_m.append(min(abs((fold(e_az) + fold(t[0]) + 180) % 360 - 180) for t in tr))
            err, err_m = np.asarray(err), np.asarray(err_m)
            res.append({"item": it.item_id, "task": it.conditions["task"], "n_frames": int(len(err)),
                        "median_err_deg": round(float(np.median(err)), 1) if len(err) else None,
                        "acc20": round(float(np.mean(err <= 20)), 3) if len(err) else None,
                        "median_err_if_mirrored_deg": round(float(np.median(err_m)), 1) if len(err) else None})
            print(f"[locata verify] {array} {res[-1]}")
        good = [r for r in res if r["median_err_deg"] is not None]
        rep[array] = {"items": res, "summary": {
            "median_of_median_err_deg": round(float(np.median([r["median_err_deg"] for r in good])), 2),
            "mean_acc20": round(float(np.mean([r["acc20"] for r in good])), 3),
            "median_of_median_err_if_mirrored_deg": round(float(np.median([r["median_err_if_mirrored_deg"] for r in good])), 2),
            "single_source_tasks_median_err_deg": round(float(np.median(
                [r["median_err_deg"] for r in good if r["task"] in (1, 3)])), 2)}}
        out = root / "derived" / f"locata_dev_{array}" / "verify.json"
        out.write_text(json.dumps(rep[array], indent=1))
        print(json.dumps(rep[array]["summary"]))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mapoc.datasets.locata", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["extract", "configs", "build", "verify", "all"])
    ap.add_argument("--array", choices=list(ARRAY_CFG), default=None, help="default: all arrays")
    a = ap.parse_args(argv)
    arrays = [a.array] if a.array else list(ARRAY_CFG)
    if a.stage in ("extract", "all"):
        extract()
    if a.stage in ("configs", "all"):
        write_array_configs()
    if a.stage in ("build", "all"):
        for arr in arrays:
            build(arr)
    if a.stage in ("verify", "all"):
        verify(arrays)


if __name__ == "__main__":
    main()
