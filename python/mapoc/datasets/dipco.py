"""Build utterance-level DiPCo manifests from the extracted release."""
from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
import soundfile as sf

from mapoc.datasets._common import check_header
from mapoc.geometry import uniform_circular
from mapoc.manifest import Item, data_root, write_manifest

FS = 16000
CHANNELS = tuple(range(1, 8))
# Geometry (Van Segbroeck et al., Interspeech 2020, §2.2): 6 mics uniformly on a circle of radius 35 mm, the 7th at
# the centre. Channel order verified on S01/S03 U03 audio (scripts/check_array_geometry.py): CH7 is equidistant from
# all others (centre), CH1..CH6 are sequential around the ring (adjacent pairs closest, 1-4 / 2-5 / 3-6 farthest).
# The rotation sense (CW / CCW) and the angle of CH1 are not published: CH1 is put at 0 deg, CCW. A mirrored array
# gives the same beamformer with estimated steering; absolute DoA from this geometry is not meaningful (no truth).
RADIUS_M = 0.035
MIC_XYZ = uniform_circular(6, RADIUS_M).mic_xyz_m.round(6).tolist() + [[0.0, 0.0, 0.0]]
REF_MIC = 6   # index of CH7 (centre)
DEVICES = tuple(f"U{index:02d}" for index in range(1, 6))
SESSIONS = {"dev": ("S02", "S04", "S05", "S09", "S10"),
            "eval": ("S01", "S03", "S06", "S07", "S08")}


def _sample(timestamp: str) -> int:
    if not re.fullmatch(r"\d{2}:[0-5]\d:[0-5]\d(?:\.\d+)?", timestamp):
        raise ValueError(f"invalid DiPCo timestamp: {timestamp!r}")
    hours, minutes, seconds = timestamp.split(":")
    return round((int(hours) * 3600 + int(minutes) * 60 + Decimal(seconds)) * FS)


def _bounds(row: dict, clock: str) -> tuple[int, int]:
    start, end = (_sample(row[key][clock]) for key in ("start_time", "end_time"))
    if end <= start:
        raise ValueError(f"invalid DiPCo interval for {clock}: {start}:{end}")
    return start, end


def _clip(path: Path, bounds: tuple[int, int]) -> np.ndarray:
    start, end = bounds
    samples, _ = sf.read(path, start=start, stop=end, dtype="int16")
    if len(samples) != end - start:
        raise ValueError(f"{path}: interval {start}:{end} exceeds audio length")
    return samples


def build(split: str = "eval", device: str = "U01", *, session: str | None = None,
          limit: int | None = None, min_dur_s: float | None = None) -> Path:
    if split not in {"dev", "eval"} or device not in DEVICES or (limit is not None and limit < 1):
        raise ValueError("expected split dev/eval, device U01-U05 and a positive limit")
    if min_dur_s is not None and min_dur_s <= 0:
        raise ValueError("min_dur_s must be positive")
    if session is not None and session not in SESSIONS[split]:
        raise ValueError(f"invalid DiPCo {split} session: {session!r}")
    root = data_root()
    source = root / "extracted" / "dipco" / "Dipco"
    audio = source / "audio" / split
    annotations = source / "transcriptions" / split
    files = [annotations / f"{session_id}.json" for session_id in ((session,) if session else SESSIONS[split])]
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise ValueError(f"missing DiPCo {split} annotations in {annotations}: {missing}")
    items = []
    skipped = []
    for annotation in files:
        session_id = annotation.stem
        channels = [audio / f"{session_id}_{device}.CH{channel}.wav" for channel in CHANNELS]
        lengths = [check_header(path, fs=FS, channels=1, subtypes=("PCM_16",)).frames for path in channels]
        if len(set(lengths)) != 1:
            raise ValueError(f"{session_id}/{device}: array channel lengths differ: {lengths}")
        headset_lengths = {}
        for index, row in enumerate(json.loads(annotation.read_text(encoding="utf-8"))):
            speaker = row["speaker_id"]
            if row["session_id"] != session_id or not re.fullmatch(r"P\d{2}", speaker):
                raise ValueError(f"{annotation}: invalid session or speaker in utterance {index}")
            array_bounds = _bounds(row, device)
            headset_bounds = _bounds(row, "close-talk")
            headset = audio / f"{session_id}_{speaker}.wav"
            if headset not in headset_lengths:
                headset_lengths[headset] = check_header(headset, fs=FS, channels=1, subtypes=("PCM_16",)).frames
            item_id = f"{session_id}_{device}_{index:05d}"
            if array_bounds[1] > lengths[0] or headset_bounds[1] > headset_lengths[headset]:
                skipped.append({"item_id": item_id, "reason": "interval_exceeds_audio",
                                "array_samples": list(array_bounds), "array_frames": lengths[0],
                                "close_talk_samples": list(headset_bounds), "close_talk_frames": headset_lengths[headset]})
                continue
            if min_dur_s is not None and array_bounds[1] - array_bounds[0] < round(min_dur_s * FS):
                continue                                   # not an audit exclusion: a protocol selection rule
            mic_samples = np.column_stack([_clip(path, array_bounds) for path in channels])
            close_samples = _clip(headset, headset_bounds)
            output = root / "derived" / "dipco" / split / item_id
            output.mkdir(parents=True, exist_ok=True)
            sf.write(output / "mic.wav", mic_samples, FS, subtype="PCM_16")
            sf.write(output / "close_talk.wav", close_samples, FS, subtype="PCM_16")
            (output / "transcript.txt").write_text(row["words"] + "\n", encoding="utf-8")
            items.append(Item(
                dataset="dipco", release="v1", split=split, item_id=item_id,
                license="CDLA-Permissive-1.0", license_class="commercial_ok", real_or_sim="real",
                mic=(output / "mic.wav").relative_to(root).as_posix(), native_fs=FS, runner_fs=FS,
                array_id="dipco_uca6c", num_mics=len(CHANNELS), channel_ids=list(CHANNELS), mic_xyz_m=MIC_XYZ,
                aperture_m=2 * RADIUS_M, ref_mic=REF_MIC, sync="sample_synchronous",
                references={key: (output / filename).relative_to(root).as_posix() for key, filename in
                            {"close_talk": "close_talk.wav", "transcript": "transcript.txt"}.items()},
                group={"session": session_id, "speaker": speaker, "device": device},
                conditions={"array_samples": list(array_bounds), "close_talk_samples": list(headset_bounds),
                            "transcript_index": index, "eval_role": "far_field_meeting"},
            ))
            if len(items) == limit:
                break
        if len(items) == limit:
            break
    if not items:
        raise ValueError(f"no DiPCo utterances in {annotations}")
    suffix = f"_{session.lower()}" if session is not None else ""
    if min_dur_s is not None:
        suffix += f"_min{min_dur_s:g}s"
    if limit is not None:
        suffix += f"_smoke{limit}"
    path = root / "manifests" / f"dipco_{split}_{device.lower()}{suffix}.jsonl"
    write_manifest(items, path)
    audit = path.with_suffix(".skipped.json")
    audit.write_text(json.dumps(skipped, indent=2) + "\n", encoding="utf-8")
    if skipped:
        print(f"DiPCo {split}/{device}: excluded {len(skipped)} intervals beyond audio; see {audit}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "eval"), default="eval")
    parser.add_argument("--device", choices=DEVICES, default="U01")
    parser.add_argument("--session")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--min-dur", type=float, help="keep utterances of at least this many seconds (protocol: 2)")
    args = parser.parse_args()
    print(build(args.split, args.device, session=args.session, limit=args.limit, min_dur_s=args.min_dur))


if __name__ == "__main__":
    main()