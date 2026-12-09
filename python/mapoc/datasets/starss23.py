"""Build STARSS23 v1.2.0 tetrahedral MIC manifests from the release ZIPs."""
from __future__ import annotations

import argparse
import csv
import io
import json
from collections import defaultdict
from math import cos, dist, radians, sin
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from mapoc.datasets._common import check_header, safe_extract
from mapoc.manifest import Item, data_root, write_manifest

FS = 24000
STEP = FS // 10
RADIUS = 0.042
MIC_XYZ = [
    [RADIUS * cos(el) * cos(az), RADIUS * cos(el) * sin(az), RADIUS * sin(el)]
    for az, el in ((radians(az), radians(el)) for az, el in
                   ((45, 35), (-45, -35), (135, -35), (-135, 35)))
]
# STARSS23 sound classes 0 = femaleSpeech, 1 = maleSpeech (DCASE 2023 task 3). The PoC localises talkers, so the
# protocol scores DoA on speech events only; other events stay in the truth file (``other_events``) for diagnostics.
SPEECH_CLASSES = (0, 1)
APERTURE = max(dist(left, right) for left in MIC_XYZ for right in MIC_XYZ)


def _members(archive: ZipFile, folder: str, suffix: str) -> dict[str, str]:
    members = {}
    for entry in archive.infolist():
        path = PurePosixPath(entry.filename)
        if entry.is_dir() or not path.parts or path.parts[0] != folder or path.suffix != suffix:
            continue
        if ".." in path.parts:
            raise ValueError(f"unsafe ZIP member: {entry.filename}")
        key = path.relative_to(folder).with_suffix("").as_posix()
        if key in members:
            raise ValueError(f"duplicate ZIP member: {entry.filename}")
        members[key] = entry.filename
    return members


def _truth(archive: ZipFile, member: str, samples: int, classes: tuple[int, ...] | None = None) -> dict:
    events = defaultdict(list)
    other = defaultdict(list)
    out_of_audio = defaultdict(list)
    with archive.open(member) as source, io.TextIOWrapper(source, encoding="utf-8") as text:
        for line, row in enumerate(csv.reader(text), 1):
            if not row:
                continue
            try:
                frame, class_id, source_id, az, el, distance_cm = map(int, row)
                if not (frame >= 0 and 0 <= class_id < 13 and source_id >= 0
                        and -180 <= az <= 180 and -90 <= el <= 90 and distance_cm >= 0):
                    raise ValueError("out-of-range event")
            except ValueError as exc:
                raise ValueError(f"{member}:{line}: invalid STARSS23 event {row}") from exc
            sample = frame * STEP
            target = out_of_audio if sample >= samples else (events if classes is None or class_id in classes else other)
            target[sample].append([class_id, source_id, 180 if az == -180 else az, el, distance_cm])
    return {
        "static": False, "fs": FS, "frame_step_samples": STEP,
        "frames": [[sample, [event[2:4] for event in events.get(sample, [])]]
                   for sample in range(0, samples, STEP)],
        "event_fields": ["class_id", "source_id", "az_deg", "el_deg", "distance_cm"],
        "events": [[sample, rows] for sample, rows in sorted(events.items())],
        "out_of_audio_events": [[sample, rows] for sample, rows in sorted(out_of_audio.items())],
        "scored_classes": list(classes) if classes is not None else "all",
        "other_events": [[sample, rows] for sample, rows in sorted(other.items())],
    }


def build(split: str = "eval", *, limit: int | None = None, speech_only: bool = False) -> Path:
    if split not in {"dev", "eval"} or (limit is not None and limit < 1):
        raise ValueError("expected split dev/eval and a positive limit")
    root = data_root()
    raw = root / "raw" / "starss23"
    extracted = root / "extracted" / "starss23"
    derived = root / "derived" / "starss23" / (split + ("_speech" if speech_only else ""))
    mic_folder, label_folder = f"mic_{split}", f"metadata_{split}"
    items, no_speech = [], []
    with ZipFile(raw / f"{mic_folder}.zip") as audio, ZipFile(raw / f"{label_folder}.zip") as labels:
        mic_members = _members(audio, mic_folder, ".wav")
        label_members = _members(labels, label_folder, ".csv")
        if not mic_members or mic_members.keys() - label_members.keys():
            missing = sorted(mic_members.keys() - label_members.keys())
            raise ValueError(f"missing STARSS23 inputs for {split}: audio={len(mic_members)}, labels missing={missing}")
        orphan_labels = sorted(label_members.keys() - mic_members.keys())
        if orphan_labels:
            print(f"STARSS23 {split}: labels without MIC audio (excluded): {', '.join(orphan_labels)}")
        for item_id in sorted(mic_members)[:limit]:
            mic = safe_extract(audio, mic_members[item_id], extracted, flat=False)
            info = check_header(mic, fs=FS, channels=4)
            truth = _truth(labels, label_members[item_id], info.frames, SPEECH_CLASSES if speech_only else None)
            if speech_only and not any(src for _, src in truth["frames"]):
                no_speech.append(item_id)
                continue
            truth_path = derived / f"{item_id}.json"
            truth_path.parent.mkdir(parents=True, exist_ok=True)
            truth_path.write_text(json.dumps(truth), encoding="utf-8")
            items.append(Item(
                dataset="starss23", release="v1.2.0", split=split, item_id=item_id,
                license="MIT", license_class="commercial_ok", real_or_sim="real",
                mic=mic.relative_to(root).as_posix(), native_fs=FS, runner_fs=FS,
                array_id="starss23_mic", num_mics=4, channel_ids=[1, 2, 3, 4],
                mic_xyz_m=MIC_XYZ, aperture_m=APERTURE,
                references={"doa_truth": truth_path.relative_to(root).as_posix()},
                conditions={"audio_member": mic_members[item_id], "label_member": label_members[item_id],
                            "duration_s": info.duration,
                            "eval_role": "speech_doa" if speech_only else "multievent_doa",
                            "speech_frames": sum(bool(src) for _, src in truth["frames"]) if speech_only else None,
                            "out_of_audio_event_count": sum(len(rows) for _, rows in truth["out_of_audio_events"])},
            ))
    suffix = ("_speech" if speech_only else "") + (f"_smoke{limit}" if limit is not None else "")
    path = root / "manifests" / f"starss23_mic_{split}{suffix}.jsonl"
    write_manifest(items, path)
    if no_speech:
        print(f"STARSS23 {split}: {len(no_speech)} recordings without speech events excluded: {', '.join(no_speech)}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "eval"), default="eval")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--speech-only", action="store_true", help="score only speech events (protocol manifest)")
    args = parser.parse_args()
    print(build(args.split, limit=args.limit, speech_only=args.speech_only))


if __name__ == "__main__":
    main()