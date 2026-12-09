"""Build DNS Challenge 5 dev-test manifests for noisy headset/speakerphone audio."""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from mapoc.datasets._common import check_header, safe_extract
from mapoc.manifest import Item, data_root, write_manifest

TRACKS = {"headset": "Track1_Headset", "speakerphone": "Track2_Speakerphone"}
SPEAKERPHONE_TSV = "v5_devset_transcripts_track2.tsv"


def _transcripts(archive: ZipFile, folder: str, track: str) -> dict[str, str]:
    if track != "speakerphone":
        return {}
    transcripts = {}
    path = f"{folder}/transcripts/{SPEAKERPHONE_TSV}"
    with archive.open(path) as source, io.TextIOWrapper(source, encoding="utf-8-sig") as text:
        for line, row in enumerate(csv.reader(text, delimiter="\t", quoting=csv.QUOTE_NONE), 1):
            if not row:
                continue
            if len(row) != 3 or not row[1].endswith(".wav") or row[1] in transcripts:
                raise ValueError(f"{path}:{line}: invalid or duplicate transcript row")
            transcripts[row[1]] = row[2].strip()
    return transcripts


def build(track: str, *, limit: int | None = None) -> Path:
    if track not in TRACKS or (limit is not None and limit < 1):
        raise ValueError("expected headset/speakerphone and a positive limit")
    root = data_root()
    release = "V5_dev_testset"
    folder = f"{release}/{TRACKS[track]}"
    items = []
    with ZipFile(root / "raw" / "dns-challenge" / f"{release}.zip") as archive:
        transcripts = _transcripts(archive, folder, track)
        audio = sorted(name for name in archive.namelist()
                       if PurePosixPath(name).parent.as_posix() == f"{folder}/noisy"
                       and name.endswith(".wav"))
        if not audio or len(audio) != len(set(audio)):
            raise ValueError(f"missing or duplicate noisy WAVs for DNS {track}")
        for name in audio[:limit]:
            mic = safe_extract(archive, name, root / "extracted" / "dns-challenge", flat=False)
            info = check_header(mic, fs=48000, channels=1, subtypes=("PCM_16",))
            refs = {}
            if transcript := transcripts.get(mic.name):
                path = root / "derived" / "dns-challenge" / track / f"{mic.stem}.txt"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(transcript + "\n", encoding="utf-8")
                refs["transcript"] = path.relative_to(root).as_posix()
            items.append(Item(
                dataset="dns_challenge", release=release, split="dev_test", item_id=f"{track}/{mic.stem}",
                license="DNS Challenge 5 audio (mixed upstream terms; not cleared)", license_class="unknown",
                real_or_sim="real", mic=mic.relative_to(root).as_posix(), native_fs=48000, runner_fs=48000,
                array_id=f"dns5_{track}_mono", num_mics=1, channel_ids=[1], ref_mic=0, references=refs,
                group={"device": track}, conditions={"track": track, "audio_member": name,
                                                     "duration_s": info.duration, "eval_role": "non_intrusive_ns"},
            ))
    suffix = f"_smoke{limit}" if limit is not None else ""
    path = root / "manifests" / f"dns5_dev_test_{track}{suffix}.jsonl"
    write_manifest(items, path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=TRACKS)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(build(args.track, limit=args.limit))


if __name__ == "__main__":
    main()