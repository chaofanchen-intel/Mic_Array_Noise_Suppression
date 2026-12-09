"""Build utterance-level AMI manifests (Edinburgh room, circular Array1) from the downloaded meeting subset.

    python -m mapoc.datasets.ami [--meeting ES2008a] [--min-dur 2] [--limit N]

Input (data/raw/ami/): <meeting>.Array1-0{1..8}.wav, <meeting>.Lapel-{0..3}.wav, ami_public_manual_1.6.2.zip
(segments/ and words/ annotations). Output: manifests/ami_<meeting>_array1[_min<d>s].jsonl.

Geometry. AMI meeting-room page: the Edinburgh room has "two 10cm radius circular arrays of eight". Numbering is
not published; it was checked on ES2008a audio (scripts/check_array_geometry.py): the 97th percentile of the
GCC-PHAT pair delays gives 6.2-7.6 / 12.1-13.9 / 17.0-18.8 / 19.0-20.2 cm for channel distance 1 / 2 / 3 / 4,
against 7.7 / 14.1 / 18.5 / 20.0 cm for a sequential 8-mic UCA of radius 10 cm. CH1 is put at 0 deg, CCW (rotation
sense unknown; it only mirrors the array and does not change a beamformer with estimated steering).
Array2 is not used: in this download Array2-06 and Array2-07 are byte-identical and several pair delays exceed
the array diameter.

Truth: no aligned clean waveform. ``close_talk`` is the speaker's lapel mic (not a clean target: it carries
cross-talk and room sound), ``transcript`` the words of the segment. Usable for non-intrusive NS / BF scoring
(DNSMOS) and, later, WER.
"""
from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import soundfile as sf

from mapoc.datasets._common import check_header
from mapoc.geometry import uniform_circular
from mapoc.manifest import Item, data_root, write_manifest

FS = 16000
NS_NITE = "{http://nite.sourceforge.net/}"
RADIUS_M = 0.10
MIC_XYZ = uniform_circular(8, RADIUS_M).mic_xyz_m.round(6).tolist()
ANNOTATIONS = "ami_public_manual_1.6.2.zip"
_WORD_RANGE = re.compile(r"#id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?")


def _words(z: zipfile.ZipFile, meeting: str, agent: str) -> tuple[list[str], dict[str, int], list[str]]:
    """-> (ids in document order, id -> position, token per id ('' for non-words / punctuation))."""
    root = ET.fromstring(z.read(f"words/{meeting}.{agent}.words.xml"))
    ids, toks = [], []
    for el in root:
        ids.append(el.attrib[f"{NS_NITE}id"])
        toks.append((el.text or "").strip() if el.tag == "w" and el.attrib.get("punc") != "true" else "")
    return ids, {i: k for k, i in enumerate(ids)}, toks


def _segments(z: zipfile.ZipFile, meeting: str, agent: str) -> list[dict]:
    ids, pos, toks = _words(z, meeting, agent)
    out = []
    for seg in ET.fromstring(z.read(f"segments/{meeting}.{agent}.segments.xml")):
        words = []
        for child in seg:
            m = _WORD_RANGE.search(child.attrib.get("href", ""))
            if m:
                a = pos[m.group(1)]
                b = pos[m.group(2)] if m.group(2) else a
                words += [t for t in toks[a:b + 1] if t]
        out.append({"id": seg.attrib[f"{NS_NITE}id"], "lapel": int(seg.attrib["channel"]),
                    "start": float(seg.attrib["transcriber_start"]), "end": float(seg.attrib["transcriber_end"]),
                    "words": " ".join(words)})
    return out


def build(meeting: str = "ES2008a", *, min_dur_s: float | None = None, limit: int | None = None) -> Path:
    if not meeting.startswith("ES"):
        raise ValueError("only Edinburgh (ES*) meetings: the geometry above is the Edinburgh Array1")
    if (limit is not None and limit < 1) or (min_dur_s is not None and min_dur_s <= 0):
        raise ValueError("limit and min_dur_s must be positive")
    root = data_root()
    raw = root / "raw" / "ami"
    chans = [raw / f"{meeting}.Array1-{c:02d}.wav" for c in range(1, 9)]
    frames = {check_header(p, fs=FS, channels=1, subtypes=("PCM_16",)).frames for p in chans}
    if len(frames) != 1:
        raise ValueError(f"{meeting}: Array1 channel lengths differ: {sorted(frames)}")
    n_array = frames.pop()
    array = np.stack([sf.read(p, dtype="int16")[0] for p in chans], axis=1)
    lapels: dict[int, np.ndarray] = {}
    items, skipped = [], []
    with zipfile.ZipFile(raw / ANNOTATIONS) as z:
        agents = sorted({m.split(".")[1] for m in z.namelist() if m.startswith(f"segments/{meeting}.")})
        if not agents:
            raise ValueError(f"no segments for {meeting} in {ANNOTATIONS}")
        segs = sorted((s | {"agent": a} for a in agents for s in _segments(z, meeting, a)), key=lambda s: s["start"])
    for s in segs:
        a, b = round(s["start"] * FS), round(s["end"] * FS)
        item_id = f"{meeting}_{s['agent']}_{a:09d}"
        if b <= a or b > n_array:
            skipped.append({"item_id": item_id, "reason": "interval_invalid_or_beyond_audio", "samples": [a, b]})
            continue
        if min_dur_s is not None and b - a < round(min_dur_s * FS):
            continue
        if not s["words"]:
            continue                                            # vocal sounds only (laughter, cough): no speech
        lap = s["lapel"]
        if lap not in lapels:
            lapels[lap] = sf.read(raw / f"{meeting}.Lapel-{lap}.wav", dtype="int16")[0]
        out = root / "derived" / "ami" / meeting / item_id
        out.mkdir(parents=True, exist_ok=True)
        sf.write(out / "mic.wav", array[a:b], FS, subtype="PCM_16")
        sf.write(out / "close_talk.wav", lapels[lap][a:b], FS, subtype="PCM_16")
        (out / "transcript.txt").write_text(s["words"] + "\n", encoding="utf-8")
        items.append(Item(
            dataset="ami", release="1.6.2", split="test", item_id=item_id,
            license="CC BY 4.0", license_class="commercial_ok", real_or_sim="real",
            mic=(out / "mic.wav").relative_to(root).as_posix(), native_fs=FS, runner_fs=FS,
            array_id="ami_edinburgh_array1", num_mics=8, channel_ids=list(range(1, 9)), mic_xyz_m=MIC_XYZ,
            aperture_m=2 * RADIUS_M, ref_mic=0,
            references={"close_talk": (out / "close_talk.wav").relative_to(root).as_posix(),
                        "transcript": (out / "transcript.txt").relative_to(root).as_posix()},
            group={"meeting": meeting, "speaker": s["agent"]},
            conditions={"samples": [a, b], "segment_id": s["id"], "lapel": lap, "eval_role": "far_field_meeting"},
        ))
        if len(items) == limit:
            break
    suffix = (f"_min{min_dur_s:g}s" if min_dur_s is not None else "") + (f"_smoke{limit}" if limit else "")
    path = root / "manifests" / f"ami_{meeting.lower()}_array1{suffix}.jsonl"
    write_manifest(items, path)
    if skipped:
        import json
        path.with_suffix(".skipped.json").write_text(json.dumps(skipped, indent=2) + "\n", encoding="utf-8")
        print(f"AMI {meeting}: excluded {len(skipped)} segments; see {path.with_suffix('.skipped.json')}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meeting", default="ES2008a")
    parser.add_argument("--min-dur", type=float, help="keep segments of at least this many seconds (protocol: 2)")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(build(args.meeting, min_dur_s=args.min_dur, limit=args.limit))


if __name__ == "__main__":
    main()
