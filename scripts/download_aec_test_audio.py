#!/usr/bin/env python3
"""Download only official AEC Challenge test audio from a Git LFS pointer clone."""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import requests

POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
POINTER_RE = re.compile(rb"^oid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n$", re.M)
BATCH_URL = "https://github.com/microsoft/AEC-Challenge.git/info/lfs/objects/batch"
STATUS_LOCK = threading.Lock()
TEST_DIRS = (
    "datasets/test_set/",
    "datasets/test_set_icassp2022/",
    "datasets/test_set_icassp2023/",
    "datasets/test_set_interspeech2021/",
    "datasets/blind_test_set/",
    "datasets/blind_test_set_icassp2022/",
    "datasets/blind_test_set_icassp2023/",
    "datasets/blind_test_set_interspeech2021/",
)


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record(status_path: Path, entry: dict, status: str, **fields: object) -> None:
    row = {"time": now(), "path": entry["path"], "status": status, **fields}
    with STATUS_LOCK, status_path.open("a", encoding="utf-8") as target:
        target.write(json.dumps(row, ensure_ascii=False) + "\n")
        target.flush()


def collect_pointers(index_root: Path) -> list[dict]:
    datasets = index_root / "datasets"
    entries = []
    for path in datasets.rglob("*.wav"):
        relative = path.relative_to(index_root).as_posix()
        if not relative.startswith(TEST_DIRS):
            continue
        content = path.read_bytes()
        if not content.startswith(POINTER_PREFIX):
            continue
        match = POINTER_RE.search(content)
        if not match:
            raise ValueError(f"invalid LFS pointer: {relative}")
        entries.append({"path": relative, "oid": match.group(1).decode(), "size": int(match.group(2))})
    return sorted(entries, key=lambda item: item["path"])


def fetch_actions(entries: list[dict], session: requests.Session) -> dict[str, dict]:
    response = session.post(
        BATCH_URL,
        headers={"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"},
        json={"operation": "download", "transfers": ["basic"], "objects": [{"oid": e["oid"], "size": e["size"]} for e in entries]},
        timeout=60,
    )
    response.raise_for_status()
    result = {}
    for obj in response.json().get("objects", []):
        if obj.get("error"):
            raise RuntimeError(f"LFS object unavailable: {obj['oid']} {obj['error']}")
        result[obj["oid"]] = obj["actions"]["download"]
    return result


def download_one(entry: dict, action: dict, dest_root: Path, status_path: Path, session: requests.Session) -> bool:
    destination = dest_root / entry["path"].removeprefix("datasets/")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    if destination.exists():
        if destination.stat().st_size == entry["size"] and sha256_file(destination) == entry["oid"]:
            record(status_path, entry, "already-complete", bytes=entry["size"], sha256=entry["oid"])
            return True
        record(status_path, entry, "destination-mismatch", bytes=destination.stat().st_size)
        return False

    offset = partial.stat().st_size if partial.exists() else 0
    if offset > entry["size"]:
        record(status_path, entry, "partial-size-conflict", bytes=offset, expected_size=entry["size"])
        return False

    current_action = action
    for attempt in range(5):
        headers = dict(current_action.get("header", {}))
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with session.get(current_action["href"], headers=headers, stream=True, timeout=(30, 300)) as response:
                if response.status_code in (401, 403):
                    raise PermissionError(f"expired LFS action: HTTP {response.status_code}")
                if offset and response.status_code != 206:
                    raise RuntimeError(f"HTTP {response.status_code}, range resume rejected")
                if not offset and response.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {response.status_code}")
                with partial.open("ab" if offset else "wb") as target:
                    for block in response.iter_content(2 * 1024 * 1024):
                        if block:
                            target.write(block)
            actual_size = partial.stat().st_size
            if actual_size != entry["size"]:
                offset = actual_size
                record(status_path, entry, "partial", bytes=actual_size, expected_size=entry["size"])
                current_action = fetch_actions([entry], session)[entry["oid"]]
                continue
            actual_hash = sha256_file(partial)
            if actual_hash != entry["oid"]:
                record(status_path, entry, "sha256-mismatch", bytes=actual_size, sha256=actual_hash)
                return False
            partial.replace(destination)
            record(status_path, entry, "complete", bytes=actual_size, sha256=actual_hash)
            return True
        except Exception as error:
            record(status_path, entry, "retry", attempt=attempt + 1, bytes=partial.stat().st_size if partial.exists() else 0, error=str(error))
            if attempt == 4:
                return False
            time.sleep(2 * (attempt + 1))
            current_action = fetch_actions([entry], session)[entry["oid"]]
            offset = partial.stat().st_size if partial.exists() else 0
    return False


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    data_root = Path(os.environ.get("MAPOC_DATA", repo_root / "data")).resolve()
    index_root = data_root / "raw" / "aec-challenge" / "source-index"
    dest_root = data_root / "raw" / "aec-challenge" / "audio-only"
    download_root = data_root / "downloads"
    status_path = download_root / "aec-test.status.jsonl"
    selection_path = download_root / "aec-test.selection.json"
    if not index_root.is_dir():
        print(f"missing AEC Challenge pointer index: {index_root}", file=sys.stderr)
        return 2

    entries = collect_pointers(index_root)
    selection = {
        "dataset": "Microsoft AEC Challenge",
        "split": [path.rstrip("/") for path in TEST_DIRS],
        "license": "Original upstream component licenses; review README/data terms",
        "license_class": "unknown_mixed_upstream_user-authorized-download",
        "training_data_included": False,
        "audio_file_count": len(entries),
        "expected_bytes": sum(entry["size"] for entry in entries),
        "paths": [entry["path"] for entry in entries],
    }
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (dest_root / "LICENSE_SOURCE.txt").parent.mkdir(parents=True, exist_ok=True)
    for name in ("LICENSE", "datasets/README.md"):
        source = index_root / name
        if source.exists():
            destination = dest_root / ("LICENSE_SOURCE.txt" if name == "LICENSE" else "DATASETS_README.md")
            destination.write_bytes(source.read_bytes())

    session = requests.Session()
    session.headers.update({"User-Agent": "MicArrayNoiseSuppression-AECDownloader/1.0"})
    completed = 0
    failed = []
    for start in range(0, len(entries), 50):
        batch = entries[start:start + 50]
        try:
            actions = fetch_actions(batch, session)
        except Exception as error:
            print(f"LFS batch failed at {start}: {error}", file=sys.stderr, flush=True)
            return 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(download_one, entry, actions[entry["oid"]], dest_root, status_path, session) for entry in batch]
            for entry, job in zip(batch, jobs):
                if job.result():
                    completed += 1
                else:
                    failed.append(entry["path"])
        print(f"processed={min(start + len(batch), len(entries))}/{len(entries)} completed={completed} failed={len(failed)}", flush=True)

    print(f"selected={len(entries)} expected_bytes={selection['expected_bytes']} completed={completed} failed={len(failed)}")
    for path in failed:
        print(f"FAILED {path}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
