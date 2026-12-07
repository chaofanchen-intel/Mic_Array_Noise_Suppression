#!/usr/bin/env python3
"""Download EasyCom evaluation-session audio and its minimal annotations via Git LFS."""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import re
import sys
import threading
import time
from pathlib import Path

import requests

POINTER_VERSION = "version https://git-lfs.github.com/spec/v1"
POINTER_RE = re.compile(r"^oid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n$", re.M)
STATUS_LOCK = threading.Lock()
BATCH_URL = "https://github.com/facebookresearch/EasyComDataset.git/info/lfs/objects/batch"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record(status_path: Path, entry: dict, status: str, **fields: object) -> None:
    item = {"time": utc_now(), "path": entry["path"], "status": status, **fields}
    with STATUS_LOCK, status_path.open("a", encoding="utf-8") as target:
        target.write(json.dumps(item, ensure_ascii=False) + "\n")
        target.flush()


def parse_pointer(path: Path, relative: str) -> dict:
    raw_contents = path.read_bytes()
    version_prefix = POINTER_VERSION.encode("ascii")
    if not raw_contents.startswith(version_prefix):
        return {"path": relative, "source": "git", "source_path": path}
    contents = raw_contents.decode("ascii")
    match = POINTER_RE.search(contents)
    if not match:
        raise ValueError(f"invalid Git LFS pointer: {relative}")
    return {
        "path": relative,
        "source": "lfs",
        "oid": match.group(1),
        "size": int(match.group(2)),
        "source_path": path,
    }


def selected_path(path: str) -> bool:
    if path == "LICENSE" or path == "README.md":
        return True
    if path.startswith("Calibration/Array Transfer Functions/"):
        return path.endswith("Device_ATFs.h5")
    for session in ("10", "11"):
        prefixes = (
            f"Main/Glasses_Microphone_Array_Audio/Session_{session}/",
            f"Main/Close_Microphone_Audio/Session_{session}/",
            f"Main/Speech_Transcriptions/Session_{session}/",
            f"Main/Metadata/Session_{session}.",
        )
        if path.startswith(prefixes):
            return True
    return False


def load_entries(index_root: Path) -> list[dict]:
    entries = []
    for path in index_root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(index_root).as_posix()
        if selected_path(relative):
            entries.append(parse_pointer(path, relative))
    return sorted(entries, key=lambda entry: entry["path"])


def get_actions(entries: list[dict], session: requests.Session) -> dict[str, dict]:
    actions = {}
    lfs_entries = [entry for entry in entries if entry["source"] == "lfs"]
    for start in range(0, len(lfs_entries), 50):
        subset = lfs_entries[start:start + 50]
        response = session.post(
            BATCH_URL,
            headers={"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"},
            json={
                "operation": "download",
                "transfers": ["basic"],
                "objects": [{"oid": entry["oid"], "size": entry["size"]} for entry in subset],
            },
            timeout=60,
        )
        response.raise_for_status()
        objects = response.json().get("objects", [])
        for item in objects:
            if item.get("error"):
                raise RuntimeError(f"Git LFS object {item.get('oid')} unavailable: {item['error']}")
            actions[item["oid"]] = item["actions"]["download"]
    return actions


def download_lfs(entry: dict, action: dict, destination: Path, status_path: Path, session: requests.Session) -> bool:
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
    for attempt in range(4):
        headers = dict(current_action.get("header", {}))
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with session.get(current_action["href"], headers=headers, stream=True, timeout=(30, 300)) as response:
                if response.status_code in (401, 403):
                    refreshed = get_actions([entry], session).get(entry["oid"])
                    if not refreshed:
                        response.raise_for_status()
                    current_action = refreshed
                    continue
                if offset and response.status_code != 206:
                    raise RuntimeError(f"HTTP {response.status_code}; server did not resume at byte {offset}")
                if not offset and response.status_code not in (200, 206):
                    response.raise_for_status()
                mode = "ab" if offset else "wb"
                with partial.open(mode) as target:
                    for block in response.iter_content(2 * 1024 * 1024):
                        if block:
                            target.write(block)
            actual_size = partial.stat().st_size
            if actual_size == entry["size"]:
                actual_hash = sha256_file(partial)
                if actual_hash != entry["oid"]:
                    record(status_path, entry, "sha256-mismatch", bytes=actual_size, sha256=actual_hash)
                    return False
                partial.replace(destination)
                record(status_path, entry, "complete", bytes=actual_size, sha256=actual_hash)
                return True
            offset = actual_size
            record(status_path, entry, "partial", bytes=actual_size, expected_size=entry["size"])
            if attempt < 3:
                time.sleep(2 * (attempt + 1))
                current_action = get_actions([entry], session)[entry["oid"]]
        except Exception as error:
            record(status_path, entry, "retry", attempt=attempt + 1, bytes=partial.stat().st_size if partial.exists() else 0, error=str(error))
            if attempt == 3:
                return False
            time.sleep(2 * (attempt + 1))
            current_action = get_actions([entry], session)[entry["oid"]]
    return False


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    data_root = Path(__import__("os").environ.get("MAPOC_DATA", repo_root / "data")).resolve()
    index_root = data_root / "raw" / "easycom" / "source-index"
    output_root = data_root / "raw" / "easycom" / "audio-only"
    status_path = data_root / "downloads" / "easycom-test.status.jsonl"
    queue_path = data_root / "downloads" / "easycom-test.selection.json"
    if not index_root.is_dir():
        print(f"missing EasyCom pointer index: {index_root}", file=sys.stderr)
        return 2

    entries = load_entries(index_root)
    for entry in entries:
        if entry["source"] == "lfs":
            entry["license"] = "CC-BY-NC-4.0"
            entry["license_class"] = "non_commercial"
        else:
            entry["license"] = "CC-BY-NC-4.0"
            entry["license_class"] = "non_commercial"
    selection = {
        "dataset": "EasyCom v1.0.0",
        "split": "evaluation/test sessions 10 and 11",
        "license": "CC-BY-NC-4.0 (user requested download; internal-research-only classification)",
        "includes_video": False,
        "includes": [entry["path"] for entry in entries],
        "expected_bytes": sum(entry.get("size", entry["source_path"].stat().st_size) for entry in entries),
    }
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    queue_path.write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    session = requests.Session()
    session.headers.update({"User-Agent": "MicArrayNoiseSuppression-EasyComDownloader/1.0"})
    try:
        actions = get_actions(entries, session)
    except Exception as error:
        print(f"failed to get Git LFS download actions: {error}", file=sys.stderr)
        return 1

    failed = []
    lfs_entries = [entry for entry in entries if entry["source"] == "lfs"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        jobs = []
        for entry in lfs_entries:
            destination = output_root / entry["path"]
            jobs.append(pool.submit(download_lfs, entry, actions[entry["oid"]], destination, status_path, session))
        for entry, job in zip(lfs_entries, jobs):
            if not job.result():
                failed.append(entry["path"])

    # The source clone contains the small text annotation and license files; copy only selected paths.
    for entry in entries:
        if entry["source"] != "git":
            continue
        destination = output_root / entry["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            destination.write_bytes(entry["source_path"].read_bytes())

    print(f"selected={len(entries)} lfs={len(lfs_entries)} bytes={selection['expected_bytes']} failed={len(failed)}")
    for path in failed:
        print(f"FAILED {path}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
