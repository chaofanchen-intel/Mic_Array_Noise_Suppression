#!/usr/bin/env python3
"""Resumable background downloader for explicitly listed audio data assets."""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path


STATUS_LOCK = threading.Lock()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record_status(path: Path, entry: dict, status: str, **details: object) -> None:
    record = {
        "time": utc_now(),
        "dataset": entry["dataset"],
        "file": entry["filename"],
        "status": status,
        **details,
    }
    with STATUS_LOCK, path.open("a", encoding="utf-8") as target:
        target.write(json.dumps(record, ensure_ascii=False) + "\n")
        target.flush()


def download_one(entry: dict, data_root: Path, log_root: Path, status_path: Path) -> bool:
    filename = Path(entry["filename"])
    if filename.name != str(filename):
        record_status(status_path, entry, "rejected", reason="filename must be a basename")
        return False

    destination = data_root / "raw" / entry["dataset"] / filename
    partial = destination.with_name(destination.name + ".partial")
    log_path = log_root / f"{entry['dataset']}__{filename.name}.log"
    expected_size = entry.get("expected_size")
    destination.parent.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        actual_size = destination.stat().st_size
        if expected_size is None or actual_size == expected_size:
            record_status(status_path, entry, "already-complete", bytes=actual_size)
            return True
        record_status(status_path, entry, "size-conflict", bytes=actual_size, expected_size=expected_size)
        return False

    if partial.exists() and expected_size is not None and partial.stat().st_size > expected_size:
        record_status(status_path, entry, "partial-size-conflict", bytes=partial.stat().st_size, expected_size=expected_size)
        return False

    command = [
        "curl", "--fail", "--location", "--silent", "--show-error",
        "--retry", "12", "--retry-all-errors", "--retry-delay", "30",
        "--connect-timeout", "60", "--speed-time", "300", "--speed-limit", "1024",
        "--continue-at", "-", "--output", str(partial), entry["url"],
    ]
    record_status(status_path, entry, "started", partial=str(partial), bytes_before=partial.stat().st_size if partial.exists() else 0)
    with log_path.open("ab") as log:
        log.write(f"\n[{utc_now()}] start {entry['dataset']}/{filename}\n".encode())
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)

    actual_size = partial.stat().st_size if partial.exists() else 0
    if result.returncode != 0:
        record_status(status_path, entry, "curl-failed", returncode=result.returncode, bytes=actual_size)
        return False
    if expected_size is not None and actual_size != expected_size:
        record_status(status_path, entry, "size-mismatch", bytes=actual_size, expected_size=expected_size)
        return False

    actual_sha256 = sha256_file(partial)
    expected_sha256 = entry.get("expected_sha256")
    if expected_sha256 and actual_sha256.lower() != expected_sha256.lower():
        record_status(status_path, entry, "sha256-mismatch", bytes=actual_size, sha256=actual_sha256)
        return False
    actual_md5 = None
    if entry.get("expected_md5"):
        digest = hashlib.md5()
        with partial.open("rb") as source:
            for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(block)
        actual_md5 = digest.hexdigest()
        if actual_md5.lower() != entry["expected_md5"].lower():
            record_status(status_path, entry, "md5-mismatch", bytes=actual_size, sha256=actual_sha256, md5=actual_md5)
            return False

    partial.replace(destination)
    record_status(status_path, entry, "complete", bytes=actual_size, sha256=actual_sha256, md5=actual_md5)
    return True


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {Path(sys.argv[0]).name} QUEUE.json", file=sys.stderr)
        return 2

    queue_path = Path(sys.argv[1]).resolve()
    with queue_path.open(encoding="utf-8") as source:
        queue = json.load(source)
    repo_root = Path(__file__).resolve().parents[1]
    data_root = Path(os.environ.get("MAPOC_DATA", repo_root / "data")).resolve()
    log_root = data_root / "downloads" / "logs"
    status_path = data_root / "downloads" / f"{queue_path.stem}.status.jsonl"
    lock_path = data_root / "downloads" / f"{queue_path.stem}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with lock_path.open("w") as lock_file:
        try:
            import fcntl
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"queue already running: {queue_path.name}", file=sys.stderr)
            return 3

        max_workers = max(1, int(queue.get("max_workers", 2)))
        outcomes = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            jobs = [pool.submit(download_one, entry, data_root, log_root, status_path) for entry in queue["downloads"]]
            for job in concurrent.futures.as_completed(jobs):
                outcomes.append(job.result())
        print(f"queue={queue_path.name} complete={sum(outcomes)} failed={len(outcomes) - sum(outcomes)}")
        return 0 if all(outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
