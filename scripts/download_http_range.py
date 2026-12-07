#!/usr/bin/env python3
"""Download a single large file in verified HTTP Range chunks."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

import requests

CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--size", required=True, type=int)
    parser.add_argument("--chunk-size", type=int, default=16 * 1024 * 1024)
    args = parser.parse_args()

    destination = args.destination.resolve()
    partial = destination.with_name(destination.name + ".partial")
    chunk_path = partial.with_name(partial.name + ".range")
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        if destination.stat().st_size == args.size:
            print(f"already-complete bytes={args.size}")
            return 0
        raise RuntimeError(f"destination exists with unexpected size: {destination.stat().st_size}")

    offset = partial.stat().st_size if partial.exists() else 0
    if offset > args.size:
        raise RuntimeError(f"partial file is larger than expected: {offset} > {args.size}")

    session = requests.Session()
    session.headers.update({"User-Agent": "MicArrayNoiseSuppression-W1-downloader/1.0"})
    while offset < args.size:
        end = min(offset + args.chunk_size, args.size) - 1
        expected_chunk_size = end - offset + 1
        last_error = None
        for attempt in range(1, 7):
            try:
                with session.get(
                    args.url,
                    headers={"Range": f"bytes={offset}-{end}"},
                    allow_redirects=True,
                    stream=True,
                    timeout=(30, 300),
                ) as response:
                    if response.status_code != 206:
                        raise RuntimeError(f"HTTP {response.status_code}; expected 206")
                    match = CONTENT_RANGE.match(response.headers.get("Content-Range", ""))
                    if not match or tuple(map(int, match.groups())) != (offset, end, args.size):
                        raise RuntimeError(f"unexpected Content-Range: {response.headers.get('Content-Range')!r}")
                    with chunk_path.open("wb") as target:
                        for block in response.iter_content(1024 * 1024):
                            if block:
                                target.write(block)
                actual_chunk_size = chunk_path.stat().st_size
                if actual_chunk_size != expected_chunk_size:
                    raise RuntimeError(f"short chunk: {actual_chunk_size} != {expected_chunk_size}")
                with partial.open("ab") as target, chunk_path.open("rb") as source:
                    shutil.copyfileobj(source, target, 8 * 1024 * 1024)
                chunk_path.unlink()
                offset += actual_chunk_size
                print(f"{utc_now()} bytes={offset}/{args.size}", flush=True)
                break
            except Exception as error:
                last_error = error
                chunk_path.unlink(missing_ok=True)
                if attempt < 6:
                    time.sleep(min(5 * attempt, 30))
        else:
            print(f"{utc_now()} stopped offset={offset} error={last_error}", file=sys.stderr, flush=True)
            return 1

    digest = hashlib.sha256()
    with partial.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    partial.replace(destination)
    print(f"complete bytes={args.size} sha256={digest.hexdigest()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
