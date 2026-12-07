#!/usr/bin/env python3
"""Download only WHAM 48 kHz test-split noise from the official ranged ZIP."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import struct
import sys
import time
import zipfile
import zlib
from collections import Counter
from pathlib import Path

import requests


ARCHIVE_URL = "http://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/high_res_wham.zip"
ARCHIVE_SIZE = 73135167652
ARCHIVE_SOURCE = "https://github.com/sp-uhh/ears_benchmark/blob/main/download_ears_wham.sh"
METADATA_MEMBER = "high_res_wham/high_res_metadata.csv"
EXPECTED_TEST_FILES = 160
EXPECTED_TEST_BYTES = 7529128832
RANGE_CACHE_BYTES = 1024 * 1024
TRANSFER_CHUNK_BYTES = 4 * 1024 * 1024
DATASET = "wham48k-test-noise"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "Accept-Encoding": "identity",
        "User-Agent": "MicArrayNoiseSuppression-W1-downloader/1.0",
    })
    return session


class HttpRangeReader:
    def __init__(self, session: requests.Session) -> None:
        self._session = session
        self._position = 0
        self._cache_start = -1
        self._cache = b""

    def tell(self) -> int:
        return self._position

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            position = offset
        elif whence == 1:
            position = self._position + offset
        elif whence == 2:
            position = ARCHIVE_SIZE + offset
        else:
            raise ValueError(f"unsupported whence: {whence}")
        if not 0 <= position <= ARCHIVE_SIZE:
            raise ValueError(f"seek outside archive: {position}")
        self._position = position
        return position

    def _load_cache(self) -> None:
        self._cache_start = self._position // RANGE_CACHE_BYTES * RANGE_CACHE_BYTES
        end = min(self._cache_start + RANGE_CACHE_BYTES, ARCHIVE_SIZE) - 1
        expected = f"bytes {self._cache_start}-{end}/{ARCHIVE_SIZE}"
        with self._session.get(
            ARCHIVE_URL,
            headers={"Range": f"bytes={self._cache_start}-{end}"},
            stream=True,
            timeout=(20, 120),
        ) as response:
            if response.status_code != 206:
                raise RuntimeError(f"archive range returned HTTP {response.status_code}")
            if response.headers.get("Content-Range") != expected:
                raise RuntimeError(f"unexpected Content-Range: {response.headers.get('Content-Range')}")
            self._cache = response.raw.read(end - self._cache_start + 1)
        if len(self._cache) != end - self._cache_start + 1:
            raise RuntimeError("short read while inspecting remote ZIP index")

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = ARCHIVE_SIZE - self._position
        if size == 0:
            return b""

        chunks = []
        remaining = size
        while remaining:
            cache_end = self._cache_start + len(self._cache)
            if not self._cache_start <= self._position < cache_end:
                self._load_cache()
                cache_end = self._cache_start + len(self._cache)
            cache_offset = self._position - self._cache_start
            take = min(remaining, cache_end - self._position)
            chunks.append(self._cache[cache_offset:cache_offset + take])
            self._position += take
            remaining -= take
        return b"".join(chunks)


def select_test_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    try:
        metadata = archive.read(METADATA_MEMBER).decode("utf-8-sig")
    except KeyError as error:
        raise RuntimeError(f"missing split metadata: {METADATA_MEMBER}") from error

    reader = csv.DictReader(io.StringIO(metadata))
    required = {"Filename", "WHAM! Split"}
    if not reader.fieldnames or not required.issubset(reader.fieldnames):
        raise RuntimeError(f"unexpected split metadata columns: {reader.fieldnames}")

    test_names = [
        row["Filename"]
        for row in reader
        if row.get("WHAM! Split", "").strip().lower() == "test"
    ]
    if len(test_names) != len(set(test_names)):
        raise RuntimeError("duplicate filenames in WHAM test split metadata")

    index = {info.filename: info for info in archive.infolist()}
    members = []
    for filename in sorted(test_names):
        if Path(filename).name != filename:
            raise RuntimeError(f"unsafe archive member name: {filename}")
        member_name = f"high_res_wham/audio/{filename}"
        if member_name not in index:
            raise RuntimeError(f"test member missing from archive: {member_name}")
        members.append(index[member_name])

    total_bytes = sum(info.file_size for info in members)
    if len(members) != EXPECTED_TEST_FILES or total_bytes != EXPECTED_TEST_BYTES:
        raise RuntimeError(
            f"unexpected test split: {len(members)} files, {total_bytes} bytes"
        )
    return members


def member_data_offset(reader: HttpRangeReader, info: zipfile.ZipInfo) -> int:
    reader.seek(info.header_offset)
    header = reader.read(30)
    if len(header) != 30 or header[:4] != b"PK\x03\x04":
        raise RuntimeError(f"invalid local ZIP header for {info.filename}")
    filename_bytes, extra_bytes = struct.unpack_from("<HH", header, 26)
    return info.header_offset + 30 + filename_bytes + extra_bytes


def record_status(status_path: Path, filename: str, status: str, **details: object) -> None:
    record = {
        "time": utc_now(),
        "dataset": DATASET,
        "file": filename,
        "status": status,
        **details,
    }
    with status_path.open("a", encoding="utf-8") as target:
        target.write(json.dumps(record, ensure_ascii=False) + "\n")
        target.flush()


def download_compressed_member(
    session: requests.Session,
    info: zipfile.ZipInfo,
    data_offset: int,
    partial_path: Path,
    status_path: Path,
) -> bool:
    if partial_path.exists() and partial_path.stat().st_size > info.compress_size:
        record_status(
            status_path,
            info.filename,
            "compressed-size-conflict",
            bytes=partial_path.stat().st_size,
            expected_bytes=info.compress_size,
        )
        return False

    for attempt in range(1, 13):
        bytes_before = partial_path.stat().st_size if partial_path.exists() else 0
        if bytes_before == info.compress_size:
            return True

        start = data_offset + bytes_before
        end = data_offset + info.compress_size - 1
        expected_range = f"bytes {start}-{end}/{ARCHIVE_SIZE}"
        record_status(
            status_path,
            info.filename,
            "started" if attempt == 1 else "retrying",
            attempt=attempt,
            compressed_bytes_before=bytes_before,
            compressed_bytes_expected=info.compress_size,
        )

        try:
            with session.get(
                ARCHIVE_URL,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(30, 300),
            ) as response:
                if response.status_code != 206:
                    raise RuntimeError(f"member range returned HTTP {response.status_code}")
                if response.headers.get("Content-Range") != expected_range:
                    raise RuntimeError(f"unexpected Content-Range: {response.headers.get('Content-Range')}")
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise RuntimeError("server applied content encoding to ranged ZIP bytes")
                with partial_path.open("ab") as target:
                    for chunk in response.iter_content(chunk_size=TRANSFER_CHUNK_BYTES):
                        if chunk:
                            target.write(chunk)

            actual_size = partial_path.stat().st_size
            if actual_size != info.compress_size:
                raise RuntimeError(f"short member transfer: {actual_size}/{info.compress_size}")
            return True
        except (OSError, requests.RequestException, RuntimeError) as error:
            actual_size = partial_path.stat().st_size if partial_path.exists() else 0
            record_status(
                status_path,
                info.filename,
                "transfer-error",
                attempt=attempt,
                bytes=actual_size,
                error=str(error)[:300],
            )
            if attempt < 12:
                time.sleep(min(attempt * 5, 60))
    return False


def extract_member(
    info: zipfile.ZipInfo,
    compressed_path: Path,
    output_partial: Path,
) -> tuple[str, int, int]:
    checksum = hashlib.sha256()
    crc32 = 0
    output_size = 0
    decompressor = None
    if info.compress_type == zipfile.ZIP_DEFLATED:
        decompressor = zlib.decompressobj(-15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise RuntimeError(f"unsupported ZIP compression method {info.compress_type}")

    with compressed_path.open("rb") as source, output_partial.open("wb") as target:
        while True:
            compressed = source.read(TRANSFER_CHUNK_BYTES)
            if not compressed:
                break
            output = decompressor.decompress(compressed) if decompressor else compressed
            if output:
                target.write(output)
                checksum.update(output)
                crc32 = zlib.crc32(output, crc32)
                output_size += len(output)
        if decompressor:
            output = decompressor.flush()
            if output:
                target.write(output)
                checksum.update(output)
                crc32 = zlib.crc32(output, crc32)
                output_size += len(output)

    crc32 &= 0xFFFFFFFF
    if output_size != info.file_size:
        raise RuntimeError(f"uncompressed size mismatch: {output_size}/{info.file_size}")
    if crc32 != info.CRC:
        raise RuntimeError(f"CRC-32 mismatch: {crc32:08x}/{info.CRC:08x}")
    return checksum.hexdigest(), output_size, crc32


def verify_existing(path: Path, info: zipfile.ZipInfo) -> tuple[str, int, int] | None:
    if not path.exists():
        return None
    checksum = hashlib.sha256()
    crc32 = 0
    size = 0
    with path.open("rb") as source:
        for block in iter(lambda: source.read(TRANSFER_CHUNK_BYTES), b""):
            checksum.update(block)
            crc32 = zlib.crc32(block, crc32)
            size += len(block)
    crc32 &= 0xFFFFFFFF
    if size != info.file_size or crc32 != info.CRC:
        return None
    return checksum.hexdigest(), size, crc32


def download_member(
    session: requests.Session,
    reader: HttpRangeReader,
    info: zipfile.ZipInfo,
    data_root: Path,
    status_path: Path,
) -> bool:
    filename = Path(info.filename).name
    if filename != info.filename.removeprefix("high_res_wham/audio/"):
        record_status(status_path, info.filename, "rejected", reason="unexpected archive path")
        return False

    output_dir = data_root / "raw" / DATASET / "audio"
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / filename
    output_partial = destination.with_name(destination.name + ".partial")
    compressed_partial = destination.with_name(destination.name + ".zipmember.partial")

    existing = verify_existing(destination, info)
    if existing:
        record_status(status_path, info.filename, "already-complete", bytes=existing[1], sha256=existing[0])
        return True
    if destination.exists():
        record_status(status_path, info.filename, "output-conflict", bytes=destination.stat().st_size)
        return False

    data_offset = member_data_offset(reader, info)
    if not download_compressed_member(session, info, data_offset, compressed_partial, status_path):
        return False

    try:
        sha256, output_size, crc32 = extract_member(info, compressed_partial, output_partial)
        output_partial.replace(destination)
        compressed_partial.unlink()
    except (OSError, RuntimeError, zlib.error) as error:
        record_status(status_path, info.filename, "extract-error", error=str(error)[:300])
        return False

    record_status(
        status_path,
        info.filename,
        "complete",
        bytes=output_size,
        crc32=f"{crc32:08x}",
        sha256=sha256,
    )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="inspect the official test split without downloading audio")
    parser.add_argument("--limit", type=int, help="process only the first N test files")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    repo_root = Path(__file__).resolve().parents[1]
    data_root = Path(os.environ.get("MAPOC_DATA", repo_root / "data")).resolve()
    downloads_dir = data_root / "downloads"
    status_path = downloads_dir / f"{DATASET}.status.jsonl"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (downloads_dir / f"{DATASET}.lock").open("w")
    try:
        import fcntl
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"queue already running: {DATASET}", file=sys.stderr)
        return 3

    with create_session() as session:
        reader = HttpRangeReader(session)
        try:
            with zipfile.ZipFile(reader) as archive:
                all_members = select_test_members(archive)
                members = all_members
                if args.limit:
                    members = members[:args.limit]
                compressed_bytes = sum(info.compress_size for info in members)
                compression_methods = Counter(info.compress_type for info in members)
                print(
                    f"archive_bytes={ARCHIVE_SIZE} test_files={len(members)} "
                    f"uncompressed_bytes={sum(info.file_size for info in members)} "
                    f"compressed_member_bytes={compressed_bytes} "
                    f"compression_methods={dict(compression_methods)}"
                )
                print("sample_members=" + ", ".join(info.filename for info in members[:3]))
                if args.dry_run:
                    return 0

                manifest = {
                    "dataset": DATASET,
                    "source_archive": ARCHIVE_URL,
                    "archive_bytes": ARCHIVE_SIZE,
                    "source_script": ARCHIVE_SOURCE,
                    "split_metadata_member": METADATA_MEMBER,
                    "split": "test",
                    "license": "UNDECLARED for the source archive; EARS-WHAM v2 describes the generated benchmark under CC BY-NC 4.0",
                    "license_class": "unknown_user-authorized-download",
                    "files": [
                        {
                            "filename": Path(info.filename).name,
                            "archive_member": info.filename,
                            "size": info.file_size,
                            "compressed_size": info.compress_size,
                            "crc32": f"{info.CRC:08x}",
                            "compression_method": info.compress_type,
                        }
                        for info in all_members
                    ],
                }
                manifest_path = downloads_dir / f"{DATASET}.manifest.json"
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

                outcomes = [
                    download_member(session, reader, info, data_root, status_path)
                    for info in members
                ]
                complete = sum(outcomes)
                failed = len(outcomes) - complete
                print(f"dataset={DATASET} complete={complete} failed={failed}")
                return 0 if failed == 0 else 1
        except (OSError, requests.RequestException, RuntimeError, zipfile.BadZipFile) as error:
            print(f"download failed: {error}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())