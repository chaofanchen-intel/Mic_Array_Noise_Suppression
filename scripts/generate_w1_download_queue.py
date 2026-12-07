#!/usr/bin/env python3
"""Build a resumable queue from official Zenodo record metadata."""
from __future__ import annotations

import json
import html
import re
from pathlib import Path

import requests

RECORD_SPECS = (
    {
        "record": 8122551,
        "dataset": "dipco",
        "license_class": "CDLA-Permissive-1.0_pending_compliance",
        "include": {"DipCo.tgz"},
    },
    {
        "record": 3630471,
        "dataset": "locata",
        "license_class": "ODC-By-1.0_pending_compliance",
        "include": {"dev.zip", "eval.zip"},
    },
    {
        "record": 23735039,
        "dataset": "starss23",
        "license_class": "MIT_pending_compliance",
        "include": {"mic_dev.zip", "mic_eval.zip"},
    },
    {
        "record": 23571516,
        "dataset": "chime3-backgrounds",
        "license_class": "CC-BY-4.0_pending_compliance",
        "prefix": "CHiME3-backgrounds.tar.part-",
    },
    {
        "record": 6576203,
        "dataset": "dechorate",
        "license_class": "CC-BY-4.0_pending_compliance",
        "include": {"dEchorate_rirs_gzip7.hdf5", "dEchorate_database.csv", "dEchorate_echo_notes.pkl"},
    },
    {
        "record": 1227121,
        "dataset": "demand",
        "license_class": "unknown_conflict_user-authorized-download",
        "pattern": re.compile(r"^.+_(16k|48k)\.zip$"),
        "authorization_note": "Record metadata says CC BY 4.0; record description says CC BY-SA 3.0.",
    },
)


def selected(spec: dict, key: str) -> bool:
    if "include" in spec:
        return key in spec["include"]
    if "prefix" in spec:
        return key.startswith(spec["prefix"])
    if "pattern" in spec:
        return bool(spec["pattern"].match(key))
    return False


def remote_size(session: requests.Session, url: str) -> int:
    response = session.get(
        url,
        headers={"Range": "bytes=0-0"},
        allow_redirects=True,
        stream=True,
        timeout=60,
    )
    try:
        response.raise_for_status()
        content_range = response.headers.get("Content-Range", "")
        match = re.match(r"^bytes \d+-\d+/(\d+)$", content_range)
        if match:
            return int(match.group(1))
        length = response.headers.get("Content-Length")
        if length:
            return int(length)
        raise RuntimeError(f"server did not report size for {url}")
    finally:
        response.close()


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    output_path = repo_root / "data" / "downloads" / "w1-audio-followup.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    downloads = []
    session = requests.Session()
    session.headers.update({"User-Agent": "MicArrayNoiseSuppression-W1-downloader/1.0"})
    primary_queue_path = output_path.parent / "zenodo-audio.json"
    primary_keys = set()
    if primary_queue_path.exists():
        with primary_queue_path.open(encoding="utf-8") as source:
            primary_queue = json.load(source)
        primary_keys = {(item["dataset"], item["filename"]) for item in primary_queue["downloads"]}

    if output_path.exists():
        with output_path.open(encoding="utf-8") as source:
            cached_queue = json.load(source)
        downloads = [
            item for item in cached_queue["downloads"]
            if (item["dataset"], item["filename"]) not in primary_keys
        ]
        mird_base = "https://www.iks.rwth-aachen.de/fileadmin/user_upload/downloads/forschung/tools-downloads/Impulse_response_Acoustic_Lab_Bar-Ilan_University__Reverberation_{reverb}s__{spacing}.zip"
        mird_spacings = ("3-3-3-8-3-3-3", "4-4-4-8-4-4-4", "8-8-8-8-8-8-8")
        existing_keys = {(item["dataset"], item["filename"]) for item in downloads}
        for reverb in ("0.160", "0.360", "0.610"):
            for spacing in mird_spacings:
                url = mird_base.format(reverb=reverb, spacing=spacing)
                filename = url.rsplit("/", 1)[-1]
                if ("mird", filename) in existing_keys:
                    continue
                downloads.append({
                    "dataset": "mird",
                    "filename": filename,
                    "expected_size": None,
                    "expected_md5": None,
                    "license": "UNDECLARED",
                    "license_class": "unknown_user-authorized-download",
                    "authorization_note": "Official page has no license; download explicitly requested by user. HTTP source may be unreachable from this host.",
                    "source": "https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/multi-channel-impulse-response-database/",
                    "url": url,
                })
        queue = {"max_workers": 3, "downloads": downloads}
        output_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        known_bytes = sum(item.get("expected_size") or 0 for item in downloads)
        print(f"queue={output_path} files={len(downloads)} known_bytes={known_bytes}")
        return 0

    for spec in RECORD_SPECS:
        record_id = spec["record"]
        response = session.get(f"https://zenodo.org/api/records/{record_id}", timeout=60)
        response.raise_for_status()
        record = response.json()
        for file in record["files"]:
            if not selected(spec, file["key"]):
                continue
            if (spec["dataset"], file["key"]) in primary_keys:
                continue
            checksum = file.get("checksum", "")
            md5 = checksum.removeprefix("md5:") if checksum.startswith("md5:") else None
            downloads.append({
                "dataset": spec["dataset"],
                "filename": file["key"],
                "expected_size": file["size"],
                "expected_md5": md5,
                "license": record.get("metadata", {}).get("license", {}).get("id", "UNVERIFIED"),
                "license_class": spec["license_class"],
                "authorization_note": spec.get("authorization_note", ""),
                "source": record.get("links", {}).get("self_html", f"https://zenodo.org/records/{record_id}"),
                "url": file["links"]["self"],
            })

    smard_url = "https://www.es.aau.dk/research/audio-analysis-lab/smard/download"
    smard_response = session.get(smard_url, timeout=60)
    smard_response.raise_for_status()
    smard_html = html.unescape(smard_response.text)
    smard_links = sorted(set(re.findall(
        r"https://shares01\.portal\.aau\.dk/smard/data/(\d{4}(?:_estimated_ir)?\.zip)",
        smard_html,
    )))
    for filename in smard_links:
        configuration = filename.split("_", 1)[0].split(".", 1)[0]
        if len(configuration) != 4 or configuration[2] != "2":
            continue
        url = f"https://shares01.portal.aau.dk/smard/data/{filename}"
        downloads.append({
            "dataset": "smard",
            "filename": filename,
            "expected_size": remote_size(session, url),
            "expected_md5": None,
            "license": "UNDECLARED",
            "license_class": "unknown_user-authorized-download",
            "authorization_note": "Official site has no dataset license statement; download explicitly requested by user.",
            "source": smard_url,
            "url": url,
        })

    mird_url = "https://www.iks.rwth-aachen.de/fileadmin/user_upload/downloads/forschung/tools-downloads/Impulse_response_Acoustic_Lab_Bar-Ilan_University__Reverberation_{reverb}s__{spacing}.zip"
    mird_spacings = ("3-3-3-8-3-3-3", "4-4-4-8-4-4-4", "8-8-8-8-8-8-8")
    for reverb in ("0.160", "0.360", "0.610"):
        for spacing in mird_spacings:
            url = mird_url.format(reverb=reverb, spacing=spacing)
            downloads.append({
                "dataset": "mird",
                "filename": url.rsplit("/", 1)[-1],
                "expected_size": None,
                "expected_md5": None,
                "license": "UNDECLARED",
                "license_class": "unknown_user-authorized-download",
                "authorization_note": "Official page has no license; download explicitly requested by user. HTTP source may be unreachable from this host.",
                "source": "https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/multi-channel-impulse-response-database/",
                "url": url,
            })

    direct_specs = (
        {
            "dataset": "dns-challenge",
            "filename": "V5_dev_testset.zip",
            "url": "https://dnschallengepublic.blob.core.windows.net/dns5archive/V5_dev_testset.zip",
            "license": "Composite upstream licenses; test split only",
            "license_class": "unknown_mixed_upstream_user-authorized-download",
            "authorization_note": "Not the 550 GB training archive; component licenses still need review.",
            "source": "https://github.com/microsoft/DNS-Challenge",
        },
        {
            "dataset": "ami",
            "filename": "ami_public_manual_1.6.2.zip",
            "url": "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip",
            "license": "CC-BY-4.0",
            "license_class": "commercial_candidate_pending_compliance",
            "authorization_note": "Manual annotations/transcriptions only; array audio is obtained separately via the official chooser.",
            "source": "https://groups.inf.ed.ac.uk/ami/download",
        },
        {
            "dataset": "vctk",
            "filename": "VCTK-Corpus-0.92.zip",
            "url": "https://datashare.ed.ac.uk/download/DS_10283_3443.zip?v=1f71e8e688e2859091bd62b9c8bdd17a",
            "license": "DataShare README/license: CC-BY-4.0; Microsoft DNS README: ODC-By 1.0",
            "license_class": "unknown_conflict_user-authorized-download",
            "authorization_note": "Public clean 48 kHz source for deterministic SYN evaluation; no model training. License metadata differs between primary record and DNS bundle.",
            "source": "https://datashare.ed.ac.uk/handle/10283/3443",
        },
        {
            "dataset": "musan",
            "filename": "musan.tar.gz",
            "url": "https://openslr.trmal.net/resources/17/musan.tar.gz",
            "license": "CC-BY-4.0",
            "license_class": "commercial_candidate_pending_compliance",
            "authorization_note": "Audio-only SYN noise/speech source; not a model training corpus in this task.",
            "source": "https://www.openslr.org/17/",
        },
    )
    for spec in direct_specs:
        downloads.append({
            **spec,
            "expected_size": remote_size(session, spec["url"]),
            "expected_md5": None,
        })

    queue = {"max_workers": 3, "downloads": downloads}
    output_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"queue={output_path} files={len(downloads)} bytes={sum(item['expected_size'] for item in downloads)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
