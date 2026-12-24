"""Evaluation protocol freeze (docs/Evaluation_Protocol.md).

The lock file configs/protocol/lock.json pins
  * the manifests of every protocol dataset (sha256 of the .jsonl: item list, truth paths, conditions),
  * the evaluation code and models (metric registry, metric maths, statistics, comparison, DNSMOS model),
  * the protocol document itself.
Every scoring pass records in summary.json whether its manifest and the evaluation code match the lock
(`protocol.manifest_locked`, `protocol.eval_code_match`); results that do not match are not protocol results.
Re-scoring a run with `mapoc eval <run_dir>` refreshes that record.

    python -m mapoc.cli protocol lock      # (re)write the lock -- only when deliberately changing the protocol
    python -m mapoc.cli protocol check     # verify the working tree against the lock
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

from mapoc.audio import sha256_file as _sha
from mapoc.manifest import data_root

REPO = Path(__file__).resolve().parents[2]
LOCK = REPO / "configs" / "protocol" / "lock.json"
EVAL_FILES = ["python/mapoc/eval/registry.py", "python/mapoc/eval/metrics.py", "python/mapoc/eval/stats.py",
              "python/mapoc/eval/compare.py", "python/mapoc/eval/dnsmos.py",
              "python/mapoc/eval/3rdparty/dnsmos/sig_bak_ovr.onnx", "docs/Evaluation_Protocol.md"]
# protocol datasets (docs/Evaluation_Protocol.md §1): test (reported) and dev (tuning only)
MANIFESTS = {
    "test": ["syn_bench_enh_16k", "syn_bench_enh_48k", "syn_bench_aec_16k", "syn_bench_aec_48k",
             "realman_test_sub6_16k", "realman_test_sub6_48k", "locata_dev_dicit", "locata_dev_benchmark2",
             "smard_uca_sub6_16k", "smard_uca_sub6_48k", "aecc_test_icassp2022_16k", "aecc_test_icassp2022_48k",
             "dipco_eval_u03_min2s", "ami_es2008a_array1_min2s", "dns5_dev_test_headset",
             "dns5_dev_test_speakerphone", "starss23_mic_eval_speech",
             # single-channel (1x1) AEC views of the multi-mic AEC sets (§1.5, mapoc.datasets.channel_view)
             "syn_bench_aec_16k_mic0", "syn_bench_aec_48k_mic0", "smard_uca_sub6_16k_mic0", "smard_uca_sub6_48k_mic0",
             "syn_bench_aecn_16k",   # low-SNR echo set for the full chain (amendment 2026-12-13)
             "syn_bench_aeci_16k",   # echo + interfering talker (amendment 2026-12-13 b)
             "syn_bench_aecx_16k", "syn_bench_aecx_16k_mic0"],  # device effects (amendment 2026-12-24)
    "dev": ["syn_dev_enh_16k", "syn_dev_enh_48k", "syn_dev_aec_16k", "syn_dev_aec_48k",
            "syn_dev_aec_16k_mic0", "syn_dev_aec_48k_mic0", "syn_dev_aecn_16k", "syn_dev_aeci_16k",
            "dipco_dev_u03_min2s", "starss23_mic_dev_speech"],
}


def _manifest_path(name: str) -> Path:
    return data_root() / "manifests" / f"{name}.jsonl"


def eval_code_hash() -> str:
    h = hashlib.sha256()
    for f in EVAL_FILES:
        h.update(f.encode()); h.update(_sha(REPO / f).encode())
    return h.hexdigest()


def make_lock() -> dict:
    lock = {"locked": dt.date.today().isoformat(), "eval_code_sha256": eval_code_hash(),
            "eval_files": {f: _sha(REPO / f) for f in EVAL_FILES},
            "manifests": {split: {m: _sha(_manifest_path(m)) for m in ms} for split, ms in MANIFESTS.items()}}
    LOCK.write_text(json.dumps(lock, indent=1) + "\n")
    return lock


def status(manifest: str | None = None) -> dict:
    """Protocol status of the current tree (and of one manifest, by name or path)."""
    if not LOCK.exists():
        return {"locked": None}
    lock = json.loads(LOCK.read_text())
    out = {"locked": lock["locked"], "eval_code_match": eval_code_hash() == lock["eval_code_sha256"]}
    if manifest is not None:
        name = Path(manifest).stem if Path(manifest).suffix else manifest
        split = next((s for s, ms in lock["manifests"].items() if name in ms), None)
        p = Path(manifest) if Path(manifest).suffix else _manifest_path(name)
        out.update(split=split, manifest_locked=bool(split) and p.exists() and _sha(p) == lock["manifests"][split][name])
    return out


def check() -> list[str]:
    if not LOCK.exists():
        return [f"no lock file {LOCK} (run: mapoc protocol lock)"]
    lock = json.loads(LOCK.read_text())
    problems = [f"eval file changed: {f}" for f, h in lock["eval_files"].items() if _sha(REPO / f) != h]
    for f in set(EVAL_FILES) - set(lock["eval_files"]):
        problems.append(f"eval file not in lock: {f}")
    for split, ms in MANIFESTS.items():
        for m in ms:
            p, h = _manifest_path(m), lock["manifests"].get(split, {}).get(m)
            if h is None:
                problems.append(f"{split} manifest not in lock: {m}")
            elif not p.exists():
                problems.append(f"{split} manifest missing: {m}")
            elif _sha(p) != h:
                problems.append(f"{split} manifest changed: {m}")
    return problems
