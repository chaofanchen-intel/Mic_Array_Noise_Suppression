"""Unified dataset manifest (research report v2 §4.7, plus review additions).

One JSONL line per item. Paths are relative to the data root (``$MAPOC_DATA``),
so a manifest can be rebuilt on another machine and checked by sha256.

The manifest is the only contract between dataset adapters, runners
(Python prototypes or the C++ ``mapoc_run``) and evaluators. Phase-2 fields
(capture_chain, render_ref_source, clock drift, calibration profile) are
already present so that replay/re-record E2E data can use the same evaluator.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

REAL_OR_SIM = ("real", "official_sim", "derived_semi_synthetic", "synthetic")
SYNC = ("sample_synchronous", "approximate", "unknown")
CAPTURE_CHAIN = ("offline_file", "alsa_raw", "replay_rerecord")
RENDER_REF_SOURCE = ("dataset_loopback", "synthetic", "sof_loopback", "none")
# Results on anything other than commercial_ok must be labelled "不可商用 / 许可未确认" (report v3 §4.6).
LICENSE_CLASS = ("commercial_ok", "non_commercial", "unknown")

# Reference signals an evaluator may ask for. Each is a path to a WAV file
# (time-aligned with ``mic`` unless noted), or a JSON/CSV for doa/transcript.
REFERENCE_KEYS = (
    "clean_target",      # target speech component at the reference mic(s) (dry or direct+early, see target_def)
    "close_talk",        # close-talk / headset recording (approximately aligned)
    "echo_truth",        # echo component at the mics (M ch)
    "near_truth",        # near-end component actually mixed in (M ch), AEC tracks
    "noise_truth",       # noise component (M ch)
    "render_ref",        # loudspeaker reference / loopback (R ch)
    "doa_truth",         # JSON: per-frame or static source directions in the array frame
    "transcript",        # text
    "activity",          # JSON/CSV: VAD / double-talk segmentation
)


def data_root() -> Path:
    return Path(os.environ.get("MAPOC_DATA", Path(__file__).resolve().parents[2] / "data"))


@dataclass
class Item:
    # identity / provenance
    dataset: str
    release: str
    split: str
    item_id: str
    license: str
    real_or_sim: str
    # audio
    mic: str                                  # path to M-channel WAV (relative to data root)
    native_fs: int
    runner_fs: int
    license_class: str = "unknown"            # commercial_ok | non_commercial | unknown
    resampler: str = "none"                   # e.g. "soxr_vhq" when runner_fs != native_fs
    # array
    array_id: str = ""
    num_mics: int = 0
    channel_ids: list[int] = field(default_factory=list)   # channel ids in the original release
    mic_xyz_m: list[list[float]] | None = None             # None when the release has no geometry
    coord_frame: str = "array_centroid_xfront_zup"
    aperture_m: float | None = None
    sync: str = "sample_synchronous"
    sync_tolerance_ms: float | None = None
    # AEC topology
    num_refs: int = 0                         # R
    # truth / conditions
    references: dict[str, str] = field(default_factory=dict)
    target_def: str | None = None             # e.g. "dry_source", "direct+early50ms@ref_mic0"
    ref_mic: int | None = None
    conditions: dict = field(default_factory=dict)  # noise_type, snr_db, ser_db, rt60_s, moving_source, num_sources, ...
    group: dict = field(default_factory=dict)       # speaker / room / session / device -> used for grouped bootstrap
    # integrity
    sha256: dict[str, str] = field(default_factory=dict)
    download_date: str | None = None
    seed: int | None = None                   # derived / synthetic items
    # Phase 2 (reserved; constant for the current offline stage)
    capture_chain: str = "offline_file"
    render_ref_source: str = "none"
    clock_drift_ppm: float | None = None
    playback_capture_offset_samples: int | None = None
    calibration_profile_id: str | None = None

    def validate(self) -> None:
        errs = []
        if self.real_or_sim not in REAL_OR_SIM:
            errs.append(f"real_or_sim={self.real_or_sim!r} not in {REAL_OR_SIM}")
        if self.license_class not in LICENSE_CLASS:
            errs.append(f"license_class={self.license_class!r} not in {LICENSE_CLASS}")
        if self.sync not in SYNC:
            errs.append(f"sync={self.sync!r}")
        if self.capture_chain not in CAPTURE_CHAIN:
            errs.append(f"capture_chain={self.capture_chain!r}")
        if self.render_ref_source not in RENDER_REF_SOURCE:
            errs.append(f"render_ref_source={self.render_ref_source!r}")
        for k in self.references:
            if k not in REFERENCE_KEYS:
                errs.append(f"unknown reference key {k!r}")
        if self.num_mics <= 0:
            errs.append("num_mics must be > 0")
        if self.mic_xyz_m is not None and len(self.mic_xyz_m) != self.num_mics:
            errs.append(f"mic_xyz_m has {len(self.mic_xyz_m)} rows, num_mics={self.num_mics}")
        if self.channel_ids and len(self.channel_ids) != self.num_mics:
            errs.append("channel_ids length != num_mics")
        if self.num_refs > 0 and "render_ref" not in self.references:
            errs.append("num_refs > 0 but no render_ref reference")
        if self.runner_fs != self.native_fs and self.resampler == "none":
            errs.append("runner_fs != native_fs requires an explicit resampler")
        if self.runner_fs > self.native_fs:
            # upsampled data may be used for functional/perf tests only (report §4.4)
            self.conditions.setdefault("upsampled", True)
        if errs:
            raise ValueError(f"{self.dataset}/{self.item_id}: " + "; ".join(errs))

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.split}/{self.item_id}"

    def path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else data_root() / p

    def has(self, ref: str) -> bool:
        return ref in self.references


def write_manifest(items: Iterable[Item], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for it in items:
            it.validate()
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_manifest(path: str | Path) -> Iterator[Item]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                it = Item(**json.loads(line))
                it.validate()
                yield it
