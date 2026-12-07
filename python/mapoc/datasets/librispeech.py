"""LibriSpeech (CC BY 4.0, 16 kHz) source lists for the SYN track.

Speakers are split into disjoint 'near' and 'far' pools so near-end and far-end talkers never coincide.
Note: 16 kHz source material is band-limited to 8 kHz; SYN items at 48 kHz built from it are valid for
functional/perf tests only, not for the 48 kHz accuracy leaderboard (use VCTK 48k / RealMAN there).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from mapoc.manifest import data_root


def make_lists(subset: str = "test-clean", seed: int = 0) -> dict[str, Path]:
    root = data_root() / "raw" / "librispeech" / "LibriSpeech" / subset
    spk = sorted(p.name for p in root.iterdir() if p.is_dir())
    rng = np.random.default_rng(seed)
    rng.shuffle(spk)
    half = len(spk) // 2
    out = {}
    for role, s in (("near", spk[:half]), ("far", spk[half:])):
        files = sorted(str(f) for sp in s for f in (root / sp).rglob("*.flac"))
        p = data_root() / "lists" / f"librispeech_{subset}_{role}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(files) + "\n")
        out[role] = p
    return out


if __name__ == "__main__":
    for k, v in make_lists().items():
        print(k, v, len(v.read_text().split()))
