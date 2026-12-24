"""LibriSpeech (CC BY 4.0, 16 kHz) source lists for the SYN track.

Speakers are split into disjoint 'near' and 'far' pools so near-end and far-end talkers never coincide.
Each pool is further split by speaker into 'dev' (every 4th speaker of the sorted pool, 5 of 20) and 'bench'
(the other 15): tuning uses syn_dev_* only, reported numbers use syn_bench_* (docs/Evaluation_Protocol.md §1.1, no speaker overlap).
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
        rel = lambda fl: "\n".join(str(Path(f).relative_to(data_root())) for f in fl) + "\n"
        (data_root() / "lists" / f"librispeech_{subset}_{role}_rel.txt").write_text(rel(files))
        ss = sorted(s)
        for split, keep in (("dev", lambda i: i % 4 == 0), ("bench", lambda i: i % 4 != 0)):
            sp = {x for i, x in enumerate(ss) if keep(i)}
            fl = [f for f in files if Path(f).parts[-3] in sp]
            q = data_root() / "lists" / f"librispeech_{subset}_{role}_{split}_rel.txt"
            q.write_text(rel(fl))
            out[f"{role}_{split}"] = q
            if role == "far":
                # interfering-talker sets (syn_*_aeci): far pool split again by speaker, first half (sorted, by
                # number) -> echo ('farecho'), rest -> interferer, so target / echo / interferer never share a speaker
                sn = sorted(sp, key=int)
                k = (len(sn) + 1) // 2
                for sub, ids in (("farecho", set(sn[:k])), ("interf", set(sn[k:]))):
                    q2 = data_root() / "lists" / f"librispeech_{subset}_{sub}_{split}_rel.txt"
                    q2.write_text(rel([f for f in fl if Path(f).parts[-3] in ids]))
                    out[f"{sub}_{split}"] = q2
    return out


def split_noise_list(name: str = "musan_noise_background") -> dict[str, Path]:
    """Same dev / bench rule for the noise pool, by recording (every 4th file of the sorted list -> dev)."""
    files = sorted((data_root() / "lists" / f"{name}.txt").read_text().split())
    out = {}
    for split, keep in (("dev", lambda i: i % 4 == 0), ("bench", lambda i: i % 4 != 0)):
        q = data_root() / "lists" / f"{name}_{split}.txt"
        q.write_text("\n".join(f for i, f in enumerate(files) if keep(i)) + "\n")
        out[f"noise_{split}"] = q
    return out


if __name__ == "__main__":
    for k, v in {**make_lists(), **split_noise_list()}.items():
        print(k, v, len(v.read_text().split()))
