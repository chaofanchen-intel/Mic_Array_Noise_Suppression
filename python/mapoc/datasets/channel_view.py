"""Single-channel view of a multi-mic manifest: the C=1, R=1 (1x1) AEC / NS condition on the same recordings.

For every item of <manifest>, mic channel <c> is written as a 1-channel mic.wav, and every reference with one
channel per mic (echo_truth, noise_truth, near_truth, ...) is sliced to the same channel; references that are
not per-mic (render_ref, activity, doa_truth, single-channel targets) keep their original files. Item keys,
conditions and groups are unchanged, so a run on the view pairs item by item with a run on the full manifest
(`mapoc compare`); `array_id` gets the suffix `_mic<c>` and the geometry is the one selected mic.

The metrics are unchanged: on a 1-channel item, erle_mean / near_si_sdr / convergence are the single-mic values.

    python -m mapoc.datasets.channel_view syn_bench_aec_16k smard_uca_sub6_16k --mic 0
        -> manifests/syn_bench_aec_16k_mic0.jsonl, ...; audio under derived/<manifest>_mic0/
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from mapoc.audio import read_wav, sha256_file, write_wav
from mapoc.manifest import Item, data_root, read_manifest, write_manifest


def build(name: str, mic: int = 0) -> Path:
    root = data_root()
    view = f"{name}_mic{mic}"
    items = []
    for it in read_manifest(root / "manifests" / f"{name}.jsonl"):
        if not 0 <= mic < it.num_mics:
            raise ValueError(f"{it.key}: mic {mic} out of range (M={it.num_mics})")
        out = copy.deepcopy(it)
        d = Path("derived") / view / it.item_id
        (root / d).mkdir(parents=True, exist_ok=True)
        x, fs = read_wav(it.path(it.mic))
        write_wav(root / d / "mic.wav", x[[mic]], fs)
        out.mic = str(d / "mic.wav")
        out.sha256 = dict(it.sha256, mic=sha256_file(root / out.mic))
        for k, rel in it.references.items():
            if not rel.endswith(".wav") or k == "render_ref":
                continue
            y, fs_r = read_wav(it.path(rel))
            if y.shape[0] != it.num_mics:      # not one channel per mic (e.g. a single-channel target)
                continue
            write_wav(root / d / f"{k}.wav", y[[mic]], fs_r)
            out.references[k] = str(d / f"{k}.wav")
            out.sha256[k] = sha256_file(root / out.references[k])
        out.release = f"{it.release} [mic {mic} view]"
        out.array_id = f"{it.array_id}_mic{mic}"
        out.num_mics = 1
        out.channel_ids = [it.channel_ids[mic]] if it.channel_ids else []
        out.mic_xyz_m = [it.mic_xyz_m[mic]] if it.mic_xyz_m is not None else None
        out.aperture_m = 0.0 if it.mic_xyz_m is not None else None
        out.ref_mic = 0
        out.conditions = dict(it.conditions, view_of=name, view_mic=mic)
        items.append(out)
    p = root / "manifests" / f"{view}.jsonl"
    print(f"{view}: {write_manifest(items, p)} items -> {p}")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("--mic", type=int, default=0)
    a = ap.parse_args(argv)
    for m in a.manifests:
        build(m, a.mic)


if __name__ == "__main__":
    main()
