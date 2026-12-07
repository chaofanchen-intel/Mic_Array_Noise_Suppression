# PTL 358H Mic Array PoC (NS / DoA / BF / Multi-channel AEC)

Design: `design/` (research report v2, code architecture v2, design review v1, algorithm survey prompt).

## Setup
    uv venv .venv --python 3.12 && source .venv/bin/activate && uv pip install -e ".[dev]"
    cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
    ./build/mapoc_tests && python -m pytest -q

## Smoke chain (placeholder algorithms, scores are not results)
    python -m mapoc.datasets.librispeech                       # needs data/raw/librispeech (test-clean)
    python -m mapoc.cli derive syn configs/synth/syn_smoke_enh.yaml
    python -m mapoc.cli derive syn configs/synth/syn_smoke_aec.yaml
    python -m mapoc.cli run configs/experiments/smoke/ns_lsa_16k.yaml
    python -m mapoc.cli report results/*

Layout: `python/mapoc` (manifest, datasets, eval, run, proto=smoke-only), `cpp/` (core, io, kernels,
modules, pipeline/runner, app/mapoc_run), `configs/` (arrays, synth, experiments), `tests/`.
Data and results live in `data/`, `results/` (git-ignored; `$MAPOC_DATA` overrides the data root).
