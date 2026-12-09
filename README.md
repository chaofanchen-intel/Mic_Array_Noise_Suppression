# PTL 358H Mic Array PoC (NS / DoA / BF / Multi-channel AEC)

Design: `design/` (research report v2, code architecture v2, design review v1, algorithm survey prompt).

## Setup
    uv venv .venv --python 3.12 && source .venv/bin/activate && uv pip install -e ".[dev]"
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
    ./build/mapoc_tests && ./build/mapoc_latency && python -m pytest -q

All third-party C/C++ code is vendored in `cpp/3rdparty/` (SpeexDSP, WebRTC APM + abseil, KISS FFT; licences and
what our wrappers add: `cpp/3rdparty/README.md`), so the build needs no download apart from GoogleTest, which
is optional and used only when it is not installed on the system. `external/` (git-ignored) is only for upgrading the
vendored code and holds the read-only reference repos (`docs/W3_external_sources.md`).

## W3 baselines (evaluation protocol: `docs/W3_eval_protocol.md`)
    python -m mapoc.datasets.librispeech                         # speaker-disjoint dev / bench lists
    python -m mapoc.cli derive syn configs/synth/syn_bench_enh.yaml [--fs 48000]   # also syn_bench_aec, syn_dev_*
    # real-data manifests: docs/datasets/*.md (RealMAN, LOCATA, SMARD, AECC, DiPCo, AMI, DNS 5, STARSS23)
    python -m mapoc.cli protocol check                           # data + eval code match configs/protocol/lock.json
    python scripts/gen_w3_configs.py                             # configs/experiments/w3/*.yaml
    python -m mapoc.cli run configs/experiments/w3/<cfg>.yaml --results results/w3
    python scripts/w3_report.py results/w3 [--by g_array]        # tables
    python -m mapoc.cli compare <run A> <run B>                  # paired deltas, bootstrap CI, win rate
Protocol: `docs/W3_eval_protocol.md`; results: `docs/W3_baseline_results.md`.

## Smoke chain (placeholder algorithms, scores are not results)
    python -m mapoc.datasets.librispeech                       # needs data/raw/librispeech (test-clean)
    python -m mapoc.cli derive syn configs/synth/syn_smoke_enh.yaml
    python -m mapoc.cli derive syn configs/synth/syn_smoke_aec.yaml
    python -m mapoc.cli run configs/experiments/smoke/ns_lsa_16k.yaml
    python -m mapoc.cli report results/*

Layout: `python/mapoc` (manifest, datasets, eval, run, protocol; proto = Python prototypes, see proto/README.md), `cpp/` (core, io, kernels,
modules, pipeline/runner, app/mapoc_run), `configs/` (arrays, synth, experiments), `tests/`.
Data and results live in `data/`, `results/` (git-ignored; `$MAPOC_DATA` overrides the data root).
