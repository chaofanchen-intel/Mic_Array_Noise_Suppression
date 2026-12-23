# PTL 358H Mic Array PoC (NS / DoA / BF / Multi-channel AEC)

Design: `design/` (research report, algorithm guide, algorithm survey and candidates, cross review).
Results: `docs/W3_baseline_results.md`. Evaluation protocol: `docs/W3_eval_protocol.md`. Third-party code, models and
licences: `docs/W3_external_sources.md`. Data provenance and licences: `docs/W1_Data_Audit_and_Authorization.md`.

Everything below runs from the repo root. `data/`, `results/`, `build/`, `external/` and the model weights in `models/`
are git-ignored; each step says how to re-create them. Steps 1–4 are one-off; step 5 is the experiment loop.

## 1. Environment and build

    uv venv .venv --python 3.12 && source .venv/bin/activate
    uv pip install -e ".[dev,download]"          # numpy, scipy, pesq, onnxruntime (DNSMOS), openvino 2026.5.1, ...
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j

Verified on the local PTL 358H (Ubuntu, system Python 3.14, gcc 15.2, no `uv`, no `ninja`, no `python3.14-venv`;
2026-12-20). A venv made on another machine is not portable (it is tied to its Python version and path), so rebuild
`.venv` and `build/` instead of copying them. What worked here:

    python3.13 -m venv /tmp/pipboot                     # only to get a pip; python3.14 has no ensurepip here
    python3.14 -m venv --without-pip .venv              # python3.14-dev is needed (pesq builds a C extension)
    /tmp/pipboot/bin/pip --python .venv/bin/python install -e ".[dev,download]"
    source .venv/bin/activate
    cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-include cstdint" -DCMAKE_C_FLAGS="-include stdint.h"
    cmake --build build -j16                            # Unix Makefiles; the -include flags are needed with gcc 15
                                                        # (vendored WebRTC code lacks <cstdint>)

On this machine the Intel GPU runtime aborts the process when OpenVINO enumerates the GPU
(`Core().available_devices`; CPU and NPU are fine). Nothing in the pipeline uses the GPU; the tests query the NPU
directly.

The result is the same package versions as the original machine (numpy 2.5.5, scipy, openvino 2026.5.1). All 28 C++ tests,
`mapoc_latency`, `protocol check` and the Python tests pass (101 passed, 13 skipped). Quality metrics of 14 re-run
configs are bit-identical to the original machine; idle timing agrees within about 10 % (NPU runs are faster here).

* C/C++ third-party code is vendored in `cpp/3rdparty/` (SpeexDSP, WebRTC APM + abseil, KISS FFT; licences and what
  our wrappers add: `cpp/3rdparty/README.md`). The build downloads nothing apart from GoogleTest when it is not
  installed on the system.
* OpenVINO (AI modules) comes from the pip wheel in `.venv`, which ships the C++ SDK; CMake finds it there (or pass
  `-DOpenVINO_DIR=...`). Without it the AI modules are skipped with a warning. NPU runs need the Intel NPU driver.
* `scripts/fetch_external.sh` re-creates `external/` (read-only reference repos at the pinned commits); it is needed
  only to upgrade the vendored code (`scripts/vendor_third_party.py`), not to build.

## 2. Models (AI modules)

    python scripts/fetch_models.py               # download the pinned files into models/, verify SHA-256 / SHA-384
    python scripts/fetch_models.py --verify      # verify only

This fetches OMZ DenseUNet LL (IR FP32 / FP16), GTCRN, the Microsoft AEC Challenge 2022 baseline, DTLN-aec (128 and
512 units), the DeepFilterNet3 checkpoint plus the torchDF streaming script, and the RNNoise model (C source, unpacked
to `models/rnnoise/rnnoise_data.c`), with their licence files. RNNoise is compiled only when that file exists, so run
`cmake -B build ...` again after the first fetch.
Licences: `docs/W3_external_sources.md`; models marked ‡ there are research / evaluation only.

DeepFilterNet3 has no streaming ONNX upstream; export it locally (both graphs; about 2 min each). torch and
deepfilternet are not project dependencies, so use a throwaway Python 3.11 environment:

    uv venv -p 3.11 /tmp/dfx/venv
    VIRTUAL_ENV=/tmp/dfx/venv uv pip install torch==2.3.1 torchaudio==2.3.1 deepfilternet==0.5.6 "numpy<2" \
        onnx==1.16.2 onnxruntime==1.18.1 soundfile
    /tmp/dfx/venv/bin/python -I scripts/export_dfn3.py          # models/dfn3/dfn3_stream.onnx       (CPU)
    /tmp/dfx/venv/bin/python -I scripts/export_dfn3.py --fp16   # models/dfn3/dfn3_stream_fp16.onnx  (NPU)

The export checks itself against the official offline `df.enhance` (it needs the DNS 5 dev-test clip named in the
script, i.e. step 3 first, or `--wav <48 kHz noisy speech>`) and writes a report `models/dfn3/dfn3_stream*.json`
(tracked in git, with the SHA-256 of the exported graph).

## 3. Data

Raw downloads go to `data/raw/` (`$MAPOC_DATA` overrides the data root). Sources, versions, checksums and licence
classes per dataset: `docs/W1_Data_Audit_and_Authorization.md`; per-dataset details: `docs/datasets/*.md`.

    python scripts/generate_w1_download_queue.py                  # Zenodo records -> data/downloads/*.json queue
    python scripts/download_audio_queue.py data/downloads/<queue>.json   # resumable, SHA-256 / MD5 checked
    # AEC Challenge test audio only (Git LFS pointer clone in data/raw/aec-challenge/source-index first):
    GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/microsoft/AEC-Challenge data/raw/aec-challenge/source-index
    python scripts/download_aec_test_audio.py

Manifests (`data/manifests/*.jsonl`) and derived audio (`data/derived/`), one builder per dataset:

    python -m mapoc.datasets.librispeech                          # speaker-disjoint dev / bench lists (SYN sources; incl. echo / interferer split)
    python -m mapoc.cli derive syn configs/synth/syn_bench_enh.yaml [--fs 48000]   # SYN NS/BF/DoA bench
    python -m mapoc.cli derive syn configs/synth/syn_bench_aec.yaml [--fs 48000]   # SYN AEC bench
    python -m mapoc.cli derive syn configs/synth/syn_dev_enh.yaml   [--fs 48000]   # dev sets (tuning only)
    python -m mapoc.cli derive syn configs/synth/syn_dev_aec.yaml   [--fs 48000]
    python -m mapoc.cli derive syn configs/synth/syn_bench_aecn.yaml           # SYN AEC low-SNR (0/5/10 dB), full chain
    python -m mapoc.cli derive syn configs/synth/syn_dev_aecn.yaml
    python -m mapoc.cli derive syn configs/synth/syn_bench_aeci.yaml           # SYN AEC + interfering talker, full chain
    python -m mapoc.cli derive syn configs/synth/syn_dev_aeci.yaml
    python -m mapoc.datasets.realman all                          # RealMAN test, 16 + 48 kHz, verify
    python -m mapoc.datasets.locata all                           # LOCATA dev, DICIT + benchmark2
    python -m mapoc.datasets.smard                                # SMARD UCA echo, 16 + 48 kHz
    python -m mapoc.datasets.aec_challenge                        # AEC Challenge test manifests
    python -m mapoc.datasets.dipco --split eval --device U03 --min-dur 2
    python -m mapoc.datasets.ami --min-dur 2
    python -m mapoc.datasets.dns_challenge headset                # DNS 5 dev-test (also: speakerphone)
    python -m mapoc.datasets.starss23 --split eval --speech-only    # protocol manifest (speech events)
    python -m mapoc.datasets.channel_view syn_bench_aec_16k syn_bench_aec_48k smard_uca_sub6_16k smard_uca_sub6_48k \
        syn_dev_aec_16k syn_dev_aec_48k --mic 0                   # single-channel (1 x 1) AEC views
    python scripts/check_array_geometry.py dipco                  # optional: channel order / geometry check

## 4. Checks

    ./build/mapoc_tests                           # C++ unit tests (ctest also runs the latency check)
    ./build/mapoc_latency                         # declared vs measured latency of every module (exit 1 on mismatch)
    python -m pytest -q tests/python              # Python tests; AI tests skip if the model files are missing
    python -m mapoc.cli protocol check            # data + eval code match configs/protocol/lock.json

## 5. Experiments

    python scripts/tune_dev.py [study ...]                                 # optional: tune on syn_dev_* only -> configs/tuned/
    python scripts/gen_w3_configs.py                                       # configs/experiments/w3/*.yaml (+ *_tuned_* if configs/tuned/ exists)
    python -m mapoc.cli run configs/experiments/w3/<cfg>.yaml --results results/w3
    python -m mapoc.cli run configs/experiments/w3/<cfg>.yaml --results results/w3_timing_local --workers 1 --limit 16
    python -m mapoc.cli eval <run dir>...                                  # re-score kept outputs
    python scripts/w3_report.py results/w3 [--by g_array]                  # tables (the "Full tables" of the results doc)
    python -m mapoc.cli compare <run A> <run B> --metrics <...>            # paired deltas, bootstrap CI, win rate

Each run directory holds the outputs, `metrics.csv`, `summary.json` (with bootstrap CIs) and `run.json`. Quality runs
use all cores (one worker pinned per CPU); the `--workers 1` runs are the idle timing numbers.

Tuning (`scripts/tune_dev.py`, studies `pbfdaf_vss srp_phat omlsa mvdr mvdr_rtf` about 15 min, plus `chain_mvdr_rtf` (mvdr_rtf inside the full chain on `syn_dev_aecn`) about 25 min and `bf_switch` (BF switch in chain B on `syn_dev_aeci`) about 15 min) does one
pass of coordinate descent per study on the dev sets, with a guard metric that may not get worse by more than a set
tolerance. The chosen parameters in `configs/tuned/` are committed; `gen_w3_configs.py` turns them into `*_tuned_*`
test configs. Do not rebuild `build/` while runs are going: the runner starts `build/mapoc_run` once per worker.

## Smoke chain (placeholder algorithms, scores are not results)

    python -m mapoc.cli derive syn configs/synth/syn_smoke_enh.yaml
    python -m mapoc.cli derive syn configs/synth/syn_smoke_aec.yaml
    python -m mapoc.cli run configs/experiments/smoke/ns_lsa_16k.yaml
    python -m mapoc.cli report results/*

Layout: `python/mapoc` (manifest, datasets, eval, run, protocol; proto = Python prototypes, see proto/README.md),
`cpp/` (core, io, kernels, modules, infer = OpenVINO wrapper, pipeline/runner, app/mapoc_run), `configs/` (arrays,
synth, experiments, protocol lock), `models/` (pinned AI models: licences tracked, weights fetched), `scripts/`, `tests/`.
