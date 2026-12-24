# External open-source code: sources, pins, licences, usage

**Code the build uses is vendored in `cpp/3rdparty/`** (KISS FFT, SpeexDSP subset, WebRTC APM + abseil subset); see
[cpp/3rdparty/README.md](../cpp/3rdparty/README.md) for licences, what the wrappers add, and the upgrade procedure.
The Python-side DNSMOS model is vendored in `python/mapoc/eval/3rdparty/dnsmos/` (CC BY 4.0).

`external/` is git-ignored and is **not needed to build or run**. It holds the pinned upstream checkouts. They
are used for two things: re-vendoring on an upgrade (`scripts/fetch_external.sh`, then `scripts/vendor_third_party.py`),
and as read-only references for algorithms we re-implemented. This file records what each repository is and why we used it.

Usage classes:
- **linked**: vendored subset in `cpp/3rdparty/`, compiled into `mapoc_run` through a host wrapper (third-party headers appear only in that wrapper, architecture §11.1).
- **ported**: algorithm re-implemented in our own C kernel following that code; licence allows it, attribution in the kernel header.
- **reference**: read for structure, formulas or file formats; no code copied.
- **dependency**: used as a Python package (pip) by the dataset / evaluation tooling, not shipped in the runtime.

| dir | upstream | pin | licence | use | where |
|---|---|---|---|---|---|
| speexdsp | github.com/xiph/speexdsp | `1b28a0f` (tag SpeexDSP-1.2.1) | BSD-3-Clause (COPYING) | **linked**: MC-MDF AEC (`speex_echo_state_init_mc`), preprocess denoise. **ported**: MDF variable step size → `aec_pbfdaf` (vss=1) | `cpp/aec/speex_mdf_aec.cpp`, `cpp/ns/speex_ns.cpp`, `cpp/kernels/aec_pbfdaf.c` |
| webrtc-audio-processing | gitlab.freedesktop.org/pulseaudio/webrtc-audio-processing | `846fe90` (tag v2.1) | BSD-3-Clause + WebRTC patent grant (COPYING); bundled abseil: Apache-2.0 | **linked** (vendored x86-64 subset, built by CMake from `cpp/3rdparty/webrtc-audio-processing/sources.cmake`): AEC3 via APM with `multi_channel_capture`, NS | `cpp/aec/webrtc_aec3.cpp`, `cpp/ns/webrtc_ns.cpp` |
| pyroomacoustics | github.com/LCAV/pyroomacoustics | `91ec5c8` (v0.10.1+19) | MIT | **dependency** (pip 0.10.1): image-source RIRs for SYN tracks. **reference**: DAS/MVDR beamformers, SRP-PHAT | `python/mapoc/datasets/synth.py`, `cpp/kernels/bf_mvdr.h`, `cpp/kernels/doa_gcc.h` |
| openvino | pypi.org/project/openvino | 2026.5.1 (pip wheel in `.venv`; its C++ SDK is used by CMake) | Apache-2.0 | **linked**: OpenVINO runtime behind `OvModel` (CPU / GPU / NPU) | `cpp/infer/ov_model.cpp` |
| open_model_zoo: noise-suppression-denseunet-ll-0001 | github.com/openvinotoolkit/open_model_zoo | `32fec02` (model.yml); IR from storage.openvinotoolkit.org 2023.0, SHA-384 verified by `scripts/fetch_models.py` | Apache-2.0 (model.yml, OMZ LICENSE) | **weights**: AI NS `denseunet_ll` (16 kHz, 128-sample patch, 39 state pairs, 24 ms shift) | `cpp/ns/omz_ns.cpp`, `models/omz/` |
| gtcrn | github.com/Xiaobin-Rong/gtcrn | `502ebfa` | code MIT; **weights: no separate licence, DNS Challenge 3 training data → research / evaluation only, not cleared for commercial use** | **weights**: streaming ONNX `gtcrn_simple.onnx` (DNS3 checkpoint): AI NS `gtcrn`, mask source of mask-MVDR (`noise_cov: mask`) | `cpp/ns/gtcrn_ns.cpp`, `cpp/bf/mvdr_bf.cpp`, `models/gtcrn/` |
| AEC-Challenge (baseline) | github.com/microsoft/AEC-Challenge | `8f861f0` | code MIT; **model: no separate licence, AEC Challenge training data (mixed terms, incl. CC BY-SA) → research / evaluation only, not cleared for commercial use** | **weights**: ICASSP 2022 baseline `dec-baseline-model-icassp2022.onnx`: AI AEC `ms_aec_icassp2022` (mask suppressor, 1 instance per mic) | `cpp/aec/ms_aec_onnx.cpp`, `models/ms_aec_icassp2022/` |
| DTLN-aec | github.com/breizhn/DTLN-aec | `9d24e12` (TFLite, SHA-256 verified by `scripts/fetch_models.py`) | MIT (code and the TFLite weights in the repo); **training data DNS + AEC Challenge (mixed terms) → research / evaluation only, not cleared for commercial use** | **weights**: `dtln_aec_128_{1,2}.tflite` and `dtln_aec_512_{1,2}.tflite` (512 = challenge entry), read directly by OpenVINO: AI AEC `dtln_aec` (two-stage LSTM suppressor, 512 frame / 128 shift, 1 instance per mic). Checked against a port of upstream `run_aec.py` | `cpp/aec/dtln_aec.cpp`, `models/dtln_aec/` |
| DeepFilterNet (DF3) | github.com/Rikorose/DeepFilterNet | `7b14b89` (`models/DeepFilterNet3.zip`, SHA-256 verified by `scripts/fetch_models.py`) | MIT OR Apache-2.0 (code **and** in-repo weights; training data DNS 4 + others, see Cross_Review_Notes) | **weights**: official DF3 checkpoint, exported locally to one streaming ONNX graph `dfn3_stream.onnx` by `scripts/export_dfn3.py` (checked against the official offline `df.enhance`): AI NS `dfn3` (48 kHz, 480 hop); `--fp16` writes `dfn3_stream_fp16.onnx`, the same model with the spectrum rescaled into the FP16 range (default on the NPU) | `cpp/ns/omz_ns.cpp`, `models/dfn3/` |
| torchDF (DeepFilterNet fork) | github.com/grazder/DeepFilterNet (`torchDF/`) | `408414f` (`torch_df_streaming_minimal.py`, SHA-256 verified) | MIT OR Apache-2.0 (fork of the above) | **export tool only**: pure-torch streaming DF3 (features, networks, deep filter, ISTFT with explicit states) traced into the ONNX; the export replaces its rfft by an exact DFT-matrix matmul (OpenVINO converts the ONNX DFT op with a different output rank). Its own fine-tuned hop-512 model is not used | `scripts/export_dfn3.py` |
| rnnoise | github.com/xiph/rnnoise | `70f1d25`; model `rnnoise_data-0a8755f8….tar.gz` (SHA-256 = upstream `model_version`, verified by `scripts/fetch_models.py`) | BSD-3-Clause (code **and** the distributed model, COPYING); training data: public OpenSLR TTS speech (CC BY / CC BY-SA) + the Xiph noise collection (upstream README, `datasets.txt`) → commercial candidate with notices, training-data terms to be confirmed by legal | **linked** (vendored library sources, generic C; `cpp/3rdparty/rnnoise`) + **weights** (model C source compiled from `models/rnnoise/`): AI NS `rnnoise` (48 kHz), `rnnoise_rs` (16 kHz via the rate wrapper) | `cpp/ns/rnnoise_ns.cpp`, `cpp/ns/resample_ns.cpp`, `models/rnnoise/` |
| pb_bss | github.com/fgnt/pb_bss | `ef4611c` | MIT | **reference**: `get_mvdr_vector` / `get_mvdr_vector_souden`, diagonal loading (our MPDR / MVDR / Souden / GEVD-RTF MVDR are implemented from the papers in the kernel header) | `cpp/kernels/bf_mvdr.h` |
| pyaec | github.com/ewan-xu/pyaec | `5b9c02c` | Apache-2.0 | **reference**: PBFDAF / FDAF structure for the Python prototype twin | `python/mapoc/proto/aec.py` |
| omlsa-imcra | github.com/yuzhouhe2000/OMLSA-IMCRA | `ba6b98c` | **none** (no licence file) | **reference only, nothing copied**. Kernel implemented from Cohen 2003 / Cohen & Berdugo 2001 | `cpp/kernels/ns_imcra.h` |
| RealMAN | github.com/Audio-WestlakeU/RealMAN | `373b7a2` | code: no licence file; dataset: CC BY 4.0 (README) | **reference**: channel layout, `dp_speech` target, DoA label format | `python/mapoc/datasets/realman.py`, `configs/arrays/realman_sub6.yaml` |
| sap_locata_io | github.com/cevers/sap_locata_io | `632468f` | no licence file (data: ODC-By 1.0) | **reference**: LOCATA file layout, array geometry, position/orientation conventions (MATLAB) | `python/mapoc/datasets/locata.py` |
| sap_locata_eval | github.com/cevers/sap_locata_eval | `2787cda` | no licence file | **reference**: LOCATA DoA metric conventions | `python/mapoc/eval/registry.py` (`doa`) |

## Local modification

`patches/speexdsp-1.2.1-mc-reset.patch` — upstream `speex_echo_state_reset()` only clears the
single-channel parts of the state when the echo state was created with `speex_echo_state_init_mc`
(C, K > 1). The patch clears all C·K·M weights, the foreground filter, the playback buffer and the
per-channel spectra / leak estimate, so a reset is equivalent to a fresh state (checked in `Baseline/AecTest.M6R1_ErleNoCrosstalkDoubleTalkReset`, `tests/cpp/test_modules.cpp`). Without it, `reset()` of the SpeexDSP wrapper
would keep stale cross-channel state.

## Measured third-party latencies (declared in the wrappers, verified by tests)

| module | 16 kHz | 48 kHz | test |
|---|---|---|---|
| webrtc_aec3 (capture path) | 128 | 430 | `AecLatency.Aec3DeclaredLatencyMatchesMeasured` |
| webrtc_ns | 96 | 334 | `Ns.WebrtcNs` (lag == latency) |
| denseunet_ll | 384 (model `delay` output) | – (16 kHz model) | `mapoc_latency`, `tests/python/test_ai_modules.py` |
| gtcrn | 256 (one STFT hop) | – | same |
| ms_aec_icassp2022 | 160 (one STFT hop) | – | same |
| dtln_aec | 384 = 512 frame − 128 shift (upstream `run_aec.py` pads 384 zeros in front and trims 384, so its file output stays 384 late and its LSTMs first see three silent frames; the survey's 32 ms was a framing estimate) | – | `test_dtln_aec_cpp_matches_upstream_run_aec`, `mapoc_latency` |
| dfn3 | – (48 kHz model) | 1440 = 480 STFT + 2 × 480 lookahead (model `delay` output, measured against `df.enhance` at export) | same |
| mvdr / mvdr_rtf with `noise_cov: mask` | 160 + D, D = L_ns + B_ns − gcd(B_ns, 160) (gtcrn: 640) | – | `test_mask_mvdr_output_is_aligned` |
| all NS / BF / AEC modules | — | — | `mapoc_latency` (ctest `latency_declared_vs_measured`) |
| speex_ns | 1 frame (160 / 480) | 1 frame | `Ns.SpeexPreprocess` |
| speex_mdf | 0 | 0 | `Baseline/AecTest.*` |

Other sample rates throw unless a `latency=<samples>` parameter is given.

## Considered but not used

- SpeexDSP residual-echo suppressor (`speex_preprocess_ctl(..., SPEEX_PREPROCESS_SET_ECHO_STATE)`): it is an NLP and would make
  the Speex AEC non-linear-subtractive. It was left out so the Speex numbers measure the MDF filter only.
- AEC3 `GetLinearAecOutput`: 16 kHz mono only. That does not fit the M→M contract, so AEC3 is reported as a non-linear method.
