# W3 — external open-source code: sources, pins, licences, usage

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
per-channel spectra / leak estimate, so a reset is equivalent to a fresh state (checked in `W3/AecTest.M6R1_ErleNoCrosstalkDoubleTalkReset`, `tests/cpp/test_modules.cpp`). Without it, `reset()` of the SpeexDSP wrapper
would keep stale cross-channel state.

## Measured third-party latencies (declared in the wrappers, verified by tests)

| module | 16 kHz | 48 kHz | test |
|---|---|---|---|
| webrtc_aec3 (capture path) | 128 | 430 | `AecLatency.Aec3DeclaredLatencyMatchesMeasured` |
| webrtc_ns | 96 | 334 | `Ns.WebrtcNs` (lag == latency) |
| all NS / BF / AEC modules | — | — | `mapoc_latency` (ctest `latency_declared_vs_measured`) |
| speex_ns | 1 frame (160 / 480) | 1 frame | `Ns.SpeexPreprocess` |
| speex_mdf | 0 | 0 | `W3/AecTest.*` |

Other sample rates throw unless a `latency=<samples>` parameter is given.

## Considered but not used

- SpeexDSP residual-echo suppressor (`speex_preprocess_ctl(..., SPEEX_PREPROCESS_SET_ECHO_STATE)`): it is an NLP and would make
  the Speex AEC non-linear-subtractive. It was left out so the Speex numbers measure the MDF filter only.
- AEC3 `GetLinearAecOutput`: 16 kHz mono only. That does not fit the M→M contract, so AEC3 is reported as a non-linear method.
