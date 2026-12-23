# cpp/3rdparty — vendored third-party code

Everything the C++ build needs ships in the repository. A fresh clone builds with
`cmake -B build -G Ninja && cmake --build build`, with no download, except GoogleTest for the unit tests: the build uses the system
package if present and fetches it otherwise. RNNoise is the one exception on the model side: its weights are C
source, fetched with the other models (`scripts/fetch_models.py`); CMake builds RNNoise only when they are present.

| dir | upstream | version | licence | what we compile | modified |
|---|---|---|---|---|---|
| `kissfft/` | github.com/mborgerding/kissfft | 131.1.0 | BSD-3-Clause | `kiss_fft.c`, `kiss_fftr.c` (float). FFT for our own kernels (`cpp/kernels/kfft.c`) | no |
| `speexdsp/` | github.com/xiph/speexdsp | SpeexDSP-1.2.1 (`1b28a0f`) | BSD-3-Clause | `mdf.c` (echo canceller), `preprocess.c` + `filterbank.c` (denoiser), `fftwrap.c` + `smallft.c` (FFT) | **yes**: multichannel `speex_echo_state_reset()` fix (`patches/speexdsp-1.2.1-mc-reset.patch`). Also added `include/speex/speexdsp_config_types.h`, which `configure` normally generates |
| `rnnoise/` | github.com/xiph/rnnoise | `70f1d25` (2025-02-22) | BSD-3-Clause (code and model) | library sources (`denoise.c`, `rnn.c`, `nnet*.c`, `pitch.c`, `kiss_fft.c`, `celt_lpc.c`, `parse_lpcnet_weights.c`, `rnnoise_tables.c`), generic C; the model C source (`rnnoise_data.c`, 78 MB) is fetched into `models/rnnoise/` by `scripts/fetch_models.py` and compiled only if present | no |
| `webrtc-audio-processing/` | gitlab.freedesktop.org/pulseaudio/webrtc-audio-processing | v2.1 (`846fe90`), incl. abseil-cpp 20240722.0 | BSD-3-Clause + WebRTC patent grant (`webrtc/LICENSE`, `webrtc/PATENTS`); abseil Apache-2.0; rnnoise BSD-3; pffft, ooura, spl_sqrt_floor, fft: their own permissive licences next to the code | 412 sources: the exact set the upstream meson build compiles for `libwebrtc-audio-processing-2` on x86-64, plus the headers they include and the public API headers | no |

Each directory has a `VENDORED.md` (commit, subset, licences) and its own `CMakeLists.txt`.

Licence obligations when distributing binaries: keep the copyright notices and licence texts. For WebRTC this means
`webrtc/LICENSE` and `webrtc/PATENTS`; for abseil, the Apache-2.0 `LICENSE`. All are in the vendored trees.

## How the subset was produced (and how to upgrade)

`scripts/vendor_third_party.py` copies exactly the files the build uses:
- WebRTC: from the meson build's `compile_commands.json` and `ninja -t deps`.
- SpeexDSP: from our build's dependency list.
- KISS FFT: a fixed list.

It also generates `webrtc-audio-processing/sources.cmake`, with per-library source lists and the original compile
flags (SSE2 / AVX2 variants with runtime dispatch). To upgrade:
1. Run `scripts/fetch_external.sh`. It clones the pinned upstream checkouts into `external/` (git-ignored) and runs the meson build.
2. Bump the pins.
3. Re-run the vendoring script.
4. Rebuild, then run `mapoc_tests` and `mapoc_latency`.

`external/` is only needed for this upgrade path and for the read-only reference repositories listed in
`docs/W3_external_sources.md`.

Platform note: the WebRTC subset is the x86-64 build (NEON / MIPS files are not included). For an Arm target,
re-run the vendoring on an Arm build, or configure with `-DMAPOC_WITH_WEBRTC=OFF`.

## What our wrappers add (and why the libraries are not called directly)

The wrappers (`cpp/ns/speex_ns.cpp`, `cpp/ns/webrtc_ns.cpp`, `cpp/aec/speex_mdf_aec.cpp`, `cpp/aec/webrtc_aec3.cpp`,
70–90 lines each) contain **no signal processing of their own**. They adapt each library to the common module
contract, so that every method runs in the same runner and is scored the same way:

| concern | SpeexDSP NS / MDF | WebRTC APM NS / AEC3 |
|---|---|---|
| sample format | float planar ↔ int16 interleaved, saturation counted | float planar (native) |
| channels | NS: one preprocessor per mic. MDF: `speex_echo_state_init_mc(M, R)` = one instance with M→M filters | NS: one APM per mic (APM downmixes capture to mono when AEC is off). AEC3: `multi_channel_capture=true` so the capture stays M→M |
| isolate the function under test | denoise only (AGC, dereverb off; VAD off by default); no residual-echo suppressor | only NS, or only AEC3; HPF / AGC / other NS disabled |
| latency | declared and measured: NS 1 frame, MDF 0 | measured 96 / 334 (NS) and 128 / 430 samples (AEC3) at 16 / 48 kHz. Without this, scoring compares misaligned signals (AEC3 showed −22 dB instead of +2 dB) |
| reset / errors | `reset()` rebuilds; library reset bug patched; zeroed blocks counted | `reset()` rebuilds APM; API error codes counted |
| sync API | synchronous `speex_echo_cancellation()` (avoids the playback/capture API's hidden 2-frame delay) | render pushed before each capture block, `stream_delay_ms` explicit |

So yes, the libraries are used as they are. The wrapper only fixes the interface, keeps the configuration
comparable, and checks the timing.
