# RNNoise (vendored subset)

- Upstream: https://github.com/xiph/rnnoise, commit `70f1d256acd4b34a572f999a05c87bf00b67730d` (2025-02-22).
- Licence: BSD-3-Clause (`COPYING`), code and the distributed models.
- Copied unmodified: `include/rnnoise.h`, `src/{denoise,rnn,pitch,kiss_fft,celt_lpc,nnet,nnet_default,parse_lpcnet_weights,rnnoise_tables}.c`
  and the headers they include (`src/*.h`, `src/x86/*.h`). Not copied: training code, examples, the x86 SSE4.1 / AVX2 runtime
  dispatch (`src/x86/`), the autotools build.
- Model: not in the repository. `scripts/fetch_models.py` downloads `rnnoise_data-<sha256>.tar.gz` (the hash pinned by
  upstream `model_version` at this commit, verified) and unpacks `rnnoise_data.c` / `rnnoise_data.h` into
  `models/rnnoise/`. Training data (upstream README, `datasets.txt`): public OpenSLR TTS speech (CC BY / CC BY-SA)
  and the Xiph noise collection.
- Build: generic C, `-O3` (the project compiles no CPU-specific flags).
- Used by `cpp/ns/rnnoise_ns.cpp` (types `rnnoise`, `rnnoise_rs`).
