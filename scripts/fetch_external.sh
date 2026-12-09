#!/usr/bin/env bash
# Re-create external/ (git-ignored) at the pinned commits used for the W3 baselines.
# See docs/W3_external_sources.md for licences and what each repo is used for.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p external
pin() {  # pin <dir> <url> <commit>
  local d=external/$1
  [ -d "$d/.git" ] || git clone --quiet "$2" "$d"
  git -C "$d" fetch --quiet origin "$3" 2>/dev/null || true
  git -C "$d" checkout --quiet "$3"
  echo "$1 @ $(git -C "$d" rev-parse --short HEAD)"
}
# linked into mapoc_run (C/C++)
pin speexdsp                https://github.com/xiph/speexdsp.git                                   1b28a0f61bc31162979e1f26f3981fc3637095c8  # SpeexDSP-1.2.1
pin webrtc-audio-processing https://gitlab.freedesktop.org/pulseaudio/webrtc-audio-processing.git  846fe90a289f58b7c9303a635142aa2c7caa93e5  # v2.1
# python-side / reference only
pin pyroomacoustics         https://github.com/LCAV/pyroomacoustics.git                            91ec5c870ca89015a322faa410a78213d06813ae
pin pb_bss                  https://github.com/fgnt/pb_bss.git                                     ef4611c764e78005618dda63a4f74562338804c2
pin pyaec                   https://github.com/ewan-xu/pyaec.git                                   5b9c02c57075d790b7df8652884618189d49bbc4
pin omlsa-imcra             https://github.com/yuzhouhe2000/OMLSA-IMCRA.git                        ba6b98c1609e1d37173a5a79b8dec1e55a7b73b9
pin RealMAN                 https://github.com/Audio-WestlakeU/RealMAN                             373b7a23994466ee7bb9f477aa3ccce37e323cdf
pin sap_locata_io           https://github.com/cevers/sap_locata_io                                632468f49b13ca5a9f2f51c064d91183c06622fa
pin sap_locata_eval         https://github.com/cevers/sap_locata_eval                              2787cdabf21bc96453c0d4f3c66db9c9c9f40434

# SpeexDSP: multichannel echo-state reset fix (idempotent)
if git -C external/speexdsp apply --check ../../patches/speexdsp-1.2.1-mc-reset.patch 2>/dev/null; then
  git -C external/speexdsp apply ../../patches/speexdsp-1.2.1-mc-reset.patch && echo "speexdsp: mc-reset patch applied"
fi

# WebRTC APM: static release build with meson (needs meson, ninja; abseil comes as a meson subproject)
if [ -z "$(find external/_install/webrtc-apm -name 'libwebrtc-audio-processing*.a' 2>/dev/null)" ]; then
  meson setup external/_build/webrtc-apm external/webrtc-audio-processing \
    --buildtype=release --default-library=static --prefix="$PWD/external/_install/webrtc-apm"
  ninja -C external/_build/webrtc-apm install
fi
echo "now: cmake -B build -G Ninja -DMAPOC_WITH_SPEEX=ON -DMAPOC_WITH_WEBRTC=ON && cmake --build build"
