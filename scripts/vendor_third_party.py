#!/usr/bin/env python3
"""Copy the exact third-party source subset the C++ build needs into cpp/3rdparty/ (committed to the repo).

Only needed when upgrading a third-party version. Inputs are the pinned checkouts in external/ (see
scripts/fetch_external.sh) and their build trees, which tell us precisely which files are compiled and
which headers they include:

  * webrtc-audio-processing v2.1 (+ bundled abseil): compile_commands.json + `ninja -t deps` of the meson
    build in external/_build/webrtc-apm. Every compiled .c/.cc and every header it includes (from the
    webrtc / abseil source trees) is copied; the per-library source lists and compile flags are written to
    cpp/3rdparty/webrtc-audio-processing/sources.cmake, consumed by its CMakeLists.txt.
  * SpeexDSP 1.2.1: the 5 files we compile + the headers they include (from the mapoc build's ninja deps),
    taken from the (patched) external/speexdsp checkout.
  * KISS FFT 131.1.0: kiss_fft.c / kiss_fftr.c + headers from build/_deps/kissfft-src.

Licence files are copied next to the sources. Run from the repo root:  python3 scripts/vendor_third_party.py
"""
from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "cpp" / "3rdparty"
EXT = ROOT / "external"


def ninja_deps(build: Path) -> dict[str, list[str]]:
    """object path -> list of dependency paths (absolute), from `ninja -t deps`."""
    out = subprocess.run(["ninja", "-C", str(build), "-t", "deps"], capture_output=True, text=True, check=True).stdout
    deps: dict[str, list[str]] = {}
    cur = None
    for line in out.splitlines():
        if line and not line.startswith(" "):
            cur = line.split(":")[0]
            deps[cur] = []
        elif line.strip() and cur is not None:
            p = Path(line.strip())
            deps[cur].append(str(p if p.is_absolute() else (build / p).resolve()))
    return deps


def reset_dir(d: Path) -> None:
    """Empty a vendored dir but keep our hand-written CMakeLists.txt."""
    keep = (d / "CMakeLists.txt").read_text() if (d / "CMakeLists.txt").exists() else None
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    if keep is not None:
        (d / "CMakeLists.txt").write_text(keep)


def copy_rel(src: Path, src_root: Path, dst_root: Path) -> None:
    d = dst_root / src.relative_to(src_root)
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, d)


# ------------------------------------------------------------------ webrtc-audio-processing
def vendor_webrtc() -> None:
    src_root = EXT / "webrtc-audio-processing"
    build = EXT / "_build" / "webrtc-apm"
    dst = DST / "webrtc-audio-processing"
    reset_dir(dst)
    cc = json.loads((build / "compile_commands.json").read_text())
    deps = ninja_deps(build)
    groups: dict[str, dict] = {}
    files: set[Path] = set()
    for e in cc:
        a = shlex.split(e["command"])
        obj = a[a.index("-o") + 1]
        lib = obj.split(".p/")[0]
        if lib.startswith("examples/"):
            continue
        name = re.sub(r"^lib", "", Path(lib).name.removesuffix(".a")).replace("-", "_")
        name = re.sub(r"^lib", "", name)                       # meson's liblibapi -> api
        lang = "c" if e["file"].endswith(".c") else "cxx"
        flags = [x for x in a if x.startswith(("-D", "-m")) and x != "-D_GLIBCXX_ASSERTIONS=1"]
        src = (build / e["file"]).resolve()
        rel = src.relative_to(src_root)
        incl = sorted({str((build / x[2:]).resolve().relative_to(src_root)) for x in a
                       if x.startswith("-I") and (build / x[2:]).resolve().is_relative_to(src_root)})
        g = groups.setdefault(f"{name}|{lang}|{' '.join(flags)}",
                              {"lib": name, "lang": lang, "flags": flags, "include": incl, "sources": []})
        g["sources"].append(str(rel))
        files.add(src)
        for d in deps.get(obj, []):
            p = Path(d)
            if p.is_relative_to(src_root) and p.suffix in (".h", ".hpp", ".inc", ".inl", ".def"):
                files.add(p)
    # public API headers (what `meson install` exports) -- some are forwarding headers no .cc includes
    inst = EXT / "_install" / "webrtc-apm" / "include" / "webrtc-audio-processing-2"
    for h in inst.rglob("*.h"):
        s = src_root / "webrtc" / h.relative_to(inst)
        if s.exists():
            files.add(s)
    for f in sorted(files):
        copy_rel(f, src_root, dst)
    for lic in ["COPYING", "README.md", "webrtc/LICENSE", "webrtc/PATENTS", "webrtc/AUTHORS",
                "subprojects/abseil-cpp-20240722.0/LICENSE", "webrtc/third_party/rnnoise/COPYING",
                "webrtc/third_party/pffft/LICENSE", "webrtc/modules/third_party/fft/LICENSE",
                "webrtc/common_audio/third_party/ooura/LICENSE",
                "webrtc/common_audio/third_party/spl_sqrt_floor/LICENSE"]:
        if (src_root / lic).exists():
            copy_rel(src_root / lic, src_root, dst)
    # CMake source lists: one OBJECT library per (lib, language, flags) group
    lines = ["# generated by scripts/vendor_third_party.py -- do not edit", "set(WEBRTC_APM_GROUPS)"]
    for i, g in enumerate(sorted(groups.values(), key=lambda g: (g["lib"], g["lang"], len(g["flags"])))):
        n = f"wapm_{g['lib']}_{g['lang']}_{i}"
        lines += [f"set({n}_SOURCES", *[f"  {s}" for s in sorted(g["sources"])], ")",
                  f"set({n}_FLAGS {' '.join(g['flags'])})",
                  f"set({n}_INCLUDE {' '.join(g['include'])})",
                  f"set({n}_LANG {g['lang']})",
                  f"list(APPEND WEBRTC_APM_GROUPS {n})"]
    (dst / "sources.cmake").write_text("\n".join(lines) + "\n")
    rev = subprocess.run(["git", "-C", str(src_root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    n_src = sum(len(g["sources"]) for g in groups.values())
    (dst / "VENDORED.md").write_text(
        f"webrtc-audio-processing v2.1 (freedesktop), commit {rev}, with bundled abseil-cpp 20240722.0.\n"
        f"Subset: {n_src} compiled sources + included headers ({len(files)} files), x86-64 build "
        "(SSE2/AVX2 variants; NEON / MIPS sources not included).\n"
        "Unmodified. Generated by scripts/vendor_third_party.py; build: CMakeLists.txt + sources.cmake.\n"
        "Licences: webrtc/LICENSE + webrtc/PATENTS (BSD-3-Clause + patent grant), abseil LICENSE (Apache-2.0),\n"
        "rnnoise COPYING (BSD-3-Clause), pffft LICENSE (BSD-like), fft / ooura / spl_sqrt_floor LICENSE.\n")
    print(f"webrtc: {n_src} sources, {len(files)} files, {len(groups)} groups")


# ------------------------------------------------------------------ SpeexDSP
def vendor_speex() -> None:
    src_root = EXT / "speexdsp"
    dst = DST / "speexdsp"
    reset_dir(dst)
    deps = ninja_deps(ROOT / "build")
    files = {src_root / "libspeexdsp" / f for f in ("mdf.c", "preprocess.c", "fftwrap.c", "smallft.c", "filterbank.c")}
    for obj, ds in deps.items():
        if "speexdsp.dir" in obj:
            files |= {Path(d) for d in ds if Path(d).is_relative_to(src_root)}
    for f in sorted(files):
        copy_rel(f, src_root, dst)
    for lic in ("COPYING", "AUTHORS"):
        copy_rel(src_root / lic, src_root, dst)
    # configure-generated header (normally from speexdsp_config_types.h.in)
    (dst / "include" / "speex" / "speexdsp_config_types.h").write_text(
        "#ifndef SPEEXDSP_CONFIG_TYPES_H\n#define SPEEXDSP_CONFIG_TYPES_H\n#include <stdint.h>\n"
        "typedef int16_t spx_int16_t;\ntypedef uint16_t spx_uint16_t;\ntypedef int32_t spx_int32_t;\n"
        "typedef uint32_t spx_uint32_t;\n#endif\n")
    rev = subprocess.run(["git", "-C", str(src_root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (dst / "VENDORED.md").write_text(
        f"SpeexDSP 1.2.1, commit {rev}. Subset: echo canceller (mdf.c), preprocessor (preprocess.c, filterbank.c),\n"
        "FFT (fftwrap.c + smallft.c; the bundled KISS FFT is not used).\n"
        "Modified: libspeexdsp/mdf.c -- multichannel speex_echo_state_reset() fix, see patches/speexdsp-1.2.1-mc-reset.patch.\n"
        "Added: include/speex/speexdsp_config_types.h (normally generated by configure).\n"
        "Licence: COPYING (BSD-3-Clause, Xiph.Org / Jean-Marc Valin et al.).\n")
    print(f"speexdsp: {len(files)} files")


# ------------------------------------------------------------------ KISS FFT
def vendor_kissfft() -> None:
    src_root = ROOT / "build" / "_deps" / "kissfft-src"
    dst = DST / "kissfft"
    reset_dir(dst)
    for f in ("kiss_fft.c", "kiss_fftr.c", "kiss_fft.h", "kiss_fftr.h", "_kiss_fft_guts.h", "kiss_fft_log.h",
              "COPYING", "LICENSES/BSD-3-Clause", "LICENSES/Unlicense", "README.md"):
        if (src_root / f).exists():
            copy_rel(src_root / f, src_root, dst)
    (dst / "VENDORED.md").write_text("KISS FFT 131.1.0 (github.com/mborgerding/kissfft), unmodified subset: complex + real FFT.\n"
                                     "Licence: BSD-3-Clause (COPYING, LICENSES/).\n")
    print("kissfft: done")


if __name__ == "__main__":
    vendor_webrtc()
    vendor_speex()
    vendor_kissfft()
