#!/usr/bin/env python3
"""Download the pinned AI model artifacts into models/ and verify their checksums (architecture §7: IR and checksums
are archived in models/, nothing is downloaded at build time). Re-running only verifies files that already exist.

    python scripts/fetch_models.py            # all
    python scripts/fetch_models.py --verify   # verify only, no download
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "models"
OMZ = "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1"
OMZ_SRC = ("https://raw.githubusercontent.com/openvinotoolkit/open_model_zoo/"
           "32fec02fc17604536d0b3081b0d36db8d7981725/models/intel")

GTCRN = "https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73"
MSAEC = "https://raw.githubusercontent.com/microsoft/AEC-Challenge/8f861f0f8ffca26a3d1d16f17f2594ea89abe7ac"
DFN = "https://raw.githubusercontent.com/Rikorose/DeepFilterNet/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b"
# torchDF: pure-torch streaming re-implementation of DF3 (fork of DeepFilterNet, same MIT OR Apache-2.0 licence);
# only used by scripts/export_dfn3.py to build models/dfn3/dfn3_stream.onnx from the official weights
DTLNAEC = "https://raw.githubusercontent.com/breizhn/DTLN-aec/9d24e128b4f409db18227b8babb343016625921f"
TORCHDF = "https://raw.githubusercontent.com/grazder/DeepFilterNet/408414f2bdb9ed772580558d1c3ec26c5dc002d7/torchDF"
# RNNoise (Xiph, code + model BSD-3-Clause; models trained on public CC BY / CC BY-SA speech and the Xiph noise
# collection). The model ships as C source in a tarball named by its own SHA-256 (rnnoise model_version at the
# vendored commit 70f1d25, cpp/3rdparty/rnnoise); the build compiles models/rnnoise/rnnoise_data.c when present.
RNNOISE_HASH = "0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37"
RNNOISE = "https://raw.githubusercontent.com/xiph/rnnoise/70f1d256acd4b34a572f999a05c87bf00b67730d"

# (local path, url, checksum) -- sha384 from the pinned OMZ model.yml; sha256 (64 hex) recorded at first download for
# GitHub files that carry no upstream checksum. Licences: docs/W3_external_sources.md (GTCRN, the Microsoft AEC
# baseline and DTLN-aec are research / evaluation only until legally reviewed).
FILES = [
    ("dfn3/DeepFilterNet3.zip", f"{DFN}/models/DeepFilterNet3.zip",
     "49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2"),
    ("dfn3/torch_df_streaming_minimal.py", f"{TORCHDF}/torch_df_streaming_minimal.py",
     "9acdecf69f97bd0cda897b4efb070e00aad6c19d3e86dc645c6454cfd91ba3ca"),
    # DTLN-aec: smallest (128 LSTM units) and the challenge entry (512); TFLite, read directly by OpenVINO
    ("dtln_aec/dtln_aec_128_1.tflite", f"{DTLNAEC}/pretrained_models/dtln_aec_128_1.tflite",
     "8d241b3a732af8ca140b2e30043e56a6c3c7800c46e22c26f4eea2f70974ad1e"),
    ("dtln_aec/dtln_aec_128_2.tflite", f"{DTLNAEC}/pretrained_models/dtln_aec_128_2.tflite",
     "350bb01a1152ae3cabe09fe5e868ef2f7d8b988a9f22aae44f140195f6493126"),
    ("dtln_aec/dtln_aec_512_1.tflite", f"{DTLNAEC}/pretrained_models/dtln_aec_512_1.tflite",
     "569f7c3cfac96b1e093229c3ca10b5d892f5b1906105b644e457f8245b4f7383"),
    ("dtln_aec/dtln_aec_512_2.tflite", f"{DTLNAEC}/pretrained_models/dtln_aec_512_2.tflite",
     "fb423d867ab25d5f4716bd369c7126b6c84926175c019b832e71bf21de0e9907"),
    ("gtcrn/stream_onnx_models_gtcrn_simple.onnx", f"{GTCRN}/stream/onnx_models/gtcrn_simple.onnx",
     "b4718df6228e7bdf1a8a435cf98f838636eb2fd331acabf86ba87c5192ebcb87"),
    ("ms_aec_icassp2022/baseline_icassp2022_dec-baseline-model-icassp2022.onnx",
     f"{MSAEC}/baseline/icassp2022/dec-baseline-model-icassp2022.onnx",
     "4436ee4f80e5f1d0299196bd7057137a3cad7cac324409dce7540f2a113bb931"),
    ("omz/noise-suppression-denseunet-ll-0001/FP32/noise-suppression-denseunet-ll-0001.xml",
     f"{OMZ}/noise-suppression-denseunet-ll-0001/FP32/noise-suppression-denseunet-ll-0001.xml",
     "a8c42fc6df99b271ad7b64ced589ab40e91c3be72943dc62efe800dc3193a249e2d29e59cc2ac0afc6d4b8953ab50296"),
    ("omz/noise-suppression-denseunet-ll-0001/FP32/noise-suppression-denseunet-ll-0001.bin",
     f"{OMZ}/noise-suppression-denseunet-ll-0001/FP32/noise-suppression-denseunet-ll-0001.bin",
     "9e2038d788acecd0076d31cc0ecfcc75129bff666ab77c8b427eb71a19c4771a24eb35415ff43e4812643028e650be69"),
    ("omz/noise-suppression-denseunet-ll-0001/FP16/noise-suppression-denseunet-ll-0001.xml",
     f"{OMZ}/noise-suppression-denseunet-ll-0001/FP16/noise-suppression-denseunet-ll-0001.xml",
     "2e19ada601278fdfa85bd2adfa5e48a57523e6e38f2ac9c0704d7c7bef84b535b7e2e8b10e8316d1f9c842d1644f6a79"),
    ("omz/noise-suppression-denseunet-ll-0001/FP16/noise-suppression-denseunet-ll-0001.bin",
     f"{OMZ}/noise-suppression-denseunet-ll-0001/FP16/noise-suppression-denseunet-ll-0001.bin",
     "6758e2bda57379425a0b5d0943a77ab25ffe547acf43075bd3fe948d52b124cd04ca4baf1e4a26909747066b39d060a5"),
    (f"rnnoise/rnnoise_data-{RNNOISE_HASH}.tar.gz", f"https://media.xiph.org/rnnoise/models/rnnoise_data-{RNNOISE_HASH}.tar.gz",
     RNNOISE_HASH),
]
# archives to unpack after verification: archive -> members (written next to it, without their directories)
EXTRACT = {f"rnnoise/rnnoise_data-{RNNOISE_HASH}.tar.gz": ["src/rnnoise_data.c", "src/rnnoise_data.h"]}
# licence / model card files kept next to the weights (not checksummed upstream)
NOTICES = [
    ("dfn3/LICENSE-MIT", f"{DFN}/LICENSE-MIT"), ("dfn3/LICENSE-APACHE", f"{DFN}/LICENSE-APACHE"),
    ("dfn3/README.md", f"{DFN}/README.md"), ("dfn3/torchDF_README.md", f"{TORCHDF}/README.md"),
    ("dtln_aec/LICENSE", f"{DTLNAEC}/LICENSE"), ("dtln_aec/README.md", f"{DTLNAEC}/README.md"),
    ("dtln_aec/run_aec.py", f"{DTLNAEC}/run_aec.py"),
    ("gtcrn/LICENSE", f"{GTCRN}/LICENSE"), ("gtcrn/README.md", f"{GTCRN}/README.md"),
    ("gtcrn/stream_gtcrn_stream.py", f"{GTCRN}/stream/gtcrn_stream.py"),
    ("ms_aec_icassp2022/LICENSE", f"{MSAEC}/LICENSE"), ("ms_aec_icassp2022/README.md", f"{MSAEC}/README.md"),
    ("ms_aec_icassp2022/baseline_icassp2022_enhance.py", f"{MSAEC}/baseline/icassp2022/enhance.py"),
    ("omz/noise-suppression-denseunet-ll-0001/model.yml", f"{OMZ_SRC}/noise-suppression-denseunet-ll-0001/model.yml"),
    ("omz/noise-suppression-denseunet-ll-0001/README.md", f"{OMZ_SRC}/noise-suppression-denseunet-ll-0001/README.md"),
    ("rnnoise/COPYING", f"{RNNOISE}/COPYING"), ("rnnoise/README", f"{RNNOISE}/README"),
    ("rnnoise/datasets.txt", f"{RNNOISE}/datasets.txt"),
]


def digest(p: Path, ref: str) -> str:
    h = hashlib.sha256() if len(ref) == 64 else hashlib.sha384()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    verify_only = "--verify" in sys.argv
    bad = 0
    for rel, url in NOTICES:
        p = ROOT / rel
        if not p.exists() and not verify_only:
            p.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, p)
    for rel, url, cs in FILES:
        p = ROOT / rel
        if not p.exists():
            if verify_only:
                print(f"MISSING  {rel}")
                bad += 1
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            print(f"download {rel}")
            urllib.request.urlretrieve(url, p)
        ok = digest(p, cs) == cs
        bad += not ok
        print(f"{'OK      ' if ok else 'MISMATCH'} {rel}")
        if ok and rel in EXTRACT and not verify_only:
            import tarfile
            with tarfile.open(p) as tf:
                for name in EXTRACT[rel]:
                    out = p.parent / Path(name).name
                    if not out.exists():
                        src = tf.extractfile(name)
                        out.write_bytes(src.read())
                        print(f"unpack   {out.relative_to(ROOT)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
