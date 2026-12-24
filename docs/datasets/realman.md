# RealMAN test → NS / BF / DoA manifests (6-mic ring + centre reference, 48k / 16k)

Adapter: `python/mapoc/datasets/realman.py`. Geometry: `configs/arrays/realman_sub6.yaml`.
License: **CC BY 4.0** → `license_class = commercial_ok`. Attribution is required: Yang et al., "RealMAN: A Real-Recorded and
Annotated Microphone Array Dataset for Dynamic Speech Enhancement and Localization", NeurIPS 2024.
Source: the HF mirror of AISHELL/RealMAN, test split only (`data/raw/realman-test-*`, see docs/Data_Audit_and_Authorization.md). Reference repo:
`external/RealMAN` = https://github.com/Audio-WestlakeU/RealMAN @ `373b7a23994466ee7bb9f477aa3ccce37e323cdf`. The
repo has no LICENSE file. Its README states that the dataset is CC BY 4.0. Only geometry and conventions were read from it,
and no code was copied verbatim.

## Manifests

| manifest | fs | items | M | references |
|---|---|---|---|---|
| `realman_test_sub6_48k` | 48k native (mic/near/noise are bit-exact PCM_16; dp is FLOAT) | 350 | 7 | clean_target, near_truth, noise_truth, doa_truth, activity |
| `realman_test_sub6_16k` | 48k → 16k `soxr_vhq` (FLOAT) | 350 | 7 | same |

* Items: 300 static-source utterances (50 each from OfficeRoom2, Cafeteria1, LivingRoom4, Classroom3, UndergroundParking2
  and BasketballCourt1), plus 50 moving-source utterances (10 each from OfficeRoom2, Cafeteria1, LivingRoom4, Classroom3 and
  BadmintonCourt2). They are drawn at random with seed 358. Static draws skip utterances whose ele/distance is unannotated (−10000).
  There are 6 speakers. Durations are 1.1–15.2 s (median 4.8 s). Per-item SNR at the reference mic is −19 to +22 dB (median +3.4 dB).
* `item_id` = file stem without `TEST_`, for example `S_OFR2_0023_0194` or `M_CAF1_0245_0126`. `group = {scene, speaker}`.
* `conditions`: scene, scene_type, moving_source, `rt60_s` (T60 from `scene_info.json`; None for the outdoor
  BasketballCourt1), `snr_db` (10·log10 of the near_truth/noise_truth power at the ref mic over the whole file),
  num_sources = 1, ambiguity = none, and talker_az/el/dist for static items.
* `clean_target` = the official `dp_speech` (direct-path target at **CH0**, see below), 1 ch. `target_def = direct_path@CH0`.
  `ref_mic = 0`.
* `near_truth` = the `test_raw` `ma_speech` recording (reverberant speech at all M mics; it includes the low ambient floor
  of the speech session). `noise_truth = mixture − near_truth`. **Verified:** the official mixture is exactly ma_speech + noise.
  The least-squares gain of the speech in the mix is 1.008, and |corr(noise_truth, near_truth)| ≤ 0.09 over 80 items. The
  test asserts `mic − near − noise = 0`.
* `doa_truth`: static items use `{"static": true, "sources": [{az_deg, el_deg, dist_m}]}`. Moving items use
  `{"static": false, "fs", "frames": [[k·fs/10, [[az, el]]], ...]}` at the native 10 Hz label rate. Label k holds for
  samples [k, k+1)·fs/10, the official SSL loader convention. The label count is ceil(N/4800) ± 1.
* `activity`: `near_st` = energy VAD on dp_speech (20 ms frames within 40 dB of the 99th-percentile frame, gaps < 200 ms
  bridged, runs < 100 ms dropped). `double_talk: []` is kept so that every activity file has the same keys.
* Derived files: `data/derived/<manifest>/<item_id>/{mic,clean_target,near_truth,noise_truth}.wav, doa_truth.json,
  activity.json, verify.json` (4.39 GB at 48k, 2.80 GB at 16k).

## What was extracted (selective, via libarchive; RARs are never fully unpacked)
`data/extracted/realman/test/`: 350 utterances × all 32 channels, so that other sub-arrays are cheap to build.
* `ma_noisy_speech/` 11,200 FLAC, 1.93 GB
* `ma_speech/` (from `test_raw`) 11,200 FLAC, 1.71 GB
* `dp_speech/` 350 FLAC, 0.11 GB
* `selection.json`: the seed and keys.

Header checks (all 350 × 32): 48 kHz, mono per channel file, **PCM_16**, equal lengths across the 32 channels.
dp_speech is 48 kHz, mono, **PCM_24**, with exactly the mixture length. The mixture length equals `real_ed − real_st` from the label CSV.
No `.partial` file is read. The member paths are checked (no absolute paths, no `..`).

## Geometry, channel order and frame
`audiowu_high_array_geometry()` in `external/RealMAN/baselines/SSL/utils_.py` gives the following layout. CH0 is the centre.
CH1–8, CH9–16 and CH17–24 are 8-mic rings of radius 3, 6 and 9 cm. Mic k sits at 45°·(k−first) CCW from +x. CH25–27 lie on the x
axis (−12, +12, +15 cm) and CH28–31 are vertical (±4.5, ±9 cm). Each utterance is stored as `<name>_CH<k>.flac`.

`realman_sub6` = CH0 + six mics of the r = 6 cm ring: CH9, 10, 12, 13, 14 and 16 at 0°, 45°, 135°, 180°, 225° and 315°. The ±90° mics
CH11 and CH15 are dropped. The result is a near-circular hexagon that is symmetric about both axes, with an aperture of 12 cm (the 358H target is
a 9.3 cm UCA6). The minimum spacing is 4.6 cm, so spatial aliasing starts at about 3.7 kHz. **CH0 is included because
dp_speech is defined at CH0**. That makes M = 7 with `ref_mic = 0`. The array is planar, so elevation is not resolvable. Centroid = CH0 =
origin. The project frame uses the RealMAN geometry frame as is (+x = azimuth 0°, +z up).

**Label convention:** `angle(°)` in [0, 360) is CCW from +x in that frame. The adapter converts it to (−180, 180]. `ele` is in
degrees, observed range −1.6 to 17.6°; its sign was not independently verified. `distance` is in metres. A value of −10000 means
not annotated and is stored as `null`.

## Verification (`python -m mapoc.datasets.realman verify`; report in `data/derived/<manifest>/verify.json`)
80 random items (60 static, 20 moving). SRP-PHAT from `mapoc.proto.doa.DoaProto('srp_phat')` uses a 0.5 s window, 0.1 s
update, 300–4000 Hz and a 1° grid, and is scored on dp-VAD-active frames:

| signal | static: median err / acc@20° | moving: median err / acc@20° |
|---|---|---|
| speech-only recording (`near_truth`) | **0.9° / 0.97** | **1.8° / 0.97** |
| mixture (`mic`) | 2.1° / 0.74 | 12.3° / 0.55 |
| speech-only, if labels were clockwise | 84° | 90° |

This confirms the geometry, the channel order, the azimuth direction (CCW) and the moving-label timing. On the mixture, the failures
come from scenes with strong directional noise. In Cafeteria1, the static median error is 68° even at +1.5 dB, while the speech-only error
is 0.7°. BadmintonCourt2 moving items reach −10 dB SNR. The labels themselves are correct in those cases.
The 16k manifest gives the same DoA numbers.

**dp target alignment.** Band-limited (200–6000 Hz) GCC-PHAT was run between dp_speech and the CH0 speech-only recording.
Plain cross-correlation is not usable for this because it is broad and pitch-periodic on voiced speech.
* Static, 48 kHz: median lag **+0.32 samples**, p10–p90 −0.68 to +0.91, 82% within ±1 sample, max 3.4 samples (0.07 ms).
  The same holds against the mixture.
* 16 kHz: median +0.07 samples, 100% within ±1 sample.
* Moving: the whole-file lag is not well defined, because the direct-path filter varies with time. Most items are within ±3–5 samples at 48k,
  and one outlier shows no clear peak.

So dp_speech is sample-aligned with CH0 to within about 1 sample, and no shift is applied. **Caveat for 48 kHz SI-SDR:** a residual
±1–3 sample offset is a large phase error above about 5 kHz. Full-band SI-SDR on the 48k manifest is therefore pessimistic for
some items. A lag-tolerant or band-limited SI-SDR would address this. It is not implemented, and the protocol uses full-band SI-SDR on the
16k manifest.
dp_speech is a filtered *estimate* of the direct path (official method). It carries only about −1 to −10 dB of the
reverberant speech energy, so SI-SDR against it also penalises keeping early reflections.

## Rebuild
```
.venv/bin/python -m mapoc.datasets.realman all        # extract → build 48k → build 16k → verify (≈ 10 min, ~11 GB written)
# or stage by stage:
.venv/bin/python -m mapoc.datasets.realman extract
.venv/bin/python -m mapoc.datasets.realman build --fs 48000
.venv/bin/python -m mapoc.datasets.realman build --fs 16000
.venv/bin/python -m mapoc.datasets.realman verify [--manifest data/manifests/realman_test_sub6_16k.jsonl]
```
To build other sub-arrays, add `configs/arrays/realman_<id>.yaml`, which must contain CH0, and run `build --array realman_<id>`.
All 32 channels are already extracted.
