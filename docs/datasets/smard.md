# SMARD → AEC-B manifests (6-mic UCA, R = 1, far-end only)

Adapter: `python/mapoc/datasets/smard.py`. Geometry: `configs/arrays/smard_uca_sub6.yaml`.
License class: **unknown**. The official page states no license and only asks for citation of Nielsen, Jensen,
Jensen, Christensen, "The Single- and Multichannel Audio Recordings Database (SMARD)", IWAENC 2014.

## Manifests

| manifest | fs | items | M | R | references |
|---|---|---|---|---|---|
| `smard_uca_sub6_48k` | 48k native (PCM_24 copies) | 24 | 6 | 1 | render_ref, activity |
| `smard_uca_sub6_16k` | 48k → 16k soxr_vhq | 24 | 6 | 1 | render_ref, activity |

Items = 6 configurations (0021, 0121, 1021, 1121, 2021, 2121) × 4 speech excitations (anechoic TSP sentences
CA02_03, FA03_09, MD24_04, and EBU SQAM 50_male_speech_english; 5.9–10.4 s). `scenario = far_st`. There is no near-end talker,
so there is no near_truth or echo_truth (the mic contains echo plus room/mic noise at about −64 dBFS).

## What is in the zips (source: setup.txt in each zip; verified by headers and acoustics)
* `XYZW.zip` contains `<signal>_ch<k>_<label>.flac`: 48 kHz, 24-bit, mono, with equal lengths per signal (all checked).
  There are 20 signals (artificial: silence, sweep, MLS, pink/white noise, tones; music; speech). The played-back
  source files themselves are **not** in the zips. Instead, **ch8 (`OmniPower4296` / `OmniSource4295` / `DirLS`) is the
  loudspeaker feed recorded by the same interface**. Its noise floor is −101 dBFS, the same as the unconnected `ch16_dummy_mic`, while the
  mics are at about −64 dBFS. It is used as `render_ref` (sample-synchronous loopback, R = 1).
* Channels: ch1–6 = UCA_1A..6A, ch9–14 = UCA_1B..6B, ch17–23 = ULA_1C..7C, ch16 = dummy.
* From setup.txt: config digit X = loudspeaker type (0 OmniPower 4296, 1 OmniSource 4295, 2 directional), Y = loudspeaker
  position, W = array placement. In W = 1 configs, UCA A (r = 4 cm) is horizontal at room (5.385, 3.000, 1.059) m.
  In W = 0 configs, UCA B (r = 6 cm) is horizontal. Only the W = 1 configs (UCA A) are used. A r = 6 cm variant from
  the W = 0 configs would need another geometry file.
* Room B5-108 is 7.34 × 8.09 × 2.87 m. Temperature 19.9–20.2 °C. SPL ≈ 80 dB.
* `*_estimated_ir.zip` (estimated IRs, 12 s, 48 kHz) was not extracted except for the cross-check below.
  `setup_data.mat` is MATLAB v7.3 (HDF5) and was not read.

## Geometry and frame
Mic positions are setup.txt values (1 mm resolution) minus the centroid, rotated so that +x points to UCA_1A (room +y),
+y = room −x, +z = up. A UCA has no physical front. The ring is counter-clockwise with 60° steps, like `uca6_r4.63cm`,
but r = 4.0 cm. The adapter checks each config against the YAML (≤ 1 mm).
**Verification:** per-mic GCC-PHAT delays (1/16-sample resolution) of the loudspeaker against the loopback match the
geometric path differences with an RMS error of 0.12–0.27 samples (1.3 samples for the directional loudspeaker on the far
position). The mirrored hypothesis (room frame left-handed / channel order reversed) gives about 6 samples RMS error, so
channel order and handedness are confirmed. The per-item value is stored in `conditions.tdoa_rms_err_samples`.

## Delay / alignment
The bulk delay from loopback to mic (mean over the 6 mics) is 13.9 / 7.0 / 14.6 / 7.3 / 14.2 / 7.1 ms for configs 0021 / 0121 /
1021 / 1121 / 2021 / 2121. This equals the acoustic propagation delay (c = 331.3 + 0.606·T) plus a small excess of −0.14 to
+0.59 ms (loudspeaker acoustic centre / converter). The interface latency is therefore compensated. Cross-check: the peak of
`0021_estimated_ir_ch01_UCA_1A.wav` is at sample 664, the same as the GCC-PHAT lag for that mic.
Stored per item: `est_bulk_delay_ms`, `acoustic_delay_ms`, `excess_delay_ms`. The loudspeaker direction in the array frame is
`loudspeaker_az/el_deg/dist_m` (az 44–53°, 2.2–4.9 m).

## Activity
`far_st` is set where the loopback, delayed by the bulk delay, is within 40 dB of its peak frame (20 ms frames,
100 ms hangover). This covers about 62 % of the samples on the first item. near_st and double_talk are empty.

## Sanity check (smoke numbers, not results)
* Smoke PBFDAF (`aec_pbfdaf_16k` params) **diverges** on SMARD: ERLE −26 to −35 dB at 16k and 48k (first 4 items). Adding a
  −60 dB floor to the reference does not help.
* Oracle whole-file least-squares lpb→mic fit gives **+9.9 to +26.4 dB** ERLE on all 24 items, all 6 mics consistent.
* The same PBFDAF with an absolute regulariser added (diagnostic script only, the repo prototype was not changed) gives
  **+4.0 to +11.4 dB** on all 24 items (16k).
  The reference and alignment are therefore correct. The smoke PBFDAF normalisation is not robust (`python/mapoc/proto/README.md`); the evaluated AEC baselines are the C++ modules.

## Rebuild
```
.venv/bin/python -m mapoc.datasets.smard     # verify zip SHA-256 vs download log, extract, build 48k + 16k (~75 s)
```
Extracted files (only ch1–6, ch8 of the 4 speech signals, setup.txt/png) go to `data/extracted/smard/<config>/`.
