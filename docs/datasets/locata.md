# LOCATA dev → DoA manifests (DICIT 7-mic ULA, benchmark2 12-mic, 48 kHz)

Adapter: `python/mapoc/datasets/locata.py`. Geometry: `configs/arrays/locata_dicit_sub7.yaml` and
`configs/arrays/locata_benchmark2.yaml`.
License: **ODC-By 1.0** → `license_class = commercial_ok`. Attribution is required: Evers et al., "The LOCATA Challenge: Acoustic
Source Localization and Tracking", IEEE/ACM TASLP 2020. Source: `data/raw/locata/dev.zip` (Zenodo 3630471, final release).
Reference code (MATLAB, ODC-By 1.0 headers, read only):
* `external/sap_locata_io` = https://github.com/cevers/sap_locata_io @ `632468f49b13ca5a9f2f51c064d91183c06622fa`
* `external/sap_locata_eval` = https://github.com/cevers/sap_locata_eval @ `2787cdabf21bc96453c0d4f3c66db9c9c9f40434`

## Manifests

| manifest | fs | items | M | references |
|---|---|---|---|---|
| `locata_dev_dicit` | 48k native (FLOAT copy of 7 of 15 channels) | 11 | 7 | doa_truth, activity, close_talk (single-source tasks) |
| `locata_dev_benchmark2` | 48k native (`mic` points to the extracted 12-ch WAV; no copy) | 11 | 12 | same |

* Items = every dev recording of tasks 1–4 for that array: task1 rec1–3, task2 rec1 and rec3, task3 rec1–3, task4 rec1–3.
  Durations are 3.2–62.6 s, about 6.4 min per array in total. `item_id = task<T>_rec<R>_<array>`. `group = {task, recording, talker}`.
* Official tasks: 1 single static source, 2 multiple static, 3 single moving, 4 multiple moving (all with static arrays).
  **Tasks 5/6 (moving arrays) are skipped**, as are the Eigenmike and the hearing-aid dummy ("dummy").
* `conditions`: task, task_def, moving_source, num_sources, source names, ambiguity, rt60_s = 0.55 (the published value for the LOCATA room, not measured here),
  duration, and the measured array-pose stability (`array_pos_max_dev_m`, `array_rot_max_dev_deg`). The build fails if the array
  moves by more than 2 cm or 1°. Task 1 items also carry talker_az/el/dist.
* `doa_truth`:
  * task 1: `{"static": true, "sources": [{az, el, dist}]}`. This is the circular mean / median over frames. The build asserts
    an azimuth spread below 5°.
  * tasks 2–4: `{"static": false, "fs": 48000, "frames": [[sample, [[az, el], ...]], ...]}` on a **10 ms grid of array
    samples**. Source positions are linearly interpolated from the ~120 Hz OptiTrack track at the sample's absolute time, taken
    from `audio_array_timestamps`. Only sources whose official VAD is 1 at that sample are listed. Frames outside the OptiTrack
    span are omitted.
* `activity`: `near_st` = union over sources of the official `VAD_<array>_<source>.txt`, a per-array-sample VAD at the array.
  `per_source` holds the per-source runs. `double_talk: []` is kept so that every activity file has the same keys. The evaluator reads
  only run lists and ignores informational keys.
* `close_talk` (tasks 1 and 3) = `audio_source_<src>.wav`, the loudspeaker feed or talker headset. It is only approximately aligned.
* No `clean_target` and no `ref_mic`. These manifests are for DoA (and BF with oracle DoA) only.

## What was extracted
`data/extracted/locata/dev/task{1..4}/recording*/{dicit,benchmark2}/`: 258 files, 6.00 GB, streamed from the zip. Member paths
are checked. Header checks for every recording: 48 kHz. `audio_array_dicit.wav` has 15 ch and `audio_array_benchmark2.wav` has 12 ch,
both DOUBLE. The number of audio timestamps equals the number of samples, and the fs implied by the timestamps is 48 kHz (±1 Hz). The VAD length
equals the number of samples. The `required_time`, array and source position tables share timestamps, with all valid flags = 1 in the dev tasks used.

## Geometry and coordinate conversion
Following `get_truth.m`, the array-local source vector is `v = Rᵀ(h − p)`, where (p, R) is the array pose and h is the source position
(room frame). Per `mycart2sph.m`, LOCATA azimuth 0 points along **local +y**, with az = atan2(y, x) − 90°, and elevation is a colatitude.
The project frame is +x front, +y left, +z up, so `x' = y_loc, y' = −x_loc, z' = z_loc`, a −90° rotation about z with
det = +1. Project azimuth therefore equals LOCATA azimuth, and project elevation = 90° − LOCATA colatitude.
Mic positions come from the `mic<k>_xyz` columns of `position_array_<arr>.txt` (median over frames), mapped to local
coordinates with the same transform. The origin is the **centroid of the selected mics**, and DoA truth is computed from that centroid.
Wav column k = LOCATA mic k+1.

* **DICIT sub-array** `locata_dicit_sub7`: in local coordinates the 15-ch DICIT array is a nested line along local x at
  ±0.96, ±0.64, ±0.32, ±0.16, ±0.08, ±0.04 and 0 m, plus mic8 and mic15 0.32 m above the outer mics. Seven central mics are used:
  LOCATA mic 4, 5, 6, 7, 9, 10, 11, which are wav channels 3, 4, 5, 6, 8, 9, 10, at −16, −8, −4, 0, 4, 8, 16 cm along the project y axis. The aperture is 32 cm.
  This is a linear array, so `ambiguity = cone` (front/back mirror about the array axis).
* **benchmark2** `locata_benchmark2`: all 12 mics on the robot-head prototype, a 3-D layout with 12 cm aperture, `ambiguity = none`.
* The YAML files were generated from task1/recording1 (`python -m mapoc.datasets.locata configs`). Every recording's measured
  geometry agrees with them to < 0.5 mm (the build enforces < 1 cm). The manifest stores each recording's measured geometry.

## Verification (`python -m mapoc.datasets.locata verify`; report in `data/derived/locata_dev_<array>/verify.json`)
SRP-PHAT from `DoaProto('srp_phat')` uses a 0.3 s window, 0.1 s update, 300–4000 Hz, a 1° azimuth grid and 1 source. It is scored on
VAD-active frames against the truth at the window centre. For multi-source tasks the error is taken to the nearest active source. For DICIT,
both estimate and truth are folded to the front half-plane.

| array | median of per-item median az error | mean acc@20° | single-source tasks (1, 3) | with mirrored (CW) convention |
|---|---|---|---|---|
| dicit (7-mic ULA) | **2.4°** | 0.95 | 2.05° | 33.8° |
| benchmark2 (12-mic 3-D) | **1.7°** | 0.97 | 1.55° | 30.1° |

Per-item medians are 0.0–12.6° for DICIT and 0.2–8.4° for benchmark2. The largest errors are in task2 rec3 (3 simultaneous sources, single-source SRP).
benchmark2 has no front/back ambiguity, so its result confirms both the handedness and the look direction of the frame transform.

## Rebuild
```
.venv/bin/python -m mapoc.datasets.locata all          # extract (6 GB) → configs → build both arrays → verify (≈ 5 min)
# or: extract | configs | build [--array dicit|benchmark2] | verify [--array ...]
```
eval.zip is not used yet. The final Zenodo release of eval.zip includes `position_source_*` (328 files) and `VAD_*` files,
so the same adapter should work on it after parameterising `zip_path()` and the `dev/` prefix. This was not tested.
