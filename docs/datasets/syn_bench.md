# SYN benchmark sets (syn_bench_enh / syn_bench_aec)

Configs: `configs/synth/syn_bench_enh.yaml`, `configs/synth/syn_bench_aec.yaml`. Generator: `mapoc.datasets.synth` / `syn_track`.
These are separate from the `syn_smoke_*` sets. real_or_sim = synthetic, reported on their own leaderboard.
The tuning sets `syn_dev_enh_*` / `syn_dev_aec_*` (`configs/synth/syn_dev_*.yaml`, 8 items per array, seeds 4101 / 4102)
come from the same generator with **disjoint speakers and noise recordings** (below, and `docs/Evaluation_Protocol.md` §1.1).

## Manifests (128 items each, 10 s, 32 per array)

| manifest | fs | native_fs | arrays | content |
|---|---|---|---|---|
| `syn_bench_enh_16k` / `_48k` | 16k / 48k | 16000 | uca6_r4.63cm (mandatory M=6), uca4, uca8, ula6_d3.5cm | near_only; SNR 0/5/10 dB (cycled); RT60 0.2–0.6; noise 2/3 diffuse (8 sources), 1/3 point |
| `syn_bench_aec_16k` / `_48k` | 16k / 48k | 16000 | same | R = 1; scenarios cycled far_st / far_st_then_dt / double_talk / far_st_path_change (8 each per array); SER −10/−5/0/5 dB; SNR 20/30 dB vs near (ENR for far-end-only scenes) |

References: mic, near_truth, clean_target (direct+early 50 ms @ mic0), echo_truth, noise_truth, render_ref (AEC), doa_truth,
activity.

## Material and license
* Speech: LibriSpeech test-clean (CC BY 4.0), near/far speaker-disjoint lists
  `data/lists/librispeech_test-clean_{near,far}_rel.txt`. These are the existing lists rewritten with data-root-relative paths. The original
  lists hold absolute `/mnt/models/...` paths that do not exist on this machine.
* Noise: MUSAN `noise/free-sound` "Background noises" (ANNOTATIONS), 30 recordings ≥ 20 s, public domain, 16 kHz mono
  (`data/lists/musan_noise_background.txt`). They are split by file into 22 bench / 8 dev recordings, and the LibriSpeech
  near/far pools by speaker: every 4th speaker of each sorted pool goes to dev (`python -m mapoc.datasets.librispeech`,
  `split_noise_list`). Only `musan/noise/` was extracted, to `data/extracted/musan/` (930 WAV,
  687 MB). The archive SHA-256 matches the download log (86d1061c…). Each scene uses one recording (`noise_per_scene: 1`), and
  the 8 diffuse point sources take different random segments of it.
* RIRs: pyroomacoustics image-source shoebox 6 × 5 × 3 m.
* license_class = commercial_ok (strictest of CC BY 4.0 / public domain / generated). CC BY requires attribution of LibriSpeech
  and MUSAN.
* 48 kHz sets are made from 16 kHz material upsampled with soxr VHQ. Items carry native_fs = 16000, resampler = soxr_vhq,
  conditions.upsampled = true, and source_bandwidth_hz = 8000 (also set at 16k). Use them for functional/performance tests only, not for
  fullband accuracy.

## Generator extensions (backward compatible; absent keys reproduce the old behaviour)
* `synth.SceneSpec.path_change_frac` (+ `path_change_move_m` = (0.4, −0.3, 0) m, `path_change_yaw_deg` = 60°): at this fraction
  the device (array + loudspeaker) is moved and rotated, and the echo switches to the RIRs of the new pose (talker/noise paths are
  unchanged). Scenario `far_st_path_change` uses 0.5, and the change sample is in `conditions.path_change_sample`.
  Check: a filter fitted on the first half gives 17–21 dB on the second half, versus 23–26 dB re-fitted. The built-in loudspeaker's
  direct path (~9 cm) dominates, so a device move is a moderate (~6 dB) path change.
  Stronger changes can be set through `sample: {path_change_move_m: ..., path_change_yaw_deg: ...}`.
* syn_track config keys: `source_fs`, `noise_per_scene`, `noise_label`, `workers` (parallel; identical output),
  `balance` (cycle listed sample keys per item instead of random draw). List files may hold data-root-relative paths.

## Timing (16 cores, workers 8)
enh 16k 28 s, enh 48k 39 s, aec 16k 44 s, aec 48k 61 s (≈ 3 min total). Disk: 1.5 / 4.4 / 1.7 / 5.1 GB (float32 WAV).

## Sanity check (smoke PBFDAF, uca6, far-end-led scenarios, 12 items; not results)
16k ERLE mean 4.9 dB (median 9.1); 48k 4.4 (median 9.0). Path-change items reach 11–14 dB. Some far_st items diverge (−15 dB),
which is the same prototype instability as on SMARD. With an absolute regulariser, all 8 uca6 far_st items reach 10–14.7 dB.

## Rebuild
```
.venv/bin/python -m mapoc.cli derive syn configs/synth/syn_bench_enh.yaml
.venv/bin/python -m mapoc.cli derive syn configs/synth/syn_bench_enh.yaml --fs 48000
.venv/bin/python -m mapoc.cli derive syn configs/synth/syn_bench_aec.yaml
.venv/bin/python -m mapoc.cli derive syn configs/synth/syn_bench_aec.yaml --fs 48000
```
