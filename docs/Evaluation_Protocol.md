# Evaluation protocol (locked 2026-12-09)

Scope: offline evaluation of the four functions (NS, DoA, BF, AEC: per-mic M→M and single-channel 1×1) on the PTL 358H PoC. The protocol fixes the
data, the targets, the metrics, the aggregation and the comparison rule, so that numbers from different methods
and different weeks can be compared. It is enforced by `configs/protocol/lock.json` (see §8).

## 1. Data

| split | manifest | content | use | licence class |
|---|---|---|---|---|
| test | `syn_bench_enh_16k/48k` | SYN, 4 arrays × 32 scenes (uca4/6/8 r=4.63 cm, ula6 d=3.5 cm), near-end + diffuse / point MUSAN noise, RT60 0.2–0.6 s | NS, BF, DoA | commercial_ok |
| test | `syn_bench_aec_16k/48k` | SYN, same arrays, echo + near + noise, SER −10…5 dB, scenarios far-ST / DT / path change | AEC (uca6 subset = M=6 R=1 mandatory) | commercial_ok |
| test | `realman_test_sub6_16k/48k` | RealMAN test, 350 real recordings, 7-mic sub-array (centre + 6 ring), recorded noise | NS, BF, DoA | commercial_ok (CC BY 4.0) |
| test | `locata_dev_dicit`, `locata_dev_benchmark2` | LOCATA dev tasks 1–6 (real, static and moving) | DoA | commercial_ok (ODC-By) |
| test | `smard_uca_sub6_16k/48k` | SMARD real loudspeaker playback, UCA 6, far-end single talk | AEC (real) | **unknown → internal only** |
| test | `aecc_test_icassp2022_16k/48k` | AEC Challenge 2022 real test clips, mono | AEC (real, M=1) | **unknown → internal only** |
| test | `syn_bench_aecn_16k` | as `syn_bench_aec` but noise at SNR 0 / 5 / 10 dB (diffuse ×2 : point ×1), seed 3103 | full chain AEC → BF → NS (low SNR) | commercial_ok |
| test | `syn_bench_aeci_16k` | as `syn_bench_aec` plus an interfering talker (SIR 0 / 5 / 10 dB, 45–180° from the target, speakers disjoint from near and echo) over diffuse noise at 20 dB SNR, seed 3104; the interferer is part of `noise_truth` | full chain AEC → BF → NS (interferer) | commercial_ok |
| test | `syn_bench_aec_16k/48k_mic0`, `smard_uca_sub6_16k/48k_mic0` | single-channel views (§1.5) of the two multi-mic AEC sets: mic 0 only | AEC 1×1 (C=1, R=1) | as the source set |
| test | `dipco_eval_u03_min2s` | DiPCo eval, device U03, 1389 utterances ≥ 2 s, 5 dinner-party sessions, 7 mics (6 ring r = 35 mm + centre) | NS, BF (real meeting, no clean target) | commercial_ok (CDLA-Permissive-1.0) |
| test | `ami_es2008a_array1_min2s` | AMI ES2008a (Edinburgh), circular Array1 (8 mics, r = 10 cm), 82 segments ≥ 2 s, 4 talkers | NS, BF (real meeting, no clean target) | commercial_ok (CC BY 4.0) |
| test | `dns5_dev_test_headset`, `dns5_dev_test_speakerphone` | DNS Challenge 5 dev-test noisy calls, 48 kHz mono, 641 / 600 clips | NS (single channel, no clean target) | **unknown → internal only** |
| test | `starss23_mic_eval_speech` | STARSS23 v1.2.0 eval, tetrahedral MIC 4 ch, 24 kHz, 73 recordings with speech | DoA (real, multi-event, speech scored) | commercial_ok (MIT) |
| dev | `syn_dev_enh_*`, `syn_dev_aec_*` (incl. `_mic0` views), `syn_dev_aecn_16k`, `syn_dev_aeci_16k` | same generator, different seeds, **disjoint speakers and noise recordings** (§1.1) | tuning only | commercial_ok |
| dev | `dipco_dev_u03_min2s`, `starss23_mic_dev_speech` | DiPCo dev sessions (disjoint from eval), STARSS23 dev | tuning only | commercial_ok |

1.1 SYN dev/test separation: LibriSpeech test-clean speakers are split near/far (disjoint), then each pool is split
by speaker (every 4th speaker of the sorted pool → dev: 5 of 20). MUSAN background recordings use the same rule
by file (8 dev / 22 bench). See `python/mapoc/datasets/librispeech.py`.

1.2 **Tuning rule.** Parameters may be chosen on `syn_dev_*` only. A test-set number obtained after looking at
that test set and changing parameters must be labelled "tuned on test" and is not a protocol result.

1.3 SYN items at 48 kHz are made from 16 kHz speech (band-limited to 8 kHz, `conditions.upsampled`). They are
valid for functional / compute / latency checks but not as 48 kHz fullband quality evidence. Fullband (>8 kHz)
quality comes from RealMAN 48k only (and, without truth, DNS 5 at 48 kHz).

1.4 Selection rules for the real recordings without truth (each is applied when the manifest is built, so the locked
manifest is the full definition):
- **DiPCo / AMI: utterances ≥ 2 s** (`--min-dur 2`). DNSMOS scores 9 s windows, so shorter clips are mostly
  padding, and adaptive beamformers need time to converge. AMI segments that contain only vocal sounds (laughter,
  cough) are dropped.
- **STARSS23: speech events only** (`--speech-only`, classes 0 femaleSpeech / 1 maleSpeech). The PoC localises talkers.
  The other 11 classes stay in the truth file as `other_events`, and recordings without any speech are excluded.
  This is not the official SELD score.
- **AMI: Array1 only.** In the downloaded ES2008a, `Array2-06` and `Array2-07` are byte-identical and several
  pair delays exceed the array diameter.
- **Array geometry.** DiPCo has 6 mics on a 35 mm circle plus a centre mic (paper §2.2), and AMI Edinburgh has
  8-mic UCAs of r = 10 cm (AMI meeting-room page). Channel numbering is not published for either, so it was
  checked on the audio with `scripts/check_array_geometry.py`: the correlation between pair distances
  estimated from the GCC-PHAT delay extremes and the adapter geometry is 0.95 (DiPCo) and 0.94 (AMI). The
  rotation sense is unknown, which only mirrors the array. These geometries are good enough for beamforming
  with estimated steering, but not for absolute DoA (there is no DoA truth for either set anyway).

1.5 **Single-channel views** (`python -m mapoc.datasets.channel_view <manifest> --mic 0`). The product may not run
a per-mic AEC, so the 1×1 condition (one mic, one reference) is scored on the same recordings as M→M: mic 0 is
written as a 1-channel item and every per-mic truth (`echo_truth`, `noise_truth`, `near_truth`) is cut to the same
channel; `render_ref`, `activity` and the single-channel targets are the source files. Item keys, conditions and
groups are unchanged, so `mapoc compare` pairs a 1×1 run with an M→M run item by item. The metrics are the same
code; on a 1-channel item, "mean over mics" is the single mic. AECC is natively 1×1 and has no view.

## 2. Targets (what "clean" means)

| task | reference | defined as |
|---|---|---|
| NS | `clean_target` | SYN: direct path + 50 ms early reflections at the ref mic. RealMAN: official direct-path speech at CH0 |
| NS / BF (DiPCo, AMI, DNS 5) | none | `close_talk` (headset / lapel) is **not** a target: it has cross-talk and is not sample-aligned. Only non-intrusive scores apply |
| BF | `near_truth` at the ref mic (**speech image**) for `bf_sd_nr`; `clean_target` for the secondary SI-SDR | — |
| AEC | `near_truth` per mic (near-end image incl. reverberation); `echo_truth`, `render_ref` | — |
| DoA | `doa_truth` (static or time-varying), scored only where the target is active | az CCW from +x, el above x-y |

Why BF has its own primary reference: a distortionless beamformer keeps the target signal *as it arrives at the
array*, not mic0's early reflections. SI-SDR against `clean_target` therefore penalises any beamformer for a
property it does not claim. We verified this for DAS: the C++ output equals an independent Python DAS, and
SI-SDR drops from 10.9 to 7.0 dB purely through the target definition. That SI-SDR is reported as a secondary
metric with this caveat.

## 3. Processing conditions

Streaming, one runner hop = 10 ms, file-level `reset()`, no look-ahead beyond what a module declares. Outputs are
shifted by the module's declared `latency_samples()` before scoring. Each module's declared latency is checked
against a cross-correlation measurement by `mapoc_latency` (ctest `latency_declared_vs_measured`, 16 and 48 kHz).
Oracle information must be labelled in the run name:
- `steer: oracle` uses the true source direction for BF; `estimated` steers from the causal SRP-PHAT tracker run on the same blocks.
- `noise_cov: oracle` uses the true noise signal for the MVDR noise statistics. This is an upper bound and never a deployable number.
- `align: estimated` (AEC front-end bulk delay) uses the adapter's cross-correlation estimate, not truth.

## 4. Metrics

Primary metrics decide rankings. Secondary metrics explain them. A metric is computed only where its truth exists; otherwise it
is N/A with a reason (`summary.json: not_applicable`), never zero.

| task | primary | secondary |
|---|---|---|
| NS | SI-SDRi (dB), PESQ-WB, ESTOI; real data without truth: DNSMOS OVRL | STOI, DNSMOS SIG/BAK/OVRL Δ, LSD (48 kHz, >8 kHz band) |
| NS / BF, real without truth (DiPCo, AMI, DNS 5) | `dnsmos_ovrl_delta` (output − input, ref mic) | DNSMOS SIG / BAK (SIG drop = speech damage), WNG (BF) |
| BF | noise reduction `nr_db` and speech distortion index `sdi_db` (shadow filtering, §2); `snr_gain` | SI-SDRi vs `clean_target`, PESQ, ESTOI, DNSMOS, WNG (robustness) |
| DoA | MAE (°), acc@10°, acc@20° on active frames; recall / precision | median error, breakdown by SNR |
| AEC (SYN, linear; M→M and 1×1) | ERLE far-end single talk (mean over mics); near SI-SDR during double talk; convergence time | re-convergence after path change; ERLE in DT (`erle_dt_linear`) |
| AEC (non-linear, e.g. AEC3) | ERLE far-ST, near SI-SDR DT | `conv_time_proxy_s` (mic/out track; includes suppression), DNSMOS |
| AEC (real) | ERLE far-ST (SMARD, AECC far-ST clips) | DNSMOS on output; AECMOS not available |
| all | algorithmic latency (ms), p99 compute per block (µs), RTF, deadline misses | e2e estimate = buffering + algorithmic + p99 compute |

Definitions (implementation: `python/mapoc/eval/metrics.py`, `registry.py`):
- `sdi_db = 10 log10( E|y_s − x_ref|² / E|x_ref|² )`, where `y_s` is the BF weights applied to `near_truth` (shadow) and `x_ref` is `near_truth` at the ref mic.
- `nr_db = 10 log10( E|v_ref|² / E|y_v|² )` on `noise_truth`. Both follow Benesty et al. and measure noise reduction separately from speech distortion.
- PESQ: ITU-T P.862.2 wide-band at 16 kHz via the `pesq` package; 48 kHz input is resampled first.
- DNSMOS: Microsoft P.835 model (`sig_bak_ovr.onnx`, vendored, CC BY 4.0), scored as in the official `dnsmos_local.py`. It is a proxy for a listening test.
- Latency classes, following the survey's tiers, by **algorithmic latency** = the measured input→output shift excluding block buffering
  and compute: ≤ 10 ms, ≤ 20 ms, ≤ 40 ms, offline. Under "window + look-ahead" accounting (as some papers use), add one hop.

## 5. Aggregation and comparison

- Per metric: mean, median, P90/P95, and a 95% bootstrap CI of the mean (2000 resamples). Resampling is clustered
  by `eval.group_by` where items share a recording condition (RealMAN: `scene`; SMARD: `config`; DiPCo: `session`). Otherwise it is iid
  (SYN scenes, LOCATA recordings, AECC / DNS 5 clips and STARSS23 recordings are independent items; AMI is one
  meeting with 4 talkers, too few clusters, so it is iid and the CI is optimistic).
- **Comparing two methods: `mapoc compare <run A> <run B>`.** It computes per-item paired deltas on the common items, with a bootstrap CI of the mean delta,
  win rate and Wilcoxon p.
  B is **better** than A on a dataset when the CI of the primary metric delta excludes 0 in B's favour **and**
  no other primary metric of that task is significantly worse beyond a tolerance: 0.5 dB for SDI / near SI-SDR,
  0.1 for PESQ, 0.02 for ESTOI. Report Δ with its CI, not just two means.
- Breakdowns: by array (`g_array`), SNR / SER, RT60 and scenario (`scripts/benchmark_report.py --by <column>`).
- Real and synthetic results are reported separately, never averaged together.

## 6. Reporting

Results go under `results/<suite>/` with `run.json` (config, host, processing errors), `metrics.csv` (per item),
and `summary.json` (aggregates, N/A reasons, licence label, protocol status of this scoring pass). Tables come from `scripts/benchmark_report.py`. Any table that
includes `unknown` or `non_commercial` data carries the licence label.

## 7. Known limits

- AECMOS and P.808 DNSMOS are not included. DNSMOS is computed on the ref-mic channel only.
- SYN 48 kHz is upsampled material (§1.3).
- PESQ / DNSMOS are trained on 16 kHz telephony-style speech. They correlate with, but do not replace, listening tests.
- LOCATA and AECC numbers come from 11 and 32 items respectively, so their CIs are wide.
- DiPCo has 5 sessions (clusters) and AMI is a single 17 min meeting, so these are spot checks of real meetings, not
  rankings with tight CIs. Neither has a clean target, and DNSMOS alone cannot separate "less noise" from "less
  speech". Look at SIG next to BAK.
- No commercially usable real echo data exists in the pool, multi-mic or mono (SMARD and AECC: licence unknown).
  This is the main remaining gap. It needs recordings on the PTL 358H itself.

## 8. Freeze mechanics

`python -m mapoc.cli protocol lock` writes `configs/protocol/lock.json`. It contains the sha256 of every protocol manifest, of the
evaluation code (registry, metric maths, statistics, comparison, DNSMOS wrapper and model) and of this document.
`python -m mapoc.cli protocol check` verifies the tree. Every scoring pass stores `protocol.locked` (lock date),
`protocol.manifest_locked` and `protocol.eval_code_match` in `summary.json`; `scripts/benchmark_report.py` marks runs that do
not match. Amendment 2026-12-09 (b): added the single-channel AEC views (§1.5) and corrected the wording of
`steer: estimated` (§3); no metric code changed, so earlier scores stand. Amendment 2026-12-12: added task `pipeline`
(full chain AEC → BF → NS, one output channel). The registry gained `PipelineCtx` (input and per-mic truth reduced to the
ref mic) and `pipeline` in the task list of the AEC, NS and perf metrics; no metric maths changed, so earlier scores stand
and only runs scored between the edit and the re-lock were re-scored. Amendment 2026-12-13: added the low-SNR echo sets
`syn_bench_aecn_16k` (test) and `syn_dev_aecn_16k` (dev), because the 20 / 30 dB noise of `syn_bench_aec` leaves a
beamformer nothing to remove; no code changed, earlier scores stand. Amendment 2026-12-13 (b): added the
interfering-talker sets `syn_bench_aeci_16k` (test) and `syn_dev_aeci_16k` (dev). The generator gained an optional
interferer (`interf_*` scene keys, off by default; existing sets regenerate sample-identical); no metric code changed.
Amendment 2026-12-24: (1) names only — this document was `docs/W3_eval_protocol.md`; experiment configs moved to
`configs/experiments/benchmark/`, results to `results/benchmark/`, run names lost the schedule-phase prefix (`w3_`); the
lock was rewritten for the new document path and text, the metric code and every manifest hash are unchanged, so all
earlier scores stand. (2) Added the device-effect stress set `syn_bench_aecx_16k` and its 1×1 view
`syn_bench_aecx_16k_mic0` (test; loudspeaker distortion, bulk delay, clock drift — `docs/Real_Device_Readiness.md`). The
generator gained the optional `speaker_nl_db`, `ref_delay_ms`, `clock_drift_ppm` scene keys (off by default; existing sets
regenerate sample-identical); no metric code changed. Changing a locked item means re-locking and re-scoring the affected runs. If only evaluation code changed,
`python -m mapoc.cli eval <run_dir> ...` re-scores the stored outputs and the audio does not need reprocessing. If a manifest
changed, rerun the configs on that manifest.

