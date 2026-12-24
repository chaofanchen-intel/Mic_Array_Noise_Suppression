# Real-device readiness, 2026-12-24

Work done before the 358H array recordings arrive, so that they can be evaluated on the day they arrive, and so
that the risks a real device adds are known in advance. No training, no change to tuned parameters; metrics code untouched (the protocol got one amendment, §8 of
`docs/Evaluation_Protocol.md`: the SYN-AECX test manifests and the renamed config / result paths). Four parts:

1. Causal render alignment for the AEC (streaming bulk-delay estimator) — replaces the offline whole-file estimate.
2. Device-effect stress set SYN-AECX — loudspeaker distortion, bulk delay, clock drift, separately and together.
3. Real-data ingest — 358H recording protocol, device-recording adapter (component mixing with exact truth),
   one-command re-run of the key algorithms, geometry template.
4. Real-time soak — the full chain released at sound-card cadence, P- vs E-core, idle vs loaded, CPU vs NPU.

## 1. Streaming render alignment

**Problem.** On a device the loudspeaker signal reaches the mics D samples after the render reference reaches the
AEC (buffers + acoustics). The linear AEC only models delays inside its filter (100 / 200 ms). The benchmark real-echo runs
(`align: estimated`) delayed the reference by a whole-file GCC-PHAT estimate made in Python — not causal, not
available on a device.

**Implementation.**
- `cpp/kernels/aec_delay.{h,c}` (portable C, caller memory, like the other kernels): band-envelope correlation.
  Per 10 ms block, B = 24 log-spaced band log-energies of render and reference mic (kstft frame), running-mean
  removed; per candidate lag l = 0..L (L = 500 ms / block) recursively averaged normalised correlation
  ρ_l = S_xy,l / √(S_xx,l S_yy,l), updated only where the render at t − l was active; output lag = argmax ρ, accepted
  when ρ ≥ 0.3 and stable (±1 block) for 0.5 s, relock only for a change ≥ 2 blocks; parabolic sub-block refinement.
  Robust to loudspeaker distortion and gain (log envelopes, not waveforms). Cost: two STFT analyses + 3·(L+1)·B MACs
  per block.
- `cpp/frontend/render_align.h`: delay line on the render, delay = max(0, estimate − headroom (one block + 2 ms));
  `mode stream` (estimator) or `mode fixed` (calibrated `fixed_ms`). The host resets the AEC / RES stages whenever the
  delay moves. Wired into `mapoc_run` for `--task aec` and `--task pipeline` (aux line `ref_align`), and into the
  experiment YAML as `align: stream | fixed` (`python/mapoc/run.py`). Stats in `run_item.json` (`ref_align`).
- Tests: `tests/cpp/test_aec_delay.cpp` (lock within 3 s and within one block at 16 / 48 kHz on a distorted,
  delayed echo; follows a 50 → 231 ms jump within 6 s; never locks on a silent render).

**Real data (AEC Challenge 2022 real clips, 1×1, 16 kHz, 32 clips; `configs/experiments/device_readiness/aec_*_align_*.yaml`).**

| | no alignment | offline whole-file estimate (benchmark) | streaming (new) |
|---|---|---|---|
| clips locked | – | – | 32 / 32 |
| lock time, median | – | – | 1.8 s |
| estimate − offline estimate, median abs | – | – | 3.0 ms (< 1 block) |
| linear pbfdaf_vss (tuned) ERLE, 16 far-end-only clips | 4.35 dB | 5.53 dB | 4.99 dB |
| + post-filter pf, ERLE | 6.89 dB | 7.98 dB | 8.19 dB |

The three large disagreements are clips where the offline estimate itself is unreliable (two "moving device" clips
with offline peak-to-median confidence ≈ 23, one with a negative offline delay of −42 ms, which no causal AEC can
use). Alignment is worth about 1 dB on these clips; it is not why the linear AEC reaches only ~5 dB on real
recordings (their delays are stable within a clip: per-3 s GCC-PHAT segments agree within ~1 ms on 14 of 16 far-end
clips). The ERLE of those clips is also bounded by their own background noise; only recordings with component
truth (part 3) can separate the two.

## 2. Device-effect stress set SYN-AECX

`configs/synth/syn_bench_aecx.yaml`: as syn_bench_aec (LibriSpeech near / far, MUSAN noise, uca6, 10 s, RT60
0.2–0.6 s), 72 items = 6 device profiles × 3 scenarios (far-end only, far-end then double talk, double talk) × 4,
balanced (`balance_mode: product`). Device effects (new `SceneSpec` fields, all off by default, so the existing sets
regenerate unchanged): `speaker_nl_db` (saturation + asymmetry distortion at a set level, 150 Hz low cut),
`ref_delay_ms` (echo behind the reference), `clock_drift_ppm` (echo time-scaled, windowed-sinc). Parameters chosen
a priori. Evaluated 1×1 on mic 0 (`configs/experiments/device_readiness/aecx_*.yaml`).

Mean ERLE over the clip, dB (near-end SI-SDR in double talk in brackets):

| profile | linear, none | linear, offline | linear, stream | +pf, stream | +pf+DF3, stream | WebRTC AEC3 | +DTLN-aec 128 ‡, stream |
|---|---|---|---|---|---|---|---|
| linear (control) | 14.9 (12.4) | 14.9 (12.4) | 14.9 (12.4) | 21.0 (11.7) | 47.6 (5.9) | 28.1 (1.4) | 27.9 (12.2) |
| distortion −30 dB | 14.1 (13.3) | 14.1 (13.3) | 14.1 (13.3) | 19.4 (12.9) | 44.8 (4.5) | 27.3 (3.0) | 27.9 (9.9) |
| distortion −20 dB | 15.8 (11.0) | 15.8 (11.0) | 15.8 (11.0) | 20.5 (11.1) | 42.3 (3.7) | 30.4 (1.1) | 26.9 (10.8) |
| 250 ms bulk delay | −0.1 (1.1) | 14.0 (10.9) | 7.7 (9.4) | 9.0 (10.7) | 16.6 (3.6) | 24.0 (3.0) | 11.8 (10.6) |
| 50 ppm clock drift | 9.1 (8.4) | 9.1 (8.4) | 9.1 (8.4) | 11.3 (7.8) | 35.9 (4.2) | 28.0 (2.6) | 27.2 (10.3) |
| all: −25 dB, 120 ms, 20 ppm | 0.1 (−2.9) | 12.2 (6.9) | 6.8 (4.4) | 17.2 (5.9) | 39.8 (0.2) | 26.5 (0.6) | 20.3 (7.7) |

Findings:
- **Loudspeaker distortion up to −20 dB does not limit the linear AEC** at its present level (~15 dB); it is not the
  reason for the low ERLE on the real AEC Challenge clips either.
- **Bulk delay beyond the filter disables the linear AEC** unless the render is aligned. After locking (~1.2 s) the
  streaming alignment equals the offline one — ERLE over the second half of the far-end-only clips, 250 ms profile:
  17.4 / 16.9 / 18.5 / 25.1 dB (streaming) against 17.5 / 17.2 / 18.0 / 26.0 dB (offline); the full-clip gap is the
  start-up lock plus re-convergence after the reset. On a device: keep the delay across sessions (`fixed`, from a
  calibration) and run the estimator as a change detector.
- **Clock drift is the largest open risk for the classical chain**: 50 ppm costs the linear AEC 5.8 dB ERLE and the
  near end 4 dB, the post-filter chain 9.7 dB ERLE. Alignment cannot fix it (the delay changes continuously).
  WebRTC AEC3 and the DTLN-aec ‡ RES are insensitive. Whether the 358H loopback shares the mics' clock decides
  whether a drift compensator (reference ASRC from a drift estimate; not implemented) is needed.
- WebRTC AEC3 does not need the front-end alignment (its own delay estimator); putting ours in front of it costs
  2–3 dB because of the resets.

## 3. Real-data ingest

- `docs/358H_Recording_Protocol.md`: what to ask the hardware owner first (geometry, channel order, loopback, **shared
  clock**, bypassable capture DSP), room set-up, fixed recording settings, the take list (~1 h: calibration, echo
  per volume step, near end per position, interferer, noise types, live takes), session YAML, arrival checks.
- `python/mapoc/datasets/device_rec.py`: session YAML → manifests. *mix* items sum component recordings (echo with
  its loopback, near end, noise, interferer) at sampled SER / SNR / SIR: real device acoustics and loopback path,
  exact per-component truth (`real_or_sim: derived_semi_synthetic`, `capture_chain: replay_rerecord`); clipped
  components are refused. *raw* items are live recordings (no component truth; ERLE on far-end-only, DNSMOS, DoA).
  The whole-file delay estimate is stored for `align: estimated`.
- `scripts/eval_device_recordings.py --manifest <name> [--run]`: clones the tuned benchmark configs onto the new manifest (AEC:
  linear / +pf / +pf+DF3 / AEC3 / +DTLN ‡; chain B commercial and ‡; NS: OM-LSA / DF3 / RNNoise / GTCRN ‡; BF: DAS /
  MVDR / mvdr_rtf / GEV / mvdr_rtf+DF3 mask; DoA: SRP-PHAT / +DF3 mask) with a scenario filter per task, runs them
  and prints the report.
- `configs/arrays/ptl358h_TEMPLATE.yaml`: geometry template with the frame conventions.
- Verified end to end on a fake session (synthetic "recordings" in the device layout: 6 mics + 1 loopback channel):
  manifests build, all 28 generated configs run and score; tests `tests/python/test_device_rec.py` (mixture = sum of
  truth, SER hit, loopback delay preserved, clipping refused, product balance, distortion level, delay / drift).

## 4. Real-time soak

`scripts/realtime_soak.sh` (configs `configs/experiments/realtime_soak/`), summary `scripts/realtime_soak_summary.py`.
`MAPOC_PACE=realtime` makes the runner release each block at its real arrival time (block k complete at
t0 + (k+1)·block/fs) instead of back to back, and record the response time (completion − arrival); a deadline miss
is a block not finished before the next one arrives. Chains (16 kHz, uca6, M = 6, structure B with wake-word lock and
BF switch): classical commercial (AEC → MVDR → pf ×2), + DF3 NS on CPU / NPU, ‡ DTLN-aec 512 ×2 on CPU / NPU.
Conditions: one P-core vs one E-core (taskset), idle vs a busy loop on every other core.

Budget = one block (10 ms; DTLN chains 8 ms = 128 samples). Every run: 4 items × 10 s, statistics after the first
second; ~3600–5000 blocks per row. Busy-loop load on all other cores is a worst case. NPU rows: re-run 2026-12-24 with NPU turbo on (the default since then; the
first run without turbo is quoted in the findings). Scheduling "normal": no real-time priority (not available here).

| chain | core | load | pacing | blocks | budget µs | compute p50 µs | compute p99 µs | response p99 µs (after 1 s) | response max µs (after 1 s) | misses (after 1 s) | executed device | scheduling |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dtln_cpu | E | idle | rt | 5016 | 8000 | 5295 | 5432 | 5563 | 10634 | 2 | CPU | normal |
| dtln_cpu | E | other | rt | 5016 | 8000 | 5929 | 8116 | 160292 | 181984 | 172 | CPU | normal |
| dtln_cpu | P | idle | b2b | 5016 | 8000 | 2935 | 3044 | – | – | – | CPU | normal |
| dtln_cpu | P | idle | rt | 5016 | 8000 | 2952 | 3215 | 3407 | 4148 | 0 | CPU | normal |
| dtln_cpu | P | other | rt | 5016 | 8000 | 3928 | 5250 | 8146 | 21188 | 32 | CPU | normal |
| dtln_npu | E | idle | rt | 5016 | 8000 | 1649 | 1714 | 1838 | 2512 | 0 | NPU.0 | normal |
| dtln_npu | E | other | rt | 5016 | 8000 | 1907 | 4486 | 90672 | 145837 | 50 | NPU.0 | normal |
| dtln_npu | P | idle | b2b | 5016 | 8000 | 1393 | 1434 | – | – | – | NPU.0 | normal |
| dtln_npu | P | idle | rt | 5016 | 8000 | 1588 | 1711 | 1787 | 1856 | 0 | NPU.0 | normal |
| dtln_npu | P | other | rt | 5016 | 8000 | 1722 | 2733 | 49526 | 100884 | 40 | NPU.0 | normal |
| pf_dfn3rs_cpu | E | idle | rt | 4024 | 10000 | 1416 | 2075 | 2242 | 3320 | 0 | CPU | normal |
| pf_dfn3rs_cpu | E | other | rt | 4024 | 10000 | 1711 | 3540 | 72716 | 121642 | 22 | CPU | normal |
| pf_dfn3rs_cpu | P | idle | b2b | 4024 | 10000 | 961 | 1043 | – | – | – | CPU | normal |
| pf_dfn3rs_cpu | P | idle | rt | 4024 | 10000 | 1061 | 1367 | 1532 | 2069 | 0 | CPU | normal |
| pf_dfn3rs_cpu | P | other | rt | 4024 | 10000 | 1545 | 2010 | 2952 | 17570 | 3 | CPU | normal |
| pf_dfn3rs_npu | E | idle | rt | 4024 | 10000 | 1015 | 1167 | 1326 | 1373 | 0 | NPU.0 | normal |
| pf_dfn3rs_npu | E | other | rt | 4024 | 10000 | 1241 | 3096 | 54421 | 82397 | 27 | NPU.0 | normal |
| pf_dfn3rs_npu | P | idle | b2b | 4024 | 10000 | 757 | 798 | – | – | – | NPU.0 | normal |
| pf_dfn3rs_npu | P | idle | rt | 4024 | 10000 | 861 | 1083 | 1272 | 1333 | 0 | NPU.0 | normal |
| pf_dfn3rs_npu | P | other | rt | 4024 | 10000 | 1105 | 6313 | 20642 | 32328 | 22 | NPU.0 | normal |
| pf_nons | E | idle | rt | 4008 | 10000 | 523 | 551 | 709 | 1768 | 0 | CPU | normal |
| pf_nons | E | other | rt | 4008 | 10000 | 666 | 898 | 6529 | 20066 | 3 | CPU | normal |
| pf_nons | P | idle | b2b | 4008 | 10000 | 348 | 359 | – | – | – | CPU | normal |
| pf_nons | P | idle | rt | 4008 | 10000 | 378 | 588 | 703 | 1964 | 0 | CPU | normal |
| pf_nons | P | other | rt | 4008 | 10000 | 556 | 784 | 1862 | 6859 | 0 | CPU | normal |

Findings:
- **Idle system: every chain meets every deadline on one core**, P or E (one exception: ‡ DTLN on the CPU on an
  E-core, 2 misses, compute p99 5.4 of 8 ms). The classical commercial chain needs 0.4–0.6 ms per 10 ms block.
- **Under load the neural chains miss deadlines**, even on a P-core (20–40 misses), and badly on an E-core (27–172,
  response spikes 50–180 ms). Two effects add up: the compute time of single blocks stretches (median ×1.3–1.5 from
  lower clocks under package load, single blocks up to the full budget when the thread is preempted mid-block), and
  once one block overruns, the following blocks queue behind it (one DTLN-NPU item: compute max 15.9 ms, response max
  64.5 ms, 29 misses). The miss counts under load vary run to run (DF3-NPU on a P-core, four repeats: 3, 21, 21, 20).
  The classical chain stays clean on a P-core (0 misses) and nearly on an E-core (3 misses). Before product use:
  real-time scheduling, a reserved core, or a one-block output buffer. The runner can now request SCHED_FIFO +
  mlockall (`MAPOC_RT_PRIO=<prio>`, result recorded per item); this machine grants no rtprio, so the effect is not
  measured yet (to enable: an rtprio / memlock entry in /etc/security/limits.d for the user, then re-run the soak
  with `MAPOC_RT_PRIO=80`).
- **NPU turbo removes the cadence penalty.** Without turbo the NPU drops into a low-power state between blocks: DTLN-aec
  1.4 ms per block back to back but 3.1 ms when blocks come every 8 ms; DF3 +14 %. With `NPU_TURBO` (now the default for
  NPU models, `MAPOC_NPU_TURBO=0` disables it) the paced DTLN block takes 1.6 ms (response p99 3.4 → 1.8 ms on a
  P-core, 3.1 → 1.8 ms on an E-core) and the DF3 chain 1.3 → 0.9 ms (back to back 1.14 → 0.76 ms). Under load turbo
  still lowers the median (DF3 chain 1.6 → 1.1 ms); it does not change the misses, which come from scheduling. Cost:
  NPU idle power (to be measured on the target). CPU numbers barely change with pacing.

## Files

| Part | Files |
|---|---|
| 1 | `cpp/kernels/aec_delay.{h,c}`, `cpp/frontend/render_align.h`, `cpp/app/mapoc_run.cpp` (`ref_align`), `python/mapoc/run.py` (`align: stream|fixed`), `tests/cpp/test_aec_delay.cpp`, `configs/experiments/device_readiness/aec_*` |
| 2 | `python/mapoc/datasets/synth.py` (`speaker_nl_db`, `ref_delay_ms`, `clock_drift_ppm`), `python/mapoc/datasets/syn_track.py` (`profiles`, `balance_mode`, `estimate_bulk_delay`), `configs/synth/syn_bench_aecx.yaml`, `configs/experiments/device_readiness/aecx_*` |
| 3 | `docs/358H_Recording_Protocol.md`, `python/mapoc/datasets/device_rec.py`, `scripts/eval_device_recordings.py`, `configs/arrays/ptl358h_TEMPLATE.yaml`, `tests/python/test_device_rec.py` |
| 4 | `cpp/pipeline/runner.h` (`MAPOC_PACE`, `MAPOC_RT_PRIO`), `cpp/infer/ov_model.cpp` (NPU turbo), `cpp/app/mapoc_run.cpp` (response stats), `scripts/realtime_soak.sh`, `scripts/realtime_soak_summary.py`, `configs/experiments/realtime_soak/` |

Results: `results/device_readiness/` (parts 1–2), `results/realtime_soak/` (part 4).
