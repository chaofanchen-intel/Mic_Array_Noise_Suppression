# Benchmark results: traditional and AI baselines (PTL 358H)

Status: **protocol results.** All runs are scored under the protocol lock (2026-12-09; amendment b: single-channel AEC
views, protocol §1.5; amendment 2026-12-12: full-chain task `pipeline`, no metric change; amendment 2026-12-13: low-SNR echo sets `syn_*_aecn_16k`; amendment 2026-12-13 b: interfering-talker sets `syn_*_aeci_16k`) ([Evaluation_Protocol.md](Evaluation_Protocol.md), `configs/protocol/lock.json`; no † in the
tables). **‡ = model weights not cleared for commercial use (research / evaluation only)**; see
[External_Sources.md](External_Sources.md). AI modules run through OpenVINO 2026.5 on the CPU, 1 thread, fp32
(quality tables); the `_npu` reruns on the NPU give the same quality, except DTLN-aec, which loses ERLE there (see "Latency and compute"). Default parameters unless a run is named `*_tuned_*` (dev-set tuning, see "Parameter tuning"): the DoA tracker and the pbfdaf two-path constants were set a priori, not on
any test set. DoA and estimated-steering BF are from the run after the tracker switching fix (DoA section). Cells are `mean (median)` over items; Δ values are paired differences from `mapoc compare` with the 95 %
bootstrap CI of the mean (clustered by scene / session / config where the protocol says so, §5).

**Latency terms in this file.** Every "latency", "algorithmic latency" or "alg. latency" number below is the protocol's
measured input→output shift *after a block is complete* (code `latency_samples()`, results field `alg_latency_ms`),
which the progress report calls the **added delay** (附加延迟). The industry / codec definition of **algorithmic latency**
(frame length + look-ahead), used by the progress report, is **block length + added delay**: e.g. OM-LSA 10 + 10 = 20 ms,
linear AEC 10 + 0 = 10 ms, DeepFilterNet3 10 + 30 = 40 ms, recommended chain 8 + 32 = 40 ms. Block p99 / RTF numbers are
**compute time** per block, not latency. Definitions: progress report §8.1 (`PTL358H_Mic_Array_PoC_Progress_Report.html#lat-terms`).

Reproduce (environment, model download / DF3 export and data preparation: `README.md`, steps 1–3):

    python -m mapoc.datasets.channel_view syn_bench_aec_16k syn_bench_aec_48k smard_uca_sub6_16k smard_uca_sub6_48k \
        syn_dev_aec_16k syn_dev_aec_48k --mic 0          # single-channel AEC views (protocol §1.5)
    python -m mapoc.cli derive syn configs/synth/syn_bench_aecn.yaml   # + syn_dev_aecn.yaml: low-SNR echo sets (full chain)
    python -m mapoc.cli derive syn configs/synth/syn_bench_aeci.yaml   # + syn_dev_aeci.yaml: echo + interfering talker
    python scripts/tune_dev.py                            # dev-set tuning -> configs/tuned/*.yaml (committed; about 40 min)
    python scripts/gen_benchmark_configs.py                      # 423 configs in configs/experiments/benchmark/ (ls configs/experiments/benchmark | wc -l)
    python scripts/fetch_models.py                       # pinned model files, checksummed
    <py3.11 env>/bin/python -I scripts/export_dfn3.py [--fp16]   # DF3 streaming ONNX, CPU / NPU graph (README step 2)
    python -m mapoc.cli run configs/experiments/benchmark/<cfg>.yaml --results results/benchmark
    python -m mapoc.cli run configs/experiments/benchmark/<cfg>.yaml --results results/timing_idle --workers 1 --limit 16   # idle timing
    python scripts/benchmark_report.py results/benchmark [--by g_array]
    python -m mapoc.cli compare <run A> <run B> --metrics <...>

Third-party sources, licences and patches: [External_Sources.md](External_Sources.md).

## Baselines

| task | type | implementation |
|---|---|---|
| NS | `omlsa`, `lsa`, `wiener` | own C kernel `ns_imcra` (IMCRA noise PSD, Cohen 2003; OM-LSA / LSA / Wiener gain), per channel |
| NS | `speex_ns` | SpeexDSP 1.2.1 preprocess (denoise only) |
| NS | `webrtc_ns` | WebRTC APM NS, one APM per channel |
| DoA | `srp_phat`, `gcc_phat` | own C kernel `doa_gcc`: energy gate (3 dB over the noise floor), up to 4 SRP peaks, single-target tracker (25° continuity gate, 3-update confirmation, 3 s hold). `srp_phat_raw` = per-update estimate without gate and tracker |
| BF | `das`, `sd`, `mpdr`, `mvdr`, `mvdr_rtf`, `mvdr_souden`, `gev` | own C kernel `bf_mvdr` (method notes in `cpp/kernels/bf_mvdr.h`); noise covariance from MCRA-style SPP, or `oraclenoise`. `gev` = GEV + BAN on the mvdr_rtf eigenvector path (added 2026-12-21) |
| AEC | `pbfdaf_vss` | own C kernel `aec_pbfdaf`, MDF-style VSS and two-path foreground/background filter ported from SpeexDSP, statistics and switching per mic. `pbfdaf_vss_1path` = background filter only |
| AEC | `nlms` | own C kernel `aec_nlms`: time-domain NLMS, M × R filters of 128 ms, optional Geigel DTD (`geigel_t`), per-mic reset on smoothed divergence; short-tail wiring diagnostic (added 2026-12-21) |
| AEC | `speex_mdf` | SpeexDSP MDF `speex_echo_state_init_mc(C, K=R)` + reset patch; C = 1 is the native mono API |
| AEC | `webrtc_aec3` | WebRTC APM AEC3, `multi_channel_capture` (includes NLP, not linear-subtractive) |
| NS (AI) | `denseunet_ll` | OMZ noise-suppression-denseunet-ll-0001 (Apache-2.0), 128-sample patches, 24 ms shift, per channel |
| NS (AI) | `gtcrn` ‡ | GTCRN streaming (MIT code, DNS3-trained weights), 256 hop, 16 ms, per channel |
| NS (AI) | `dfn3` | DeepFilterNet3, official weights (code and weights MIT OR Apache-2.0), **48 kHz only**, 480 hop, 2-frame lookahead → 30 ms; exported to one streaming ONNX graph by `scripts/export_dfn3.py` (33.7 dB SNR against the official offline `df.enhance`) |
| BF (AI hybrid) | `mvdr` / `mvdr_rtf` + `noise_cov: mask` ‡ | mask-MVDR: GTCRN on the ref mic gives p = min(1, \|Ŝ\|/\|X\|) per bin, which drives the noise covariance; mics are delayed 30 ms so the mask is causal-aligned |
| AEC (AI) | `ms_aec_icassp2022` ‡ | Microsoft ICASSP 2022 AEC Challenge baseline (ONNX, research / evaluation only), mic + far-end → suppressed output, 160 hop, one instance per mic |
| AEC (AI) | `dtln_aec` ‡ | DTLN-aec (Westhausen & Meyer, ICASSP 2021, 3rd in AEC Challenge 2021; TFLite read by OpenVINO, research / evaluation only): two-stage LSTM suppressor (spectral mask, then time-domain refinement with the far end), 512 frame / 128 shift, `units` 512 (challenge entry) or 128, one instance per mic |

Every AEC runs in two topologies on the same recordings: **M→M** (one filter set per mic, C = M = 6, R = 1) and
**1×1** (C = 1, R = 1, mic 0 only: `*_mic0` configs on the single-channel views; AEC Challenge is natively 1×1).

BF steering is either `oracle` (true DoA) or `estimated`: the causal SRP-PHAT tracker runs inside `mapoc_run` on the
same blocks, and the BF steers to 0° until the first track exists. Datasets: SYN 16/48 kHz (4 arrays × 32 scenes),
RealMAN (350, real, with truth), LOCATA dev, STARSS23 (speech events), SMARD and AEC Challenge 2022 (real echo),
DiPCo, AMI and DNS 5 (real, no clean target: DNSMOS only).

## Headline results

### NS (per channel, scored at the ref mic)

| | SYN 16k SI-SDRi / PESQ / ESTOI | RealMAN SI-SDRi / PESQ / ESTOI | DNSMOS OVRL Δ: SYN / RealMAN / DiPCo / AMI / DNS5-hs / DNS5-sp |
|---|---|---|---|
| input | (2.7 dB) / 1.2 / – | (−6.8 dB) / 1.1 / – | – |
| omlsa | 3.9 / 1.5 / 0.656 | 2.4 / 1.3 / 0.551 | 0.68 / 0.45 / 0.30 / 0.58 / 0.10 / 0.12 |
| wiener | 3.9 / 1.4 / 0.656 | 2.4 / 1.3 / 0.554 | 0.61 / 0.41 / 0.28 / 0.54 / 0.08 / 0.11 |
| lsa | 3.8 / 1.4 / 0.656 | 2.2 / 1.3 / 0.552 | 0.51 / 0.32 / 0.24 / 0.44 / 0.08 / 0.12 |
| speex_ns | 3.2 / 1.4 / 0.648 | 0.9 / 1.2 / 0.523 | 0.52 / 0.32 / 0.18 / 0.46 / 0.10 / 0.12 |
| webrtc_ns | 1.0 / 1.5 / 0.631 | −0.1 / 1.2 / 0.526 | 0.63 / 0.43 / 0.29 / 0.47 / 0.08 / 0.12 |
| denseunet_ll (AI) | 4.7 / 1.5 / 0.684 | 3.2 / 1.3 / 0.577 | 1.20 / 0.59 / 0.39 / 0.72 / – / – |
| gtcrn (AI) ‡ | **6.1 / 1.7 / 0.713** | 2.5 / 1.3 / 0.580 | 1.23 / 0.61 / **0.47 / 0.82** / – / – |
| *48 kHz sets:* omlsa | *SYN 48k:* 4.1 / 1.5 / 0.660 | *RealMAN 48k:* 2.3 / 1.3 / 0.551 | 0.66 / 0.45 / – / – / 0.10 / 0.12 |
| dfn3 (AI, 48 kHz) | 3.8 / 1.7 / 0.670 | **4.5 / 1.5 / 0.623** | **1.36 / 0.92** / – / – / **0.56 / 0.72** |
| dfn3 without level normaliser | 4.5 / 1.7 / 0.696 | −7.9 / 1.3 / 0.435 | 1.38 / 0.73 / – / – / – / – |

- **OM-LSA is the best classical NS overall.** It beats speex_ns and webrtc_ns significantly on SI-SDRi and ESTOI on SYN and RealMAN.
  Against speex_ns: RealMAN SI-SDRi +1.5 dB [+0.8, +2.1]. Against webrtc_ns: +2.5 dB [+0.5, +4.5].
- **OM-LSA and Wiener are practically tied.** On SYN, OM-LSA is ahead by +0.02 dB SI-SDRi, +0.009 PESQ and +0.07 DNSMOS.
  On RealMAN, OM-LSA is +0.04 DNSMOS, but Wiener is ahead on ESTOI by 0.003. Both differences are significant but small.
- **DNS 5 shows only small differences.** All methods reach DNSMOS Δ ≈ 0.08–0.12. On headset clips OM-LSA and speex_ns are tied.
  On speakerphone clips OM-LSA, speex_ns and webrtc_ns are tied on OVRL, and OM-LSA is ahead of LSA and Wiener.
  WebRTC removes more background than OM-LSA (BAK +0.09) and damages more speech (SIG −0.06).
- **Meetings (DiPCo, AMI): OM-LSA is first or tied for first.** On DiPCo it is tied with webrtc_ns on OVRL and better than Wiener by +0.02.
  On AMI it is better than wiener, webrtc_ns and speex_ns by +0.04 to +0.12.

**AI NS** (paired against OM-LSA unless stated; SYN CI iid, RealMAN clustered by scene, DiPCo by session):
- **GTCRN ‡ is the best NS on every set.** On SYN: SI-SDRi +2.1 dB [+1.8, +2.5], PESQ +0.28, ESTOI +0.057, and better
  on 91–96 % of items. On RealMAN: ESTOI +0.029 [+0.017, +0.040], PESQ +0.07, DNSMOS OVRL +0.17. SI-SDRi is tied with OM-LSA there
  (+0.1 [−1.0, +1.3]). On real meetings: DNSMOS OVRL +0.18 [+0.14, +0.22] on DiPCo and +0.24 [+0.19, +0.29] on AMI, with
  SIG up as well as BAK (SIG +0.11 / +0.19), so it is not buying BAK with speech damage.
- **DenseUNet LL beats OM-LSA, but by less.** On SYN: SI-SDRi +0.8 dB [+0.0, +1.4], ESTOI +0.028. On RealMAN: ESTOI +0.026,
  DNSMOS +0.15; SI-SDRi and PESQ are n.s. On DiPCo +0.09 and on AMI +0.14 DNSMOS.
- **GTCRN against DenseUNet:** GTCRN is better on SYN (SI-SDRi +1.4 dB [+0.9, +1.9], PESQ +0.20, ESTOI +0.029), DiPCo (+0.09)
  and AMI (+0.10). On RealMAN they are tied on everything except BAK (GTCRN +0.16).
- **Cost:** GTCRN has 16 ms algorithmic latency (one 256-sample hop) and RTF 0.02 on one idle P-core thread. DenseUNet LL
  has 24 ms latency and RTF 0.57 on one P-core thread (0.41 on the NPU, same quality); see "Latency and compute".
- **DeepFilterNet3 (licence-clean, 48 kHz) is the best NS on real recordings.** Against OM-LSA on the same 48 kHz
  sets: RealMAN SI-SDRi +2.2 dB [+1.1, +3.6], ESTOI +0.073, PESQ +0.20, DNSMOS OVRL +0.47, better on 91–97 % of items;
  DNS 5 OVRL +0.46 (headset) and +0.60 (speakerphone), with SIG slightly up (+0.02 / +0.03), so the large BAK gain
  (+1.0 / +1.3) does not cost speech. On SYN 48k it is tied with OM-LSA on SI-SDRi (−0.3 n.s.) and ESTOI, ahead on PESQ
  (+0.18) and DNSMOS (+0.70).
- **DF3 against the 16 kHz AI models** (same items, the 16 kHz sets are the same recordings resampled; indicative
  because the sample rates differ): on RealMAN DF3 beats GTCRN ‡ (SI-SDRi +2.0 dB [+1.1, +3.0], ESTOI +0.044, OVRL
  +0.31) and DenseUNet (ESTOI +0.046, OVRL +0.33; SI-SDRi +1.3 n.s.). On SYN, GTCRN ‡ is ahead (SI-SDRi +2.2 dB,
  ESTOI +0.044) and DF3 only on DNSMOS (+0.20). SYN is synthetic 16 kHz speech upsampled to 48 kHz, so its upper band
  is empty, which is outside DF3's fullband training conditions; the real 48 kHz sets favour DF3.
- **DF3 needs a sensible input level** (finding 12). Without the level normaliser it removes the speech on RealMAN
  (SI-SDRi −7.9 dB): RealMAN is captured at −45 to −50 dBFS, and below −45 dBFS raw DF3 loses 10–25 dB, while above
  −40 dBFS it beats OM-LSA by 4 dB. The normaliser (−26 dBFS target, chosen a priori) fixes RealMAN (+12.4 dB) and costs
  0.7 dB SI-SDRi / 0.027 ESTOI on SYN, which is already at a normal level (its gain moves with the 1 s level estimate).

### DoA (SRP-PHAT; per-item MAE mean (median), acc@10° / acc@20°)

Default = gate + tracker; `raw` = the per-update estimate without them (the previous baseline, bit-identical).

| set | tracked MAE ° | acc@10 | acc@20 | raw MAE ° | raw acc@10 | tracked − raw, MAE ° [95 % CI] | SRP − GCC, acc@10 (both tracked) |
|---|---|---|---|---|---|---|---|
| SYN 16k (4 arrays, static, 128) | 20.7 (7.3) | 0.78 | 0.84 | 25.0 (9.2) | 0.73 | **−4.3 [−6.2, −2.6]** | +0.07 [+0.04, +0.10] |
| RealMAN (7 mics, 350) | 23.8 (9.6) | 0.70 | 0.74 | 25.1 (9.6) | 0.70 | −1.3 [−3.7, +0.7] n.s. (recall +0.02 sig.) | +0.04 [+0.01, +0.07] |
| STARSS23 speech (tetra 4 mics, 73) | 37.4 (23.4) | 0.45 | 0.60 | 39.9 (27.9) | 0.45 | **−2.5 [−4.2, −0.8]** | +0.04 [+0.00, +0.07] |
| LOCATA DICIT (7 mics, linear, 11) | 6.3 (6.4) | 0.85 | 0.94 | 4.9 (4.0) | 0.89 | +1.4 [+0.3, +2.5] **worse** | +0.10 [+0.02, +0.19] |
| LOCATA benchmark2 (12 mics, 11) | 5.5 (5.7) | 0.90 | 0.97 | 4.0 (4.1) | 0.93 | +1.4 [−0.1, +2.7] n.s. (acc@10 −0.03 sig.) | +0.07 [+0.02, +0.11] |

- **SRP-PHAT beats GCC-PHAT everywhere** on acc@10, with or without tracking.
- **Tracker switching fix.** Before the fix, a weaker peak inside the 25° gate (typically a sidelobe of the old
  direction) kept the track alive. The new strongest direction was then never counted towards the 3-update
  switch confirmation (`Doa.TrackerSwitchesToAPersistentNewDirection`: track at 40° until the end; now it follows the
  raw estimate 0.6 s later, then stays within 1°). Effect against the previous tracked run, paired:
  - benchmark2: MAE −1.0° [−1.8, −0.3], from task 2 / 4 (task 2 rec1 10.5° → 6.7°; task 4 −1.3 to −2.8°).
  - DICIT, SYN, RealMAN, STARSS23: |Δ| ≤ 0.2°.
  - Estimated-steering BF: ≤ 0.16 dB SI-SDRi (SYN 48 kHz), otherwise ≤ 0.02 dB or 0.006 DNSMOS. All BF numbers below are from the rerun.
- **The tracker helps static single-talker scenes and hurts moving / multi-talker ones.** Per LOCATA task (raw → tracked MAE):
  - task 1 (static, one talker): equal or better. benchmark2 rec3: 4.8° → 0.4°; DICIT rec1: 2.3° → 0.0°.
  - task 3 (one moving talker): worse. benchmark2 rec1: 2.2° → 5.7°; rec3: 2.1° → 4.9°; DICIT +0.6 to +1.2°.
  - tasks 2 / 4 (several talkers, static / moving): worse. benchmark2 task 2 rec1 2.8° → 6.7°, task 4 rec2 5.9° → 9.8°,
    with recall down 0.02–0.05.
  - What remains after the fix is by design. The 0.5 smoothing and the 3-update confirmation lag a moving source.
    A single-target tracker stays with one talker, while the scorer matches the estimate to any active talker, so
    following the loudest talker per update is rewarded there.
- **For BF steering, which needs one stable target direction, the tracked estimate is the right default.** For
  multi-talker localisation the raw estimate (or a multi-target tracker) is better. The tracker parameters were not
  tuned. LOCATA is a test set, and `syn_dev` has no moving or multi-talker scenes, so there is no protocol-clean
  set to tune them on yet.
- **The means are pulled up by outliers.** At low SNR a loud point-like noise source takes the peak. The tracker
  rejects short bursts, but not a persistent louder source.
- **By array (SYN, tracked MAE):**

  | array | uca4 | uca6 | uca8 | ula6 |
  |---|---|---|---|---|
  | MAE ° (raw) | 40.9 (43.7) | 11.6 (16.5) | 17.0 (23.5) | 13.3 (16.4) |

  The 4-mic ring stays clearly worse: its errors are persistent, not short outliers.
- **STARSS23 is the hard case.** It has overlapping and moving events, other sound classes interfere, and the
  aperture is 4 mics on a 4.2 cm sphere. This is not the official SELD score.

### BF (M → 1)

Oracle steering, SYN 16k / RealMAN. Columns:
- `nr` is the noise reduction in dB (higher is better).
- `sdi` is the speech distortion index in dB (lower is better).
- `snr` is the SNR gain in dB.
- `DNSMOS Δ` is the change in DNSMOS OVRL.

| method | SYN nr / sdi / snr / DNSMOS Δ | RealMAN nr / sdi / snr / DNSMOS Δ | WNG dB (SYN) |
|---|---|---|---|
| das | 1.0 / −9.6 / 0.4 / 0.09 | 0.5 / −15.6 / 0.5 / 0.04 | 7.7 |
| sd | 3.9 / −5.9 / 2.1 / 0.58 | 1.1 / −3.5 / 0.5 / 0.29 | 4.3 |
| mpdr | 3.4 / −4.9 / 0.0 / 0.20 | 8.7 / −2.8 / 1.0 / 0.07 | 2.1 |
| mvdr | 3.6 / −6.3 / 1.8 / 0.43 | 7.9 / −4.7 / 3.3 / 0.27 | 3.0 |
| mvdr_rtf | 2.0 / −7.8 / 0.9 / 0.23 | 5.5 / −8.5 / 4.4 / 0.27 | −4.1 |
| mvdr_souden | −7.7 / −2.9 / −7.3 / 0.17 | −7.2 / 1.8 / −2.4 / −0.04 | −1.0 |
| mvdr + oracle noise | 4.0 / −6.4 / 2.5 / 0.52 | 9.4 / −4.5 / 6.0 / 0.38 | 4.4 |
| mvdr + GTCRN mask ‡ | 3.6 / −6.0 / 1.0 / 0.43 | 8.8 / −3.2 / 1.7 / 0.18 | 3.0 |
| mvdr_rtf + GTCRN mask ‡ | 2.1 / −8.9 / 1.2 / 0.30 | 2.4 / −11.2 / 1.8 / 0.15 | 0.4 |

- **MVDR with SPP noise statistics is the best deployable adaptive BF.** Against MPDR it gives SNR gain +1.8 dB [+1.6, +1.9] (SYN)
  and +2.3 dB [+1.7, +2.7] (RealMAN), with lower distortion. MPDR cancels the target under steering mismatch.
- **Superdirective is the best data-independent BF on the small SYN arrays.** Against DAS: SNR gain +1.7 dB [+1.4, +2.0],
  DNSMOS +0.49. On RealMAN its SNR gain equals DAS. The SYN noise field is near-diffuse, which is SD's design assumption.
- **The noise statistics are the main bottleneck.** An oracle noise covariance adds +0.7 dB [+0.6, +0.8] (SYN) and
  +2.7 dB [+1.5, +4.3] (RealMAN) SNR gain to MVDR.
- **Estimated (causal, tracked) steering costs MVDR** −1.5 dB [−2.1, −1.0] SNR gain on SYN and −1.0 dB [−1.8, −0.5]
  on RealMAN, mostly as speech distortion (sdi +1.4 / +0.8 dB). SD loses −1.6 / −0.8 dB and DAS −0.4 / −0.2 dB.
  - Against the earlier non-causal steering (median SRP azimuth over the whole file), the causal tracker is better on SYN
    (MVDR SI-SDRi +0.8 dB [+0.1, +1.5], nr +0.13 dB) and slightly worse on RealMAN (sdi +0.3 dB, SD PESQ −0.02).
    The rest is unchanged, including DiPCo and AMI DNSMOS. Making the steering deployable cost no more than that 0.3 dB sdi on RealMAN.
- **mvdr_souden is unusable as implemented** (finding 3).
- **Mask-MVDR with the GTCRN mask does not beat SPP-MVDR** (paired, same steering):
  - MVDR, RealMAN: it removes more noise (nr +0.9 dB [+0.7, +1.1]) but distorts more (sdi +1.4 dB). Net SNR gain is
    −1.6 dB [−2.0, −1.1], SI-SDRi −1.3 dB, ESTOI −0.048, DNSMOS −0.09. On SYN: SNR gain −0.7 dB [−0.8, −0.6], small losses elsewhere.
  - mvdr_rtf: on SYN the mask helps (SI-SDRi +0.8 dB, sdi −1.1 dB, ESTOI +0.028). On RealMAN it is much worse
    (nr −3.1 dB, SNR gain −2.7 dB, DNSMOS −0.12).
  - Real meetings (estimated steering, DNSMOS OVRL): MVDR −0.06 on DiPCo and −0.05 on AMI; mvdr_rtf −0.11 on DiPCo, n.s. on AMI.
  - Likely cause: GTCRN's mask counts reverberant and low-SNR speech as noise. That speech then leaks into Φn, and
    MVDR suppresses it as noise. Off-the-shelf single-channel NS masks are trained to output speech, not to estimate covariances.
  - It also costs 40 ms algorithmic latency against 10 ms. GTCRN contributes 16 ms. The block mismatch adds 14 ms:
    GTCRN's 256-sample blocks against the BF's 160-sample hop give a 480-sample mic delay.
  - Keep SPP-MVDR. A neural stage is worth more as a post-filter after the BF (cascade) than as a covariance mask.

**Real meetings, estimated steering.** DNSMOS OVRL Δ against the ref mic:

| | das | sd | mvdr | mvdr_rtf | mvdr_souden |
|---|---|---|---|---|---|
| DiPCo (7 mics, r = 3.5 cm, 1389 utt.) | −0.05 | −0.11 | −0.06 | **+0.10** | −0.21 |
| AMI (8 mics, r = 10 cm, 82 seg.) | +0.09 | **+0.36** | +0.33 | +0.17 | −0.09 |

With the GTCRN mask ‡: mvdr −0.12 / +0.27, mvdr_rtf −0.01 / +0.14 (DiPCo / AMI).

- **On DiPCo only mvdr_rtf beats DAS:** +0.15 [+0.11, +0.19], with SIG and BAK both better. SD is worse than DAS
  (−0.06 [−0.10, −0.01]), and MVDR is tied with DAS.
- **On AMI, SD and MVDR are much better than DAS:** +0.27 [+0.22, +0.32] and +0.24 [+0.18, +0.29].
- **The aperture is the likely difference.** A 7 cm ring gives the diffuse-field design little to work with: SD WNG is
  3.7 dB on DiPCo against 7.1 dB on AMI. The 20 cm AMI ring is closer to a useful size.
- **AMI is one meeting, so read it as a spot check.** Its CI is iid and optimistic (protocol §5).
- **None of these sets has a clean target.** Look at SIG next to BAK: Souden raises BAK but loses about 0.35 SIG.

### AEC (M → M)

SYN, mandatory configuration uca6 M = 6 R = 1, 32 items:

| | ERLE far-ST dB | near SI-SDR dB mean (DT) | ERLE in DT dB | conv. s | re-conv. s | 16 kHz p99 µs/blk | 48 kHz p99 µs/blk |
|---|---|---|---|---|---|---|---|
| pbfdaf_vss (two-path) | 14.7 | 14.6 (14.2) | 14.3 | 2.5 | 1.3 | 561 | 1284 |
| pbfdaf_vss_1path | 13.5 | 14.2 (13.8) | 13.8 | 2.6 | 1.3 | 338 | – |
| speex_mdf | 15.5 | 9.5 (9.4) | – | proxy 1.7 | – | 106 | 354 |
| webrtc_aec3 | 28.8 | 2.3 (1.7) | – | proxy 0.24 | – | 239 | 269 |

- **The two-path filter helps pbfdaf on every echo metric** (two-path − 1path, paired):
  - SYN: ERLE +1.1 dB [+1.0, +1.3], near-end in DT +0.4 dB [+0.3, +0.6], ERLE in DT +0.6 dB [+0.4, +0.8],
    convergence −0.08 s [−0.18, −0.01]. Re-convergence after a path change is unchanged.
  - SMARD: ERLE +1.1 dB [+1.0, +1.2]. AEC Challenge far-ST: +2.1 dB [+0.4, +5.5].
  - Its ERLE is higher on every SYN and SMARD item. DNSMOS drops slightly (−0.03 to −0.09, SMARD and AECC significant); finding 7 explains why DNSMOS is not a measure of AEC quality.
  - Cost at 16 kHz: p99 per block 561 against 338 µs as mean over items, 412 against 365 µs as median. The foreground echo estimate is a second filter pass.
- **speex_mdf against pbfdaf_vss (two-path):**
  - SYN: ERLE +0.8 dB [+0.3, +1.4], but near-end in double talk −4.8 dB [−6.8, −2.9].
  - SMARD: ERLE 11.2 against 9.9 dB, Δ +1.3 [+0.5, +2.2] (was +2.3 against the 1-path version).
  - AEC Challenge 2022 far-end single talk (16 clips, `align: estimated`): 5.8 against 4.7 dB, Δ +1.1 [−0.5, +2.8], n.s.
- **webrtc_aec3** gives far more ERLE: +14.1 dB on SYN, +22.7 dB on SMARD (32.6 dB) and +13.2 dB on AECC (17.9 dB).
  The price is the near-end, −12.5 dB [−14.4, −10.7] in double talk against pbfdaf. The suppressor (NLP) makes its
  ERLE not comparable with the linear-subtractive pbfdaf.
- **Only pbfdaf_vss is linear-subtractive.** So only it has true convergence and re-convergence times; the others get the mic/out proxy.

### AEC (1 × 1, single mic)

This is for a product that runs one AEC on one mic (or on a single beamformed channel, see "Not done"). The data are the
same recordings as M → M, cut to mic 0 by the single-channel views (protocol §1.5). AEC Challenge 2022 is natively
1 × 1, so its rows in the M → M section already are single-channel results.

SYN uca6 mic 0 (32 items) and SMARD mic 0 (24 items):

| | SYN ERLE far-ST dB | SYN near SI-SDR dB mean (DT) | SYN ERLE in DT dB | SYN conv. s | SMARD ERLE dB 16 k / 48 k | 16 kHz p99 µs/blk | 48 kHz p99 µs/blk |
|---|---|---|---|---|---|---|---|
| pbfdaf_vss (two-path) | 15.6 | 13.9 (13.5) | 15.6 | 2.5 | 10.0 / 10.0 | 69 | 235 |
| speex_mdf (native mono) | 16.5 | 9.0 (8.9) | – | proxy 2.0 | 11.0 / 10.6 | 32 | 67 |
| webrtc_aec3 | 29.5 | 2.5 (2.0) | – | proxy 0.28 | 31.7 / 31.6 | 62 | 71 |
| ms_aec_icassp2022 (AI) ‡ | 36.2 | 7.7 (7.2) | – | proxy 3.1 | 68.8 / – | 383 | – (16 kHz model) |
| dtln_aec 512 (AI) ‡ | 22.5 | 9.2 (8.6) | – | proxy 0.7 | 30.2 / – | 1470 idle (8 ms block) | – (16 kHz model) |
| dtln_aec 128 (AI) ‡ | 18.5 | 6.4 (5.8) | – | proxy 0.3 | 31.2 / – | 240 idle (8 ms block) | – |

AEC Challenge 2022 far-end single talk (1 × 1, 16 clips) ERLE: ms_aec 32.0 dB, dtln_aec 128 / 512 30.4 / 28.2, webrtc_aec3 17.9,
speex_mdf 5.8, pbfdaf_vss 4.7. (The dtln_aec p99 column is the idle P-core value; the loaded parallel runs put it on E-cores.)

The ranking is the same as in M → M (paired, 1 × 1):
- **pbfdaf_vss against speex_mdf:**
  - Near-end on SYN: +4.9 dB [+3.1, +6.9] at 16 kHz and +6.6 dB [+4.1, +9.3] at 48 kHz; in double talk +4.7 / +6.2 dB.
    pbfdaf is better on every 16 kHz near-end item.
  - ERLE: SYN 16 kHz −0.9 dB [−1.5, −0.3], SYN 48 kHz +0.4 n.s., SMARD 16 kHz −1.0 dB [−1.8, −0.3], SMARD 48 kHz −0.6 n.s.
  - DNSMOS OVRL: tied on SYN 16 kHz; speex is +0.26 to +0.45 better on SYN 48 kHz and SMARD. Finding 7 explains why
    DNSMOS is not an AEC measure; speex's DC notch removes the SMARD low-frequency floor (finding 5).
- **webrtc_aec3 against pbfdaf_vss:** ERLE +13.3 to +13.9 dB on SYN and +21.5 to +21.7 dB on SMARD, but near-end −11.3 dB
  [−13.5, −9.4] on SYN. DNSMOS +0.22 to +0.49.
- **ms_aec_icassp2022 ‡ (neural, suppressive)** sits between pbfdaf and AEC3:
  - Against webrtc_aec3: near-end on SYN +5.2 dB [+4.1, +6.3], also in double talk. ERLE is higher too: +6.7 dB on SYN,
    +14.1 dB [+8.8, +20.5] on AECC and +37 dB on SMARD.
  - Against pbfdaf_vss: near-end −6.2 dB [−8.2, −4.2] (DT −6.3 dB). Against speex_mdf: near-end −1.3 dB n.s. (DT −1.7 dB [−3.2, −0.2]).
  - It is the only AEC that raises DNSMOS on the AEC Challenge clips (2.28 → 2.32; +0.37 to +0.46 against the others).
    On SYN it is +0.34 over pbfdaf and speex_mdf, and tied with AEC3.
  - Its SMARD ERLE of 69 dB means the output is practically muted while only the far end talks. Like AEC3, it suppresses
    rather than subtracts, so read its ERLE together with the near-end numbers (finding 11).
  - M → M is 6 independent instances. Mic 0 of the M → M run matches the 1 × 1 run (ERLE equal to 4e-13 dB on SYN and SMARD),
    and the cost is 6 × (p99 4.0 ms per block, RTF 0.35).

- **dtln_aec ‡ (neural, suppressive; 512 units unless noted)** is the best ERLE / near-end balance of the suppressive AECs:
  - Against speex_mdf: ERLE +6.1 dB [+3.8, +8.4] on SYN at the same near-end (+0.2 dB n.s., DT −0.2 n.s.); +19 dB ERLE on SMARD.
    It dominates speex_mdf on these sets, but it is not linear-subtractive (finding 11).
  - Against ms_aec ‡: near-end +1.4 dB [+0.0, +2.6] in DT, ERLE −13.7 dB [−17.4, −10.2] on SYN; AECC ERLE −3.8 n.s.;
    DNSMOS −0.13 (SYN) / −0.19 (AECC). Against webrtc_aec3: near-end +6.6 dB [+5.0, +8.0] in DT, ERLE −6.9 dB on SYN,
    tied on SMARD (−1.4 n.s.), +10.3 dB [+4.1, +16.7] on AECC.
  - Against pbfdaf_vss: ERLE +6.9 dB, near-end −4.9 dB in DT. The linear AEC still keeps the most near-end.
  - 128 units is not a cheap substitute: SYN ERLE −4.1 dB and near-end −2.8 dB [−3.5, −2.1] (DT, worse on every
    item); SMARD and AECC ERLE tie (+1.0 / +2.2 n.s.).
  - M → M is 6 independent instances; mic 0 of the M → M run equals the 1 × 1 run (ERLE to 3e-13 dB, SYN and SMARD).
  - Latency 24 ms (384 samples, measured; the survey's 32 ms was a framing estimate). Cost on one idle P-core thread:
    1.26 ms per 8 ms block (RTF 0.157) for 512 units, 0.22 ms (RTF 0.028) for 128. So 512 units fits 1 × 1 or one
    beamformed channel, but one per mic (M = 6, RTF ≈ 0.95) would take a whole P-core.

**Linear AEC + neural residual-echo suppressor (cascade, 1 × 1).** `cascade` runs pbfdaf_vss, then a neural AEC on its
output with the same far end (`cpp/aec/cascade_aec.cpp`; test `test_cascade_aec_is_linear_then_res`). The linear stage
runs at the RES block, so the control for the DTLN cascade is pbfdaf_vss at 8 ms (`aec_cascade_pbfdaf_hop8_*`, equal to
the 10 ms pbfdaf within ±0.1 dB). Paired, SYN mic 0 (32 items, near-end on 16):

| | ERLE far-ST dB | near SI-SDR dB mean (DT) | SMARD ERLE dB | AECC ERLE dB | latency |
|---|---|---|---|---|---|
| pbfdaf_vss (8 ms block) | 15.7 | 13.8 (13.4) | 10.2 | 5.3 | 0 |
| **pbfdaf → dtln_aec 512 ‡** | **31.2** | **13.3 (13.0)** | 27.6 | 29.0 | 24 ms |
| pbfdaf → dtln_aec 128 ‡ | 28.8 | 10.8 (10.4) | – | – | 24 ms |
| pbfdaf → ms_aec ‡ | 38.7 | 11.6 (11.3) | 58.6 | 31.2 | 10 ms |

- **pbfdaf → DTLN 512 removes the echo of AEC3 and keeps the near-end of the linear AEC.** Against its linear stage:
  ERLE +15.5 dB [+13.7, +17.3], near-end −0.5 dB n.s. (DT −0.5 n.s.). Against webrtc_aec3: ERLE +1.7 n.s., near-end
  +11.0 dB [+9.1, +12.7] in DT. Against DTLN alone: ERLE +8.6 dB, near-end +4.3 dB [+2.5, +5.8] in DT.
- **pbfdaf → ms_aec trades 2 dB near-end for 7 dB more ERLE:** against pbfdaf +23.1 dB ERLE, near-end −2.2 dB
  [−4.8, −0.1] in DT; against ms_aec alone near-end +4.1 dB [+2.5, +5.6] at equal ERLE (+2.5 n.s.). It is the cheapest
  cascade (RTF 0.014 + pbfdaf).
- **On real echo the RES stage brings the neural ERLE:** pbfdaf + DTLN on AECC +23.7 dB [+19.8, +28.2] over pbfdaf (tied
  with DTLN alone), on SMARD +17.4 dB (2.6 dB below DTLN alone). DNSMOS OVRL rises +0.24 to +0.43 over pbfdaf.
- **128 units costs 3 dB near-end** (−3.1 dB [−6.2, −0.3] against pbfdaf) at 2.4 dB less ERLE than 512 units.
- Licence: both RES models are research-only ‡. The licence-clean path is pbfdaf + a classical residual-echo
  post-filter (not implemented yet; SpeexDSP's is coupled to its NS) or a RES model trained on licence-clean data.

**1 × 1 against M → M on the same mic.** The M → M means in the previous table average over 6 mics, and mic 0 is a
harder mic (pbfdaf near-end 13.9 against a 6-mic mean of 14.6 dB). So the right comparison is mic 0 of the M → M
output, scored with the same view truth:
- **pbfdaf_vss:** the 1 × 1 output is bit-identical to mic 0 of the M → M output on all 32 SYN items at 16 and 48 kHz.
  ERLE is identical on SMARD as well. This confirms that its filters, step-size control and two-path switching are
  per mic, and it validates the view mechanism.
- **speex_mdf:** its M → M adaptation control is shared across mics. Dropping to C = 1 changes mic 0 by ERLE
  −0.2 to +0.1 dB and near-end −0.2 to 0.0 dB, so the shared control costs or gains nothing measurable.
- **webrtc_aec3:** 1 × 1 gives −0.4 to −1.0 dB ERLE and +0.15 to +0.26 dB near-end on mic 0. Its multi-channel
  suppressor applies one gain to all capture channels; the likely cause is that this gain follows the worst channel, so it is a little more aggressive in M → M.
- **Cost:** 1 × 1 pbfdaf is 69 / 235 µs p99 per block (RTF 0.006 / 0.021), so a single-mic AEC at 48 kHz costs about
  a fifth of the M → M version.

### Full chain AEC → BF → NS (structure A, M → 1)

`--task pipeline` (`cpp/app/mapoc_run.cpp`) runs a per-mic AEC on all M mics, the beamformer on the AEC outputs and a
single-channel NS on the beam. Stages with a different native block run inside the chain's block through
`MonoBlockAdapter` (`cpp/pipeline/block_adapter.h`), and the steering track is shifted by the AEC latency (or the DoA
tracker runs on the AEC output for `steer: estimated`). The output is one channel aligned with mic 0 and is scored with the
AEC metrics against the mic-0 truth (`PipelineCtx`, protocol amendment 2026-12-12). Checks: the BF stage inside the
chain is bit-identical to the `bf` task on the same input; DAS chain = stage-by-stage runs; MVDR + GTCRN chain output is
aligned at lag 0 with its declared latency (`test_pipeline_chain_and_alignment`). Data: syn_bench_aec uca6 (32 items,
near-end on 16); `lin` = pbfdaf_vss, `res` = pbfdaf → dtln_aec 512 ‡; steering estimated unless marked oracle.

| chain (AEC → BF → NS) | ERLE dB | near SI-SDR dB mean (DT) | DNSMOS OVRL / BAK | latency |
|---|---|---|---|---|
| lin → MVDR → – | 22.0 | 2.1 (1.9) | 1.83 / 2.63 | 10 ms |
| lin → MVDR → OM-LSA | 24.2 | 2.1 (1.9) | 2.10 / 3.33 | 10 ms |
| lin → MVDR → DenseUNet LL | 28.8 | 2.2 (2.0) | 2.27 / 3.71 | 40 ms |
| lin → MVDR → DF3 (48 kHz) | 36.8 | 2.5 (2.3) | 2.38 / 3.92 | 40 ms |
| lin → – → DF3 (48 kHz) | 27.4 | 8.8 (8.6) | 2.40 / 3.91 | 30 ms |
| res ‡ → – → – | 31.2 | **13.3 (13.0)** | 1.98 / 3.56 | 24 ms |
| res ‡ → – → GTCRN ‡ | 33.5 | 12.1 (11.8) | 2.18 / 3.89 | 48 ms |
| res ‡ → MVDR → – | 35.5 | 3.7 (3.4) | 2.15 / 3.73 | 32 ms |
| res ‡ → MVDR → OM-LSA | 35.7 | 3.7 (3.4) | 2.17 / 3.77 | 32 ms |
| res ‡ → MVDR → GTCRN ‡ | 38.5 | 3.6 (3.3) | 2.26 / 3.94 | 56 ms |
| res ‡ → MVDR (oracle) → GTCRN ‡ | **40.0** | 4.5 (4.4) | **2.31 / 3.95** | 56 ms |

(The 48 kHz rows use synaec48k, same scenes. Input DNSMOS is 2.82 / 3.23 for both rates, and it rates the echo as speech; see finding 7.)

- **On this array MVDR costs most of the near-end, so the best chain is AEC → NS without BF.** Adding MVDR to the
  res chain: ERLE +4.3 dB [+3.4, +5.2], near-end −9.7 dB [−11.4, −8.2] (worse on every item), DNSMOS +0.17. The same
  holds with DF3 at 48 kHz (−6.3 dB near-end) and with the linear AEC (−11.3 dB). This is not a scoring or alignment artefact:
  the output is at lag 0, a 64-tap least-squares fit to the mic-0 near-end recovers < 0.7 dB, and against `clean_target`
  (direct + 50 ms) the loss is the same (9.6 → 3.4 dB). It is the MVDR target distortion already seen in the BF section
  (SDI −6 dB, SI-SDRi −1.7 dB on syn_bench_enh): on the 9 cm ring with the default plane-wave steering the output's
  SI-SDR is capped at a few dB, and after a good AEC that cap costs far more than on raw input. **This set cannot show
  what a BF is for:** syn_bench_aec has noise at 20 / 30 dB SNR (syn_bench_enh: 0 / 5 / 10 dB), so the BF has almost no
  noise to remove and only its target distortion is visible. Tuned mvdr_rtf (below) narrows the loss but does not
  remove it. A chain set with echo *and* low SNR is needed before the BF can be judged inside the chain.
- **The neural RES is the largest single gain in the chain.** res vs lin (both with MVDR, no NS): ERLE +13.5 dB
  [+11.3, +15.6], near-end +1.6 dB [+0.6, +2.8], DNSMOS +0.32. Without BF, res → – → – vs lin → MVDR → –: ERLE +9.2 dB and near-end +11.3 dB.
- **NS on top of res trades about 1 dB near-end for less echo and noise:** GTCRN ‡ adds ERLE +2.3 dB, DNSMOS OVRL
  +0.19 / BAK +0.33, near-end −1.2 dB [−1.9, −0.6]. OM-LSA after res + MVDR changes almost nothing (ERLE +0.2 dB,
  near-end ±0.0); DF3 after lin + MVDR adds ERLE +14 dB and DNSMOS +0.66 at the same near-end.
- **Steering:** oracle vs estimated (res → MVDR → GTCRN) ERLE +1.5 dB, near-end +1.0 dB [+0.4, +1.7]. The tracker
  updates the steering on about 10 % of the blocks (e.g. 98 updates in 1001 blocks on one item); in between, MVDR keeps the
  previous direction.
- **Cost: structure A with DTLN is not real-time on one core.** The res chain runs dtln_aec per mic: RTF p50 2.5 in the
  8-worker batch (single-mic cascade 0.41, so ≈ 6 ×). Even on an idle P-core (RTF 0.157 per mic) six instances need
  about a whole core. The options are DTLN 128 per mic (RTF 0.028), the NPU, or the RES on the beam only (structure B,
  below). The linear chain is cheap (lin → MVDR: p50 0.42 ms per 10 ms block, RTF 0.043).

**Structure B and the tuned BF in the chain.** `res=<aec type>` in the pipeline task runs the residual-echo stage on
the beam (1 channel) after the BF, with the render reference delayed by the latency in front of it (L_aec + L_bf); the
chain then runs at the RES block (test `test_pipeline_structure_b_res_on_beam`: equals the two-pass run to < 1e-5).
`mvdrrtf` = mvdr_rtf with the dev-tuned parameters (next section). Same set, estimated steering:

| chain | ERLE dB | near SI-SDR dB mean (DT) | DNSMOS OVRL / BAK | latency | RTF p50 (8-worker batch) |
|---|---|---|---|---|---|
| A: res ‡ → – → – (reference) | 31.2 | **13.3 (13.0)** | 1.98 / 3.56 | 24 ms | 2.5 |
| A: res ‡ → MVDR → – | 35.5 | 3.7 (3.4) | 2.15 / 3.73 | 32 ms | 2.6 |
| A: res ‡ → mvdrrtf → – | 33.3 | 5.1 (5.0) | 2.06 / 3.72 | 32 ms | 2.5 |
| A: res ‡ → mvdrrtf → GTCRN ‡ | 36.0 | 4.9 (4.8) | 2.17 / 3.93 | 56 ms | 2.6 |
| B: lin → MVDR → DTLN ‡ | **38.0** | 2.4 (2.1) | **2.29** / 3.82 | 32 ms | 0.46 |
| B: lin → mvdrrtf → DTLN ‡ | 30.9 | 4.6 (4.5) | 2.10 / 3.73 | 32 ms | 0.47 |
| B: lin → mvdrrtf → DTLN ‡ → GTCRN ‡ | 33.0 | 4.4 (4.3) | 2.22 / **3.96** | 56 ms | 0.53 |

- **B costs a fifth of A and keeps its quality with the same BF.** B vs A with mvdrrtf: near-end −0.5 dB n.s.
  (also with GTCRN), DNSMOS n.s., ERLE −2.4 dB [−4.4, −0.7] (−3.0 with GTCRN). With MVDR, B has +2.6 dB ERLE and
  +0.14 DNSMOS but −1.3 dB near-end. One DTLN on the beam instead of six per-mic instances: RTF 0.46 against 2.5.
- **Tuned mvdr_rtf is the better BF in the chain:** against MVDR (A) near-end +1.4 dB [+0.8, +2.1], ERLE −2.1 dB.
  Against no BF it is still −8.3 dB near-end for +2.1 dB ERLE and +0.16 BAK, for the reason above (high SNR).
- So with this data: if the near-end matters most, AEC → NS without BF (A, 24–48 ms); B is the affordable structure
  once a BF is wanted (noisy rooms, interferers), and the comparison has to be repeated on a low-SNR echo set.

### Full chain at low SNR (does the BF earn its place?)

`syn_bench_aecn_16k` (protocol amendment 2026-12-13): the scenes of syn_bench_aec (same generator, sources and
scenarios, seed 3103) with the noise at **0 / 5 / 10 dB SNR** (diffuse ×2 : point ×1) instead of 20 / 30 dB; uca6, 32
items, near-end on 16. `res` = pbfdaf → DTLN 512 ‡; `mvdrrtf` = mvdr_rtf tuned stand-alone for SNR gain;
**`mvdrrtfc`** = mvdr_rtf tuned *inside the chain* for near-end SI-SDR on `syn_dev_aecn` (study `chain_mvdr_rtf`,
next section). Estimated steering unless marked oracle. The last column scores the same outputs against `clean_target`
(direct + 50 ms at mic 0; one-off check, not a protocol metric).

| chain | ERLE dB | near SI-SDR dB mean (DT) | DNSMOS OVRL / BAK | latency | RTF p50 | SI-SDR vs direct+50 ms |
|---|---|---|---|---|---|---|
| lin → – → – | 6.2 | 4.3 (4.1) | 1.17 / 1.23 | 0 ms | 0.031 | 2.9 |
| **res ‡ → – → –** | 28.0 | **10.1 (9.8)** | 1.82 / 3.51 | 24 ms | 2.6 | **7.4** |
| res ‡ → – → OM-LSA | 28.5 | **10.1 (9.8)** | 1.91 / 3.68 | 32 ms | 2.6 | – |
| res ‡ → – → GTCRN ‡ | 30.1 | 8.4 (8.2) | **2.04 / 3.92** | 48 ms | 2.7 | 6.9 |
| res ‡ → MVDR → – | 31.4 | −0.4 (−0.6) | 1.97 / 3.67 | 32 ms | 2.6 | −0.5 |
| res ‡ → mvdrrtf → – | 30.1 | 4.3 (4.2) | 1.89 / 3.69 | 32 ms | 2.6 | 4.0 |
| res ‡ → mvdrrtf → GTCRN ‡ | **32.2** | 4.0 (3.9) | 2.01 / **3.95** | 56 ms | 2.7 | – |
| res ‡ → mvdrrtfc → – | 28.7 | 6.3 (6.2) | 1.86 / 3.59 | 32 ms | 2.6 | 5.8 |
| res ‡ → DAS → – (oracle) | 29.9 (30.1) | 3.7 (5.5) | 1.88 / 3.55 | 32 ms | 2.6 | 3.2 (5.1) |
| res ‡ → SD → – (oracle) | 29.2 (30.5) | −2.5 (0.9) | 1.96 / 3.62 | 32 ms | 2.6 | – (1.7) |
| B: lin → mvdrrtf → DTLN ‡ | 28.6 | 4.5 (4.3) | 1.97 / 3.72 | 32 ms | 0.45 | – |
| B: lin → mvdrrtf → DTLN ‡ → GTCRN ‡ | 30.7 | 4.2 (4.1) | 2.05 / 3.92 | 56 ms | 0.50 | – |
| **B: lin → mvdrrtfc → DTLN ‡** | 29.8 | 7.6 (7.4) | 1.89 / 3.62 | 32 ms | 0.46 | 6.3 |

(mvdr_rtf estimates its RTF from the data and ignores the steering input, so it has no oracle variant.)

- **No BF tested improves the near-end at low SNR either.** Against res → – → –: B + mvdrrtfc near-end −2.5 dB
  [−3.9, −1.2] for ERLE +1.7 dB and DNSMOS OVRL +0.08 / BAK +0.10; A + mvdrrtfc −3.8 dB [−5.5, −2.1]; even DAS with
  the true talker direction −4.6 dB [−6.6, −2.6]. Per SNR the gap does not close (0 dB: 6.6 without BF, 3.2 with
  mvdrrtf). The ranking is the same against the direct + 50 ms target, so it is not caused by scoring against the
  reverberant mic-0 image.
- **Why: DTLN-aec already removes the noise, and the BF adds distortion, not noise reduction.** A joint least-squares
  decomposition (`scripts/chain_decomp.py`; 256-tap FIR per truth component, near-active samples) of the output: the linear AEC leaves noise at
  −5.4 dB relative to the near-end, after DTLN it is −20.0 dB; mvdrrtf adds 0.8 dB of noise reduction but raises the
  component that no linear filter of near / echo / noise explains from −11.5 to −5.9 dB (MVDR: −3.3 dB). The adaptive
  weights modulate the near-end. The chain tuning confirms it: near-end improves monotonically as mvdr_rtf is made less
  adaptive (diagonal loading 0.05 → 20, covariance time constant 4 → 16 s; dev 4.0 → 8.2 dB) and stays below the
  no-BF dev value (9.2 dB) at the edge of the grid. Chain-tuned mvdrrtfc vs mvdrrtf on test: +2.0 dB (A) / +3.2 dB
  (B) near-end, −0.1 BAK.
- **NS after the AEC buys more than the BF:** GTCRN ‡ ERLE +2.0, DNSMOS OVRL +0.22 / BAK +0.40 for −1.7 dB near-end
  [−3.3, −0.5]; OM-LSA OVRL +0.09 / BAK +0.17 with the near-end unchanged (±0.01 dB).
- **B stays better than A with the same BF** (mvdrrtfc: B − A near-end +1.3 dB [+0.4, +2.3], ERLE +1.0 dB) at a fifth
  of the compute.
- Scope of the conclusion: 9 cm uca6 ring, diffuse or single point noise, one talker. The set has no directional
  interfering talker, which is where a BF's spatial selectivity (and not just its noise reduction) would count.

### Full chain with an interfering talker (where the BF pays off)

`syn_bench_aeci_16k` (protocol amendment 2026-12-13 b): the AEC scenarios plus a **competing talker** (LibriSpeech
speakers disjoint from near-end and echo) at SIR 0 / 5 / 10 dB and 45 / 90 / 135 / 180° from the target, 1–2 m away,
over diffuse noise at 20 dB SNR. The interferer is part of `noise_truth`, so it counts as noise in every metric; in
the far-end-only segments it is also in the ERLE denominator, so "ERLE" here is echo **and interferer** reduction.
32 items per array, near-end on 16; uca6 (9 cm ring) and ula6 (17.5 cm line). Generator: `interf_*` scene keys
(`python/mapoc/datasets/synth.py`; off by default, existing sets regenerate sample-identical; tests
`tests/python/test_synth_interf.py`). B = lin → BF → DTLN ‡ on the beam; A = res ‡ per mic → BF.

| chain (uca6 / ula6) | ERLE* dB | near SI-SDR dB | DNSMOS OVRL (uca6 / ula6), BAK (uca6 / ula6) | interferer + noise leak dB | unexplained dB |
|---|---|---|---|---|---|
| res ‡ → – → – | 8.9 / 9.3 | **3.3** / **2.5** | 2.2 / 2.0 , 3.2 / 2.7 | −7.1 / −5.2 | −8.4 / −9.3 |
| res ‡ → – → GTCRN ‡ | 9.9 / 9.9 | 2.5 / 2.0 | **2.6 / 2.5** , **3.8 / 3.6** | – | – |
| A: res ‡ → DAS (oracle) | 10.1 / 11.4 | 2.9 / 1.5 | 2.2 / 2.2 , 3.3 / 3.1 | −8.4 / −8.0 | −6.6 / −5.4 |
| A: res ‡ → MVDR (oracle) | 14.0 / 13.3 | 2.2 / 0.6 | 2.3 / 2.1 , 3.4 / 3.0 | −12.1 / −10.3 | −4.5 / −3.6 |
| A: res ‡ → MPDR (oracle) | 18.1 / 16.7 | −0.2 / −0.9 | 2.1 / 2.0 , 3.3 / 3.0 | −11.8 / −10.9 | −2.4 / −2.0 |
| A: res ‡ → MPDR (estimated) | 14.6 / 13.2 | −2.3 / −2.2 | 2.3 / 2.1 , 3.4 / 2.9 | – | – |
| B: MVDR (oracle) | 15.4 / 15.1 | 2.9 / 1.9 | 2.4 / 2.2 , 3.5 / 3.3 | **−13.7 / −13.0** | −5.2 / −4.5 |
| B: MPDR (oracle) | **18.4 / 17.5** | 1.9 / 1.3 | 2.3 / 2.2 , 3.5 / 3.3 | −13.6 / **−14.0** | −4.6 / −4.0 |
| B: MPDR (estimated) | 14.4 / 13.5 | −1.8 / −1.1 | 2.4 / 2.2 , 3.5 / 3.1 | – | – |
| B: mvdrrtfc (chain-tuned) | 9.7 / 10.8 | 2.6 / 0.7 | 2.3 / 2.0 , 3.3 / 2.8 | −7.4 / −5.5 | −6.4 / −5.3 |

(*ERLE includes the interferer, see above. Leak / unexplained: joint 256-tap least-squares decomposition of the output
on the near-active samples, relative to the fitted near-end, as in the low-SNR section; `scripts/chain_decomp.py`, a diagnostic, not a protocol metric.)

Near-end SI-SDR, paired against res → – → –, uca6 and ula6 pooled (bootstrap CI over items):

| BF in the chain | SIR 0 dB (n = 13) | SIR 5 dB (n = 10) | SIR 10 dB (n = 9) | all (n = 32) |
|---|---|---|---|---|
| B: MVDR (oracle) | **+2.0 [+0.6, +3.6]** | −1.7 [−3.6, +0.8] | −3.0 [−5.6, +0.4] | −0.6 [−1.9, +0.9] |
| B: MPDR (oracle) | +1.2 [−0.4, +3.1] | −2.6 [−4.9, +0.2] | −3.5 [−6.0, −0.2] | −1.3 [−2.8, +0.3] |
| A: MVDR (oracle) | +0.5 [−0.5, +1.4] | −2.0 [−3.8, +0.4] | −3.9 [−6.2, −1.2] | −1.5 [−2.8, −0.3] |
| B: MPDR (estimated) | −2.0 [−4.3, +0.4] | −6.0 [−8.4, −4.2] | −5.8 [−7.1, −4.6] | −4.3 [−5.7, −2.9] |
| B: mvdrrtfc | −1.4 [−2.0, −0.9] | −1.2 [−2.4, +0.2] | −1.2 [−2.8, +0.7] | −1.3 [−1.9, −0.6] |

- **With a competing talker the BF does what no single-channel stage can:** DTLN ‡ and GTCRN ‡ leave the interfering
  speech in (leak −7 / −5 dB; GTCRN lowers near-end SI-SDR further), while steered MVDR / MPDR remove another
  6–9 dB of it (more on the 17.5 cm line than on the 9 cm ring). Their target distortion grows by 3–4 dB, so
  the net is positive only when the interferer is strong: **at SIR 0 dB, B + MVDR (oracle) is the first BF chain that
  beats the no-BF chain (+2.0 dB near-end SI-SDR, CI excludes 0)**; at 5–10 dB SIR no-BF is still better.
- **Steering is the bottleneck.** With the estimated DoA (single-target tracker on the AEC output) the same chains
  lose 2–6 dB: with two talkers of similar level the tracker follows either. Oracle vs estimated, B + MPDR: +3.7 dB
  (uca6) / +2.4 dB (ula6). A product BF for this case needs target-talker selection (e.g. the near-end direction
  gated by the near-end VAD and away from the loudspeaker, a wake-word or speaker cue), not a better beamformer.
- **SPP-driven methods cannot separate two talkers:** mvdr_rtf (chain-tuned) estimates the RTF of whatever speech
  dominates and leaves the interferer leak unchanged (−7.4 vs −7.1 dB). MPDR nulls it best but cancels part of the
  target (unexplained −2.4 dB in A), so it is worse than MVDR in the near-end score.
- **B again beats A** with the same oracle BF (MVDR: B − A +0.7 dB uca6, +1.3 dB ula6) at a fifth of the cost:
  the per-mic DTLN before the BF hurts the beamformer more than the DTLN after it.

**Target steering with an interferer: tracker vs wake-word lock.** The pipeline now logs the estimated steering
track (`outputs/<item>/steer.jsonl`). In B + MPDR with the single-target tracker, the steering is within 20° of the
target for 78 % (uca6) / 72 % (ula6) of the near-active time (median error 3–4° while on target), on the interferer
18 % / 6 % (27 % / 13 % at SIR 0 dB), and on the loudspeaker 1 % / 18 % (the tracker in B sees the linear-AEC output,
whose residual echo pulls the ula6 broadside estimate down to the loudspeaker during double talk). Only 5 of 16
near-end items per array stay ≥ 90 % on target; on those, estimated steering loses 0.9 dB against oracle, on the
others 3–5 dB. A loudspeaker-sector exclusion while the render signal is active was tried on syn_dev_aeci and
dropped (no near-end gain on dev; it can freeze the beam at its start direction).
`steer: lock_quiet | lock_noisy` emulates a **wake-word lock**: one SRP-PHAT estimate over the first 1 s of near-end
speech, held for the item (`python/mapoc/run.py _lock_steer`); `lock_quiet` builds that second from the target alone
(+ white noise at 20 dB SNR: the wake word is spoken while the interferer pauses), `lock_noisy` from target +
background + interferer (wake word spoken over the interferer). The truth signals only build the lock segment; the
direction is estimated. Far-end-only items have no near end to lock on and use the oracle track (their ERLE equals
the oracle runs; the near-end score is not defined there). Near-end SI-SDR paired against res → – → –, uca6 + ula6:

| B + BF, steering | near SI-SDR uca6 / ula6 | SIR 0 dB | SIR 5 dB | SIR 10 dB | all |
|---|---|---|---|---|---|
| MVDR, oracle | 2.9 / 1.9 | **+2.0 [+0.6, +3.6]** | −1.7 [−3.6, +0.8] | −3.0 [−5.6, +0.4] | −0.6 [−1.9, +0.8] |
| MVDR, wake-word lock (quiet) | 2.8 / 1.9 | **+1.9 [+0.6, +3.4]** | −1.6 [−3.5, +1.0] | −2.9 [−5.4, +0.1] | −0.6 [−1.9, +0.8] |
| MVDR, wake-word lock (over interferer) | 2.0 / 0.9 | +0.4 [−1.5, +2.5] | −2.6 [−4.1, −0.8] | −2.9 [−5.4, +0.1] | −1.4 [−2.8, −0.1] |
| MVDR, tracker (estimated) | 0.4 / 0.6 | −0.8 [−3.0, +1.5] | −3.4 [−4.8, −2.3] | −3.4 [−5.8, −0.3] | −2.4 [−3.7, −1.0] |
| MPDR, oracle | 1.9 / 1.3 | +1.2 [−0.4, +3.0] | −2.6 [−4.8, +0.1] | −3.5 [−6.0, −0.0] | −1.3 [−2.9, +0.3] |
| MPDR, wake-word lock (quiet) | 1.7 / 1.5 | +1.2 [−0.4, +2.9] | −2.6 [−4.8, −0.0] | −3.4 [−6.0, +0.2] | −1.3 [−2.8, +0.2] |
| MPDR, wake-word lock (over interferer) | −0.0 / 0.4 | −0.7 [−3.1, +1.7] | −4.7 [−6.0, −3.4] | −3.5 [−6.1, +0.2] | −2.7 [−4.2, −1.1] |
| MPDR, tracker (estimated) | −1.8 / −1.1 | −2.0 [−4.4, +0.3] | −6.0 [−8.3, −4.2] | −5.8 [−7.1, −4.6] | −4.3 [−5.7, −2.9] |

- **A wake-word lock recovers the oracle gain:** with one estimate from a second of target-only speech, B + MVDR is
  at the oracle level (+1.9 dB at SIR 0 dB, CI excludes 0). The static scenes favour a held direction; moving talkers
  would need re-locking.
- **The lock must be taken while the target dominates:** locked over the interferer it picks the interferer on part
  of the SIR 0 / 5 dB items and the gain is gone (+0.4 dB n.s.). The continuous tracker is worst (−0.8 dB at 0 dB SIR,
  −2.4 dB overall).
- **The BF should be switched by the interference level:** even with the right direction it loses 1.6–3 dB at SIR
  5–10 dB. Switch below.

**BF switch: beam ↔ ref-mic path by the measured beamforming gain.** `sw: {type: gain, params: {lo, hi, tau}}`
(pipeline stage after the RES, structure B only; `cpp/app/mapoc_run.cpp`). A second DTLN ‡ instance runs on the
reference mic (delayed to the beam's alignment), and the two echo-suppressed outputs are cross-faded with
w = clamp((G − lo) / (hi − lo), 0, 1), where G = 10 log10(P_ref / P_beam) and both powers are measured *after* the
RES and smoothed over tau. Measuring G before the RES does not work: the beam also removes residual echo, so G is
7–8 dB on far-end-only items whether or not an interferer is present. Gating G on far-end silence does not work
either, because these scenes have almost no far-silent time. The beam weight is written per item
(`outputs/<item>/switch.jsonl`, `switch_w_mean` in run_item.json). Tuned on syn_dev_aeci (all four arrays, study
`bf_switch`, objective near-end SI-SDR, ERLE guard 1 dB): lo 1 → 0, hi 3 → 7, tau 2 → 8 s (tau at the grid edge).
Dev near-end SI-SDR 3.6 → 4.8 dB; on the same dev set, always-beam gives 3.5 dB and no beam 3.4 dB. All bench rows
below are B + MVDR with the quiet wake-word lock. Near-end SI-SDR is paired against res → – → – (uca6 + ula6 for
syn_bench_aeci):

| B + MVDR (quiet lock) | near uca6 / ula6 | ERLE* uca6 / ula6 | SIR 0 dB | SIR 5 dB | SIR 10 dB | all | RTF (1 core) |
|---|---|---|---|---|---|---|---|
| always beam | 2.8 / 1.9 | 15.4 / 14.9 | +1.9 [+0.5, +3.4] | −1.6 [−3.5, +0.9] | −2.9 [−5.4, +0.1] | −0.6 [−1.9, +0.9] | 0.45 |
| **switch (dev-tuned)** | **4.2 / 4.0** | 14.4 / 13.8 | **+2.1 [+1.2, +3.3]** | **+0.6 [+0.3, +0.9]** | +0.3 [+0.0, +0.7] | **+1.1 [+0.7, +1.7]** | 0.89 |
| fixed 50/50 blend (ablation) | 4.7 / 3.9 | 12.5 / 12.5 | +2.3 [+1.5, +3.2] | +1.1 [+0.2, +2.5] | +0.3 [−1.2, +2.4] | +1.4 [+0.6, +2.2] | 0.89 |
| no BF (res ‡ per mic) | 3.3 / 2.5 | 8.9 / 9.3 | 0 | 0 | 0 | 0 | 2.6 |

No interferer (syn_bench_aecn, 0–10 dB diffuse / point noise, uca6), paired against res → – → –: always-beam
near-end −6.3 dB [−8.8, −3.9] and ERLE +6.0 dB; with the switch near-end −0.8 dB [−1.6, −0.1] and ERLE +5.7 dB
[+3.9, +7.6] (9.3 vs 10.1 dB near-end SI-SDR).

- **The switch makes the BF chain at least as good as no BF at every SIR.** It keeps the +2 dB at SIR 0 dB and turns
  the 1.6–2.9 dB losses at SIR 5–10 dB into small gains (CIs at or above 0). Without an interferer it gives back
  0.8 dB of near-end for 5.7 dB more ERLE, where always-beam lost 6.3 dB. On syn_bench_aeci it is the best chain
  measured in near-end SI-SDR.
- **It acts as a soft blend, not an on/off switch:** the mean beam weight is 0.6–0.7 at SIR 0–5 dB, 0.3–0.4 at
  10 dB, and 0.4–0.6 without an interferer. Most of the near-end gain comes from blending the two DTLN paths: the
  fixed 50/50 blend scores about as well (+1.4 dB overall, the same within CIs) but loses 2 dB of ERLE (12.5 vs
  14.1 dB). The G-driven weight leans to the beam when interference or echo dominates, which keeps ERLE within
  1 dB of always-beam. The dev guard rejected the fixed blend for that reason (ERLE 12.7 vs the 14.9 dB floor).
- **Cost:** two single-channel DTLN ‡ instances instead of one (RTF 0.45 → 0.89 on one core), still a third of the
  per-mic cascade (RTF 2.6 for 6 mics). A licence-clean RES would have to run twice as well.
- Limits: static talkers with a held lock direction; 16 near-end items per array (per-SIR n = 9–13); hi and tau came
  from one coordinate-descent pass on 16 dev near-end items, and tau stopped at the grid edge.

### Parameter tuning on the dev sets (protocol §1.2)

`scripts/tune_dev.py` does one pass of coordinate descent per module on `syn_dev_*` (32 items each; nothing from the
test sets), with one objective and a guard metric that may not get worse than at the defaults by more than a tolerance.
The chosen values are in `configs/tuned/*.yaml`; the `*_tuned_*` configs run them on the test sets, so these are
protocol results, not "tuned on test". Total tuning time ≈ 55 min (chain studies: chain_mvdr_rtf ≈ 25 min, bf_switch ≈ 15 min).

| module | objective / guard (tolerance) | changed parameters (default → tuned) | dev objective |
|---|---|---|---|
| pbfdaf_vss | ERLE + DT near-end / DT near-end (0.5 dB) | filter_ms 200 → 100 | 24.5 → 25.4 |
| srp_phat | −MAE / recall (0.02) | gate_db 3 → 6, track_gate_deg 25 → 15, track_smooth 0.5 → 0.8, track_confirm 3 → 2 | MAE 36.9 → 35.1° |
| omlsa | SI-SDRi / PESQ (0.05) | g_min_db −18 → −21, eta_min_db −18 → −25, alpha_d 0.85 → 0.8 | 3.49 → 3.51 dB |
| mvdr | SNR gain / SDI (1 dB) | loading 0.05 → 0.02, noise_tau_s 1 → 0.5, spp_delta 5 → 3 | −0.21 → 0.34 dB |
| mvdr_rtf | SNR gain / SDI (1 dB) | cov_tau_s 0.5 → 4, spp_delta 5 → 8 | 1.54 → 2.81 dB |
| chain_mvdr_rtf (in chain B on syn_dev_aecn) | near SI-SDR / ERLE (1 dB) | from the mvdr_rtf values: loading 0.05 → 20, cov_tau_s 4 → 16, noise_tau_s 1 → 0.5, spp_delta 8 → 16 | 4.04 → 8.15 dB (no BF: 9.19) |
| bf_switch (chain B + MVDR, quiet lock, on syn_dev_aeci) | near SI-SDR / ERLE (1 dB) | lo 1 → 0, hi 3 → 7, tau 2 → 8 s | 3.61 → 4.83 dB (always beam 3.51, no BF 3.36) |

Notes: pbfdaf_vss computes its own per-bin step, so `mu`, `delta` and `avg_tau_s` (fixed-step mode only) have no
effect and only the filter length is tunable. `cov_tau_s` does not act on SPP-MVDR (only R_n is used). The guard
rejected several higher-objective points (mvdr loading 0.01; mvdr_rtf cov_tau_s 8, noise_tau_s 0.25), each of which
raised SDI by more than 1 dB.

Test-set effect, paired against the default runs:
- **mvdr_rtf (estimated steering):** SNR gain +1.4 dB [+0.9, +1.9] (SYN 16 k), +1.7 (SYN 48 k), **+3.6 dB [+2.0, +5.1]
  (RealMAN)**; nr_db +1.9 / +2.2 / +4.3 dB; SDI +0.9 to +1.5 dB (more distortion, as allowed); SI-SDRi n.s.; PESQ
  −0.035 on RealMAN. The largest gain of the tuning, and it holds on the real recordings.
- **mvdr:** SNR gain +0.7 dB (SYN), +0.6 n.s. (RealMAN); nr_db +0.8 / +2.1 dB; SDI +0.7 to +1.2 dB; SI-SDRi −0.4 to −0.7 dB.
- **srp_phat:** MAE −2.8° (SYN), −3.3° (RealMAN), −0.8° / −1.1° (LOCATA dicit / benchmark2), −3.9° (STARSS23);
  acc@20° +0.01 to +0.03 and recall up on every set. Transfers to all real sets.
- **pbfdaf_vss (1 × 1):** ERLE +1.1 dB [+0.7, +1.6] (SYN), +0.7 (SMARD), +0.8 (AECC) at unchanged near-end (±0.0 dB).
  The gain holds on both real-echo sets, so the 100 ms filter was not fitted to the synthetic rooms only.
- **omlsa:** SI-SDRi +0.07 dB, DNSMOS +0.04 to +0.05, PESQ n.s.: the defaults were already at the optimum.
- **pf (residual-echo post-filter, 2026-12-20):** over-subtraction 2 → 8, gain floor −30 → −40 dB; dev objective 30.7 → 33.5.
  Test (SYN mic 0): ERLE +2.4 dB over the defaults (`_pfdef`), near-end in double talk −1.5 dB.
- **speex_mdf_res (2026-12-20):** echo suppression −40 → −60 dB, active −15 → −5 dB, noise −15 → −20 dB; dev objective
  27.7 → 28.5; on the test sets within noise of the defaults.

### Latency and compute

Terms (see the note at the top of this file): **added delay** = the measured shift below (protocol's "algorithmic
latency", results field `alg_latency_ms`); **algorithmic latency (industry definition)** = block length + added delay
(results field `buffering_ms` + `alg_latency_ms`); **compute time** = time to process one block (mean / p99, RTF = mean /
block); **end-to-end estimate** = algorithmic latency + p99 compute (`e2e_est_ms`), excluding hardware buffering. Echo-path
(bulk) delay, AEC filter length, convergence time and DoA tracking lag are not processing latencies.

Added delay (measured shift, protocol's "algorithmic latency"; add the 10 ms block for the industry figure):
- NS: one hop, 10 ms. webrtc_ns: 6 ms at 16 kHz, 7 ms at 48 kHz.
- BF: 10 ms. DoA: 0 ms.
- AEC: pbfdaf_vss and speex_mdf 0 ms; webrtc_aec3 8 ms at 16 kHz, 9 ms at 48 kHz.

Compute (single thread, `mapoc_run`):
- Worst case: pbfdaf_vss (two-path) at 48 kHz, M = 6. p99 is 0.95 ms per 10 ms block (RTF 0.094; 16 kHz: 0.29 ms, RTF 0.028).
- Next: BF with estimated steering at 48 kHz, p99 0.32–0.60 ms (DAS 0.32, SD 0.46, MVDR 0.45, mvdr_rtf 0.60); this includes the DoA tracker.
- Everything else is below RTF 0.025 (speex_mdf 48 kHz 0.024, webrtc_aec3 0.010, NS ≤ 0.007). Single-channel AEC: 0.17 ms p99 at 48 kHz (pbfdaf, RTF 0.017).
- All compute numbers in this section are idle single-core runs re-measured on the local PTL 358H on 2026-12-20 (`results/timing_idle`, first 16 items, one representative config per module and sampling rate). The first measurement on the original machine (`results/timing_idle_previous_machine`) agrees within about 10 %, except the NPU rows, which are faster on the local machine (different NPU driver / firmware is the likely cause). Algorithmic latency does not depend on the machine.
- Deadline misses: none in any classical idle run (original loaded runs: ≤ 0.0002 % of blocks).

AI modules: algorithmic latency is denseunet_ll 24 ms, gtcrn 16 ms, dfn3 30 ms, ms_aec_icassp2022 10 ms, dtln_aec 24 ms, and mask-MVDR 40 ms. All are
measured equal to the declared value by `mapoc_latency`.

Compute. The quality runs use 8–12 parallel workers, each pinned to its own core (finding 10). The PTL 358H has 4 P-cores
(cpu 0–3, 4.7–4.8 GHz), 8 E-cores (4–11, 3.5 GHz) and 4 LP E-cores (12–15, 3.3 GHz), so most items of a parallel run
execute on an E-core of a fully loaded machine, and NPU runs share one NPU between all workers. Their `us_*` / `rtf`
columns are therefore **loaded** numbers. The deployment numbers are the **idle** runs: one worker (pinned to P-core
cpu 0), first 16 SYN items (`results/timing_idle`, command above; `results/timing_idle_previous_machine` is the original machine). The block time is the whole
module per block (I/O copies and state hand-over included). Processing is one stream (the ref mic).

| module | block | idle CPU (1 thread, fp32), local re-measurement: block mean / p99, RTF | idle NPU, local: block mean / p99, RTF | loaded run (original machine): block mean, RTF |
|---|---|---|---|---|
| gtcrn ‡ | 16 ms | 0.28 / 0.29 ms, **0.018** | does not compile | 0.34–0.56 ms, 0.03 (CPU) |
| dfn3 (48 kHz) | 10 ms | 0.53 / 0.56 ms, **0.053** | FP16 export: 0.39 / 0.51 ms, **0.039** (plain export: 6 dB SNR, unusable) | 1.5–1.7 ms, 0.15–0.17 (CPU, 8 workers) |
| denseunet_ll | 8 ms | 4.52 / 4.71 ms, **0.57** | 3.31 / 3.91 ms, **0.41** (0.11 % missed blocks) | 9.4–9.5 ms, 1.19 (CPU, 12 workers); 14.6–16.4 ms, 1.8–2.1 (NPU, 8 workers) |
| ms_aec_icassp2022 ‡ (1 × 1) | 10 ms | 0.13 / 0.13 ms, **0.013** | 0.11 / 0.12 ms, 0.011 | 0.33–0.35 ms, 0.034 (CPU); 0.68–0.74 ms, 0.07 (NPU) |
| dtln_aec ‡ 512 / 128 (1 × 1) | 8 ms | 512: 1.22 / 1.25 ms, **0.152**; 128: 0.20 / 0.21 ms, **0.026** | 512: 0.61 / 1.21 ms, 0.076, but lower ERLE (below) | 512: 4.6–11.6 ms p99 (E-cores, 12 workers); 128: 0.57–0.59 ms |
| mvdr + GTCRN mask ‡ (M = 6) | 10 ms | GTCRN block 0.25 / 0.36 ms, **0.025** | – | 0.44–0.47 ms, 0.045 (CPU) |

NPU quality against the CPU twin (paired, same items). DenseUNet, the MS AEC and DF3 (FP16 export) show no change beyond the
fp16 rounding of the NPU; DTLN-aec does lose ERLE on the NPU (last rows).

| set | metric | CPU → NPU (Δ [95 % CI]) |
|---|---|---|
| SYN (128) | SI-SDRi / PESQ / ESTOI | 4.69 → 4.70 (+0.01 [−0.00, +0.02]) / +0.004 / +0.000 |
| RealMAN (350) | SI-SDRi / ESTOI / DNSMOS OVRL | 3.22 → 3.17 (−0.05 [−0.13, +0.03]) / −0.002 / −0.012 |
| AMI (82) / DiPCo (1389) | DNSMOS OVRL | −0.005 n.s. / +0.019 [+0.012, +0.027] |
| SYN AEC mic 0 (32) | ERLE / near-end SI-SDR (DT) | 36.21 → 36.18 (−0.03 n.s.) / +0.01 |
| SMARD mic 0 / AECC far-end | ERLE | +0.33 n.s. / −0.09 n.s. |
| DF3 SYN 48k (128) / RealMAN 48k (350) | SI-SDRi | 3.82 → 3.82 (−0.003 n.s.) / 4.51 → 4.50 (−0.005 n.s.); ESTOI, DNSMOS ≤ 0.002 |
| DF3 DNS 5 headset (641) / speakerphone (600) | DNSMOS OVRL / SIG | −0.001 n.s. / −0.003 (both) |
| DTLN-aec 512, SYN AEC mic 0 (32) | ERLE / near-end SI-SDR (DT) | 22.5 → 20.5 (−2.1 [−3.2, −1.0]) / +0.03 n.s. |
| DTLN-aec 512, SMARD mic 0 / AECC far-end | ERLE | −10.4 [−14.0, −7.8] / −3.3 [−6.9, −0.3]; DNSMOS −0.22 / −0.09 |

Apart from DTLN-aec, the CI-significant differences are all below 0.05 dB SI-SDR and 0.02 DNSMOS, i.e. far below any
between-method difference in this report. DTLN-aec's LSTM mask loses echo suppression in FP16 (near-end unchanged); it
stays a CPU model unless an FP16-aware variant is made. The NPU executed every item (`executed_device: NPU.0`, no fallback).

- **DenseUNet LL is real time on one idle P-core thread, but with little margin** (RTF 0.57, p99 4.7 ms of an 8 ms
  block; original machine 0.61 / 5.3 ms). On a loaded E-core it misses most deadlines. The quality numbers are valid regardless, because outputs do not
  depend on timing.
- **The NPU mainly takes DenseUNet off the CPU.** On the local machine the NPU block is 3.3 ms against 4.5 ms on the CPU
  (original machine: 4.5 against 4.9 ms; about 0.9 ms per block went to host-side state hand-over, 39 state pairs, so the
  NPU stack version matters and should be re-measured on the target). Its value
  is that the CPU stays free for BF / AEC. One NPU serves at most about 4 streams: with 8 concurrent workers each block
  took 16.4 ms (8 blocks per 16.4 ms ≈ 2 ms of NPU time per block), i.e. RTF 2 per stream. So the NPU is a shared resource:
  one DenseUNet stream fits; one per mic (M = 6–8) does not.
- **DF3 runs on the CPU or, with the FP16 export, on the NPU at the same quality.** One P-core thread needs 5.3 % of
  real time at 48 kHz, a tenth of DenseUNet. The plain graph compiles on the NPU (FP16 / INT8 only) but gives only 6 dB
  SNR against the CPU: torchDF scales the spectrum by 1/960, so band powers down to the ERB floor (1e-10) fall below
  FP16's normal range and the ERB features degenerate. `export_dfn3.py --fp16` carries the spectrum scaled by 800 and
  compensates every use exactly (ERB dB, unit-norm features, synthesis), and computes the ERB mean-norm state as an
  offset from its initial value. In f32 it equals the plain graph (96 dB SNR); on the NPU it is 31 dB SNR from the CPU
  output and every quality metric is unchanged (table above). The NPU block takes 0.39 ms (RTF 0.039; original machine 0.87 ms, RTF 0.087, with host-side hand-over of 12 state tensors),
  so on the local machine the NPU is faster than a P-core and also frees it. `dfn3` with
  `device: NPU` loads the FP16 graph by default. The GPU compile still fails (oneDNN gemm for one MatMul).
- **The small models belong on the CPU.** The MS AEC is 0.13 ms per block on the CPU and 0.11 ms on the NPU (0.14 / 0.22 ms on the original machine; dispatch
  overhead dominates a 10 ms-hop model, so the gain is negligible either way). GTCRN does not compile on the NPU (GroupTransposedConvolution with negative
  padding), and on the GPU the per-call overhead makes it slower than on the CPU. Both run at 1.3–1.8 % of real time on one
  P-core thread.

### Training-free completion: classical and licence-clean AI for every function (2026-12-20)

Goal: every function (NS / DoA / BF / AEC / chain) has a classical method **and** a commercially usable AI method,
without training anything. Research-only models (‡) stay in the tables as an internal upper bound. 106 new configs
(384 in total; the 278 earlier configs are unchanged), all run on the local PTL 358H, paired comparisons in
`results/paired_compare_commercial_ai.md`, idle timing in `results/timing_idle` (1 worker on P-core cpu 0, first 16 items).

New modules (all streaming C++, latency declared = measured by `mapoc_latency`):

| module | type | what it is | licence | alg. latency |
|---|---|---|---|---|
| `*_rs` (e.g. `dfn3_rs`, `rnnoise_rs`) | wrapper | runs a 48 kHz-only NS inside a 16 kHz stream (Kaiser windowed-sinc 3:1 resampler, 193 taps) | own code | inner + 4 ms (dfn3_rs 34 ms, rnnoise_rs 24 ms) |
| `rnnoise` | AI NS | xiph RNNoise (vendored 70f1d25, default model), 48 kHz | BSD-3 | 20 ms |
| `pf` (cascade `res=pf`) | classical RES | residual-echo post-filter: Valin leak estimate, residual PSD with decay, decision-directed Wiener gain; tuned on syn_dev_aec (`configs/tuned/res_pf.yaml`) | own code | +10 ms |
| `speex_mdf_res` | classical AEC + RES | SpeexDSP MDF + its statistical residual echo suppressor (preprocess, denoise on, AGC off); tuned variant `_tuned` | BSD | 10 ms |
| cascade `post=<ns>` / `nsres_<ns>` | AI RES | licence-clean NS (DF3 via `dfn3_rs`, DenseUNet LL) as the residual stage after the linear AEC, optionally after `pf` | MIT/Apache, Apache | +24…34 ms |
| `srp_phat_mask` / `gcc_phat_mask` | hybrid DoA | GCC-PHAT averaged with a DF3 speech mask (w² weighting, no re-whitening in masked frames) | own code + DF3 | 0 ms (audio not delayed) |
| mask-MVDR with `mask_ns: dfn3_rs / denseunet_ll` | AI-assisted BF | the earlier mask-MVDR, now with licence-clean masks; steering oracle or mask-DoA | own code + DF3 / DenseUNet | 40–44 ms |

The resulting matrix (bold = best licence-clean option measured):

| function | classical | licence-clean AI | ‡ reference (research only) |
|---|---|---|---|
| NS | OM-LSA (tuned), Wiener, LSA, Speex, WebRTC | **DF3** (48 k) / **dfn3_rs** (16 k), RNNoise / rnnoise_rs, DenseUNet LL | GTCRN |
| DoA | SRP-PHAT (+ tracker), GCC-PHAT | **srp_phat_mask** (DF3 mask) | – |
| BF | MVDR (SPP), mvdr_rtf, SD, DAS, MPDR | **mvdr_rtf + DF3 mask**, mvdr + DF3 / DenseUNet mask | mask-MVDR with GTCRN |
| AEC | pbfdaf_vss, speex_mdf, AEC3, **pbfdaf → pf**, speex_mdf_res | **pbfdaf → pf → dfn3_rs**, pbfdaf → dfn3_rs, pbfdaf → DenseUNet | DTLN-aec, MS AEC (alone and as RES) |
| chain B | **lin AEC → MVDR (wake-word lock) → pf, with BF switch** | same + dfn3_rs after pf, or dfn3_rs as RES | same with DTLN ‡ as RES |

Results (paired, same items; Δ = second − first):

- **NS.** On RealMAN 16 kHz `dfn3_rs` beats GTCRN ‡: SI-SDRi 4.74 vs 2.49 dB (Δ −2.25 [−3.42, −1.18] for GTCRN),
  PESQ +0.09, DNSMOS +0.25. It is at least as good as native DF3 at 48 kHz (4.5 dB), so the resampler costs nothing. On SYN 16 k
  it trails GTCRN ‡ (3.8 vs 6.1 dB) and matches OM-LSA in SI-SDRi with DNSMOS +0.8. On AMI / DiPCo, DNSMOS OVRL 2.3 / 2.0 is the
  best of all NS (GTCRN ‡ 2.2 / 2.0). RNNoise is the cheap licence-clean AI option: on RealMAN 3.3–3.4 dB SI-SDRi (OM-LSA 2.4, n.s. on
  SI-SDRi/PESQ) and DNSMOS +0.37 [+0.26, +0.48] over OM-LSA; on DNS 5 DNSMOS OVRL 2.8 (DF3 2.9, classical 2.4). It
  loses SI-SDR on SYN (1.9–2.3 dB). Cost: rnnoise 2.8 %, rnnoise_rs 3.3 %, dfn3_rs 5.9 % of one P-core.
- **DoA.** The DF3-masked SRP-PHAT cuts the error wherever there is directional noise or reverberant clutter: RealMAN MAE
  23.8° → 13.2° (acc@10° 0.70 → 0.81), STARSS23 37.4° → 24.6°, SYN 20.7° → 5.5° (acc@10° 0.78 → 0.92). On the clean LOCATA
  sets it is slightly worse (benchmark2 5.5° → 7.5°, dicit 6.3° → 7.6°), because the mask adds averaging lag on moving talkers.
  The untracked variant (`_mask_raw`) is better still on RealMAN (10.8°) and STARSS23 (22.9°). Mask weighting v = w (`_m2`) is worse than
  w². Cost: 6 % of a P-core (the DF3 inside), the SRP part is unchanged.
- **BF.** Earlier finding ("a single-channel mask does not supply better noise statistics") holds for plain MVDR, but **mvdr_rtf
  with the DF3 mask is the best deployable BF on RealMAN**: SNR gain 6.7 dB, SI-SDRi 3.3 dB with mask-DoA steering (no oracle
  needed), against 1.8 / 1.3 dB for the same structure with the GTCRN ‡ mask (Δ −4.9 / −2.0 dB) and 4.4 / 1.9 dB for
  mvdr_rtf with SPP. On SYN it is +2.0 dB SNR gain vs 0.9 for plain mvdr_rtf. With plain MVDR the DF3 mask is a little below
  GTCRN ‡ on SYN (−0.37 dB SNR gain) and about equal on RealMAN. The smoke-test value (−0.87 dB) was an 8-item artefact; the full
  run is +0.67 dB. With plain MVDR the DenseUNet mask is better than DF3 (RealMAN 2.3 / 2.9 dB SNR gain / SI-SDRi vs
  1.5 / 1.8), but with mvdr_rtf it is much worse (2.2 / 1.8 vs 6.7 / 3.3) and it costs 58 % of a P-core, so DF3 + mvdr_rtf is
  the combination to keep.
- **AEC (1 × 1).** The classical post-filter `pf` closes a large part of the gap to the neural RES: pbfdaf → pf gives
  ERLE 22.2 dB (pbfdaf alone 15.6, Δ +6.6 [+5.8, +7.5]) with the near-end in double talk unchanged (12.2 vs 13.5 dB, n.s.),
  against DTLN ‡ 31.2 / 13.0. Adding `dfn3_rs` after `pf` reaches **ERLE 47.6 (SYN), 30.6 (SMARD), 29.6 dB (AECC)**, i.e. at
  or above DTLN-aec ‡ (AECC Δ +0.6 n.s.; DNSMOS +0.23 for the licence-clean chain), but the near-end in double talk drops to
  5.3 dB (DTLN ‡ 13.0, Δ +7.7). pbfdaf → dfn3_rs without pf is in between (ERLE 23.5, DT near-end 8.6). DenseUNet as RES is
  worse than DF3 on every set and costs 58 % of a core. `speex_mdf_res` adds +3.6 dB ERLE over speex_mdf (SYN; +1.7 SMARD,
  +3.2 AECC) at unchanged near-end; tuning it did not help beyond noise. Cost: pf 0.6 % of a core, speex_mdf_res 0.2 %,
  pf + dfn3_rs 6.4 %.
- **Chain (structure B, interferer set syn_bench_aeci, uca6, wake-word lock, BF switch).** The **fully classical chain
  lin AEC → MVDR → pf (with switch)** matches the DTLN ‡ chain on echo and near-end: ERLE 13.5 vs 14.4 dB (n.s.),
  near-end SI-SDR 4.6 vs 4.1 dB (n.s.); only DNSMOS is lower (1.7 vs 2.3), as expected without a neural stage. Its cost is 3.5 % of a
  P-core and 20 ms latency (DTLN ‡ chain, idle: 19 % without and 35 % with the switch, 32 ms). Adding `dfn3_rs` after pf raises ERLE to 21.3 dB (+6.9 over the
  DTLN ‡ chain) and DNSMOS to 2.3, but the near-end falls to 2.5 dB (n.s. vs DTLN ‡) and the latency is 54 ms. The BF switch
  helps the classical chain the same way it helped the ‡ chain (pf without switch: near-end 2.5 dB). Without an interferer
  (syn_bench_aec / _aecn) BF is still not worth it, and the no-BF classical chain is close to the ‡ chain at high SNR
  (near-end 12.2 vs 13.0, ERLE 22 vs 31 dB), but at 0–10 dB SNR the ‡ chain keeps a clear lead (near-end 9.8 vs 4.2 dB): pf
  removes echo, not noise, and dfn3_rs after it costs near-end. A licence-clean RES that keeps the near-end under
  noise still needs training.

Idle compute of the new modules (1 thread, P-core cpu 0, 16 kHz unless noted; block mean / p99, RTF; no missed deadline
except DenseUNet mask-MVDR, 0.02 % of blocks):

| module | block mean / p99 | RTF | alg. latency |
|---|---|---|---|
| rnnoise (48 k) | 0.28 / 0.30 ms | 0.028 | 20 ms |
| rnnoise_rs | 0.33 / 0.36 ms | 0.033 | 24 ms |
| dfn3_rs | 0.59 / 0.62 ms | 0.059 | 34 ms |
| pbfdaf → pf (1 × 1) | 0.06 / 0.06 ms | 0.006 | 10 ms |
| speex_mdf_res (1 × 1) | 0.02 / 0.03 ms | 0.002 | 10 ms |
| pbfdaf → dfn3_rs / pbfdaf → pf → dfn3_rs | 0.64 / 0.67 ms | 0.065 / 0.064 | 34 / 44 ms |
| pbfdaf → DenseUNet LL | 4.59 / 4.73 ms | 0.575 | 24 ms |
| srp_phat_mask (M = 6) | 0.60 / 0.67 ms | 0.060 | 0 ms |
| mvdr / mvdr_rtf + DF3 mask (M = 6) | 0.66 / 0.69, 0.72 / 0.75 ms | 0.066 / 0.072 | 44 ms |
| mvdr + DenseUNet mask (M = 6) | 5.75 / 9.25 ms | 0.577 | 40 ms |
| chain A, pf per mic, no BF (M = 6) / + dfn3_rs | 0.31 / 0.32, 0.90 / 0.94 ms | 0.031 / 0.091 | 10 / 44 ms |
| chain B, MVDR + pf + switch / + dfn3_rs | 0.35 / 0.36, 0.94 / 0.98 ms | 0.035 / 0.094 | 20 / 54 ms |
| chain B, MVDR + dfn3_rs as RES + switch | 1.79 / 1.86 ms | 0.180 | 44 ms |

The 8-worker quality runs show DenseUNet at RTF ≈ 1.0. That is the loaded E-core number; idle it is 0.575, as before.

Note on the SpeexDSP runs: on two AECC runs `run.json` lists one "error". It is SpeexDSP's own warning that the filter
diverged and was reset ("echo canceller … got slapped"); all 32 items have output and are scored.

### Design P0 completion: NLMS and GEV (2026-12-21)

Checked against the P0 list in `design/algorithm_candidates.yaml` / `design/Algorithm_Survey_Report.md`: apart from the
AI DoA that needs training, only two P0 items had no module, **`aec_nlms`** (classical, "short-tail wiring diagnostic, not
the long-tail baseline") and the **GEV half of `ns/bf_mask_mvdr_gev`**. Everything else (OM-LSA / LSA / Wiener, WebRTC
NS, DF3, DenseUNet LL, GTCRN ‡, mask-MVDR, GCC / SRP-PHAT, DAS, MVDR, PBFDAF, SpeexDSP MC-MDF, AEC3, MS ONNX ‡,
MC-AEC → BF → DF3 = `pipe_lin_mvdr_dfn3_synaec48k`) was already in. 39 new configs (423 in total; the 384 earlier ones are
unchanged), paired comparisons in `results/paired_compare_design_p0.md`, idle timing in `results/timing_idle`. Tests: 33 C++
(new: `nlms` in the M6R1 AEC suite incl. a Geigel double-talk check; `gev` in `Bf.MvdrFamilyPointInterferer`), latency
declared = measured.

| module | what it is | alg. latency | idle RTF (1 thread, P-core) |
|---|---|---|---|
| `nlms` | time-domain NLMS, 128 ms per mic × ref, mu 0.5, δ 0.1·L·P_x; optional Geigel DTD; divergence reset on 0.25 s smoothed energies | 0 ms | 1 × 1: 0.016 (16 k), 0.135 (48 k); M = 6, 16 k: 0.091 |
| `gev` | max-SNR beamformer + BAN (Warsitz & Haeb-Umbach 2007; pb_bss). Shares the mvdr_rtf path: the gated eigenvector z = (R_n + L I)⁻¹ h, BAN gives w = w_mvdr_rtf · √(mean_m \|h_m\|²), zero target phase at the ref mic → same output SNR per bin as mvdr_rtf, average-mic instead of ref-mic target gain (not distortionless) | 10 ms (+ DF3 mask: 44 ms) | M = 6: 0.014 (16 k), 0.039 (48 k); + DF3 mask 0.071 |

Results (paired, Δ = second − first):

- **Tuned GEV is the strongest noise reducer on RealMAN.** With the dev-tuned mvdr_rtf params (the two share the same
  statistics; `bf_gev_tuned_estimated_*`), estimated steering: SNR gain 10.1 vs 8.0 dB for tuned mvdr_rtf (Δ +2.0
  [+1.4, +2.5], 92 % of items), SI-SDRi +0.6, DNSMOS +0.11, SDI 0.26 dB worse. SYN 16 / 48 k: +0.1 / +0.2 dB SNR gain,
  SI-SDRi −0.2 dB.
- **Against mvdr_rtf + DF3 mask (RealMAN) it is a trade-off:** SNR gain +3.4 dB [+0.3, +6.1], NR +3.5 dB, DNSMOS +0.16,
  but SDI −2.2 dB worse, ESTOI −0.063, PESQ −0.05, SI-SDRi n.s. (2.6 vs 3.3). GEV removes more noise, the DF3-mask
  mvdr_rtf keeps more speech. GEV is classical and costs 1.4 % of a core; the mask version 7.2 % and 44 ms.
- **Default params:** GEV vs mvdr_rtf +0.85 dB SNR gain on RealMAN [+0.53, +1.15], equal on SYN; with DF3 / DenseUNet /
  GTCRN ‡ masks equal to mvdr_rtf (n.s.) with 0.2–0.4 dB more SDI. Meetings (DNSMOS): AMI +0.07, DiPCo n.s.
- **NLMS** matches pbfdaf_vss on far-end echo (SYN 1 × 1 ERLE 14.8 vs 15.6 n.s.; M → M 13.7 vs 14.7 n.s.; SMARD 12.1 vs
  10.0 n.s.; AECC 6.4 vs 4.7, +1.7 [+0.5, +3.2]), but **without double-talk control the near end is destroyed**
  (DT near-end −3.2 vs 13.5 dB; 48 k −7.4 vs 14.0). The Geigel DTD with a fixed threshold 0.5 brings SYN back to +2.1 dB,
  but on the real recordings it holds adaptation most of the time (AECC ERLE 0.5 dB): its threshold depends on the
  echo-path gain and would need per-device calibration. As designed, NLMS stays a wiring diagnostic; PBFDAF stays the
  baseline.

### Implementation optimizations (2026-12-24)

A pass over all implementations for cost, latency and real-time robustness. Configs: `configs/experiments/optimization/`,
results: `results/optimization/` (paired comparisons below are against the stored benchmark runs of the same items).
Every change that keeps outputs was checked byte for byte against stored outputs; the two that change outputs are
options, so all numbers elsewhere in this document stay valid.

| change | what | effect | outputs |
|---|---|---|---|
| Fused structure B (`fuse: true`) | With `res: pf`, the post-filter and the BF switch's ref-mic branch run on the beamformer's own STFT spectra (beam, per-mic, shadow echo estimate); the BF synthesises once | **−10 ms algorithmic latency** (licence-clean chain B 20 → 10 ms; with dfn3_rs 54 → 44 ms), quality equal (below); compute −1 % | option (new configs `*_fused`) |
| AUMDF option for `pbfdaf_vss` (`aumdf: k`) | Unconstrained gradients; weights of partition 0 and k rotating partitions projected per block (SpeexDSP mdf.c uses k = 1). k ≥ P − 1 equals MDF (max diff 1.4e-6) | k = 1: **3.1× cheaper** (48 kHz, M = 6, 200 ms: 0.96 → 0.31 ms per block, RTF 0.096 → 0.031); k = 4: 0.42 ms | option, default 0 (MDF) |
| NPU turbo default | `NPU_TURBO` on for every NPU model (`MAPOC_NPU_TURBO=0` disables) | At the 10 ms real-time cadence the NPU no longer drops into a low-power state between calls: DTLN paced response 3.0 → 1.6 ms (p99 3.4 → 1.8 ms); back-to-back unchanged. Costs NPU idle power | identical |
| Real-time priority request | `MAPOC_RT_PRIO=<1..99>` (paced runs): SCHED_FIFO + mlockall for the processing thread; the result (`rt_prio`, `rt_error`) is written per item and shown in the soak summary | Not measurable here (no rtprio privilege on this machine; the refusal path is tested). The standard remedy for the load spikes in `docs/Real_Device_Readiness.md` §4 | identical |
| Allocation-free delay lines | Ring-buffer `DelayLine` (cpp/core/delay_line.h) replaces vector insert / erase in the pipeline, mask-MVDR and mask-DoA; NS FIFOs reserved at prepare; block adapter takes a template callable instead of `std::function` | No allocation or O(delay) move inside the block loop | byte-identical (pipeline B, pf + dfn3_rs chain, mask-MVDR, mask-DoA checked) |
| Parallel-safe tests | Runner tests write per-process / per-test temp files | `ctest -j16`: 38/38 (before: 3 Runner tests failed under `-j`) | – |

**Fused structure B, paired against the separate-STFT runs** (Δ = fused − separate, 95 % CI):

| config | ERLE (dB) | near-end SI-SDR (dB) | DNSMOS OVRL | latency |
|---|---|---|---|---|
| pf, sw, aeci uca6 | −0.06 [−0.09, −0.02] | −0.01 n.s. | −0.03 n.s. | 20 → 10 ms |
| pf, sw, aeci ula6 | −0.08 [−0.13, −0.03] | +0.01 n.s. | −0.01 n.s. | 20 → 10 ms |
| pf, sw, aecn | −0.07 [−0.12, −0.04] | +0.03 n.s. | −0.01 n.s. | 20 → 10 ms |
| pf, no sw (aeci uca6 / ula6 / aecn) | −0.02 / −0.03 / +0.01, all n.s. | +0.01 / +0.00 / +0.01, n.s. | n.s. | 20 → 10 ms |
| pf + dfn3_rs, sw, aeci uca6 / ula6 | +0.12 / +0.17 n.s. | +0.01 n.s. / −0.28 [−0.58, −0.06] | n.s. | 54 → 44 ms |
| pf + dfn3_rs, sw, aecn | +0.76 [+0.27, +1.30] | −0.11 [−0.22, −0.01] | +0.01 n.s. | 54 → 44 ms |
| pf + dfn3_rs, no sw (aeci uca6 / ula6 / aecn) | +0.17 n.s. / +0.06 n.s. / +0.55 [+0.24, +0.87] | n.s. | n.s. | 54 → 44 ms |

The differences are a few hundredths of a dB except with the DF3 post-filter (where the switch now cross-fades spectra
per frame instead of samples per block). **Recommendation: use the fused form for the product chain B** (10 ms for
free); the benchmark configs keep the separate form so that the published numbers stay reproducible.

**AUMDF, paired against MDF** (Δ = AUMDF − MDF):

| set | k | ERLE (dB) | near-end SI-SDR (dB) |
|---|---|---|---|
| SYN AEC M = 6, 16 k / 48 k | 1 | +1.04 [+0.85, +1.29] / +0.95 [+0.78, +1.16] | −0.34 n.s. / −0.54 [−1.02, −0.04] |
| SYN AEC 1 × 1 (tuned) | 1 | +0.86 [+0.60, +1.07] | −0.08 n.s. |
| AEC Challenge real (aligned) | 1 | +0.97 [+0.29, +2.19] | – (DNSMOS OVRL −0.03 n.s.) |
| SMARD M = 6 | 1 | +1.08 [+0.86, +1.30] | – |
| device-effect stress set, 1 × 1 | 1 / 2 / 4 | +0.68 / +0.66 / +0.52 | −0.17 [−0.32, −0.03] / −0.01 n.s. / +0.07 [+0.00, +0.14] |
| cascade pbfdaf → pf, stress set | 1 / 2 / 4 | +0.69 / +0.52 / +0.46 | −0.50 / −0.41 / −0.30 (all CI-significant) |
| cascade pbfdaf → pf, SYN 1 × 1 | 1 | +0.89 [+0.53, +1.38] | −0.39 [−0.76, −0.04] |
| chain B (pf, sw) aeci uca6 / aecn | 1 | +0.34 / +0.19 | −0.19 / −0.29 (marginal) |

AUMDF removes about 1 dB more echo for a few tenths of a dB of near-end. In the linear AEC alone k = 2–4 removes the
near-end cost, but behind the post-filter (tuned on MDF) 0.3–0.5 dB remain. It is a cost option for a DSP target
(the update FFTs no longer scale with the filter length), not a quality win; on the PTL CPU the AEC is far from the
budget, so the default stays MDF. If it is adopted, re-tune the post-filter on syn_dev_aec with it.

**Looked at and left as is:** the KISS FFT under `kfft.h` (all classical modules are already ≤ 0.1 RTF, and the
wrapper exists so that a vendor FFT can be dropped in on the target); the pbfdaf normaliser loop (O(R·P·K), negligible
next to the FFTs); neural models (graph changes need retraining or re-export and are out of scope).

## Findings and caveats

1. **IMCRA NaN after digital silence (fixed).**
   - Symptom: on DNS 5 speakerphone, 226 of 600 clips start with exact zeros. The noise PSD then sat at its 1e-20 floor,
     and at the first loud frame γ·η overflowed float. lsa / omlsa / wiener then output NaN for the rest of the file.
   - Fix: γ is now capped at 80 dB, and E1(x > 50) returns 0 (bit-identical gain).
   - Regression test: `Ns.ImcraFamilyFiniteAfterDigitalSilence`.
   - Effect of the rerun on all 21 IMCRA runs:
     - SYN, RealMAN, DiPCo and AMI outputs are bit-identical, apart from 4 OM-LSA SYN files that differ ≥ 58 dB below the signal.
     - On each DNS 5 subset, 131–142 previously finite files per method changed, by ≥ 37 dB below the signal (median > 100 dB).
   - Scoring now marks any non-finite output as a failed item (`summary.json: n_failed`; report column `n (+k failed)`).
     Before, such items were silently dropped from the means.
2. **BF SI-SDRi against `clean_target` is biased against every beamformer.** This is why `nr_db` / `sdi_db` are the
   primary BF metrics (protocol §2). DAS keeps the arriving speech almost undistorted (sdi −15.6 dB on RealMAN), but
   removes little noise.
3. **mvdr_souden amplifies noise.** nr_db is −7.7 dB on SYN and −7.2 dB on RealMAN, i.e. about 11–15 dB below MVDR.
   - The weight formula matches Souden et al.
   - The problem is Φx = R_y − R_n. With finite averaging and the SPP noise estimate it is not positive semidefinite,
     so tr(R_n⁻¹Φx) gets small and the weights blow up.
   - mvdr_rtf (rank-1 GEVD) avoids this and is the steering-free method to keep.
   - Souden stays in the grid as a reference. A PSD projection of Φx would be the fix if it is ever needed.
4. **pbfdaf_vss on real echo: the two-path filter closed about half of the gap to speex_mdf.**
   - Against speex_mdf: SMARD −1.3 dB (was −2.3), AECC −1.1 dB n.s. (was −3.2).
   - The remaining SpeexDSP pieces it lacks are the DC notch / pre-emphasis and proportional partition weighting.
   - It preserves the near-end best on SYN double talk (14.2 against 9.4 dB).
   - Regression check: `pbfdaf_vss_1path` reproduces the previous runs exactly on every metric, so the
     refactor for the two-path filter did not change the single-filter path. The untracked DoA (`srp_phat_raw`)
     reproduces the previous SRP-PHAT runs in the same way.
5. **`conv_time_proxy_s` is not interpretable on SMARD.**
   - The recordings end with about 2 s (the last third) without far-end. There the mic holds only a sub-50 Hz noise floor (99.7 % of the power).
   - The proxy takes that tail as "steady state". pbfdaf passes it unchanged (0 dB), so its proxy reads 0.0 s. The DC
     notch / high-pass inside speex and AEC3 removes it (about 20 dB "ERLE").
   - `erle_mean` is an energy ratio dominated by the echo segments and is unaffected: with a 100 Hz high-pass on mic
     and output it moves by < 0.8 dB, and the ranking is unchanged.
6. **WebRTC NS at 48 kHz.** `lsd_hb` is 2.0 dB against ≤ 0.016 dB for the others, because it applies a coarse gain to the upper band.
7. **DNSMOS on AEC output is lower than on the input** (SYN 2.8 → 1.6–1.8). DNSMOS rates the echo itself as clean speech.
   It is not an AEC quality measure, and AECMOS is not available.
8. **Real meeting sets are spot checks** (protocol §7). DiPCo has 5 sessions, and AMI is a single meeting. DNSMOS cannot
   tell "less noise" from "less speech", so read SIG next to BAK.
9. **Licences.** SMARD, AEC Challenge and DNS 5 audio are `unknown` (internal evaluation only). SYN, RealMAN, LOCATA,
   DiPCo, AMI and STARSS23 are `commercial_ok` with attribution. Model weights: DenseUNet LL is Apache-2.0. GTCRN
   (DNS3-trained), the MS AEC baseline and DTLN-aec (DNS / AEC Challenge training data) are marked ‡, research /
   evaluation only. DF3 is MIT OR Apache-2.0.
10. **OpenVINO CPU binds each infer() to one core (worked around).**
    - Symptom: OpenVINO 2026.5 on the hybrid PTL CPU binds the calling thread to one fixed core (core 2) during every
      single-thread `infer()`, even with `enable_cpu_pinning=false` (hwloc / TBB core-type constraint).
    - Effect: all 12 workers shared that core. Each got about 8 % CPU, and the AI timings of the first runs were
      invalid (DenseUNet about 60 ms per block). Those runs were deleted.
    - Fix: the runner gives every worker a single-CPU process mask (`python/mapoc/run.py`), and OpenVINO respects it.
      Check with `grep Cpus_allowed_list /proc/<pid>/status`.
    - Quality metrics are not affected: outputs do not depend on timing.
11. **ERLE of suppressive AECs is not comparable with linear AECs.** ms_aec and AEC3 drive the output towards zero
    while only the far end talks: 69 dB and 32 dB on SMARD, which has no near-end talker. Rank them by near-end preservation in
    double talk, which separates them clearly: pbfdaf 13.5 dB, speex 8.9 dB, ms_aec 7.2 dB, AEC3 2.0 dB (SYN mic 0).

12. **DeepFilterNet3 is level-dependent (handled by a level normaliser).** Raw DF3 suppresses speech captured far below
    its training level: on RealMAN (−45 to −50 dBFS) the SI-SDRi falls to −10 … −25 dB below −45 dBFS. A device
    would have capture gain or AGC in front. The `dfn3` wrapper therefore normalises the input to −26 dBFS (ITU-T P.56
    nominal level, fixed a priori) with a causal 1 s running level, gain clamped to −20 … +40 dB, and divides the
    output by the gain its input received, so the module stays level-preserving (test `test_dfn3_level_normaliser`).
    The raw model is kept as the `ns_dfn3_raw_*` ablation. The 16 kHz models did not show this problem on RealMAN.

## Next steps suggested by these numbers

- **NS:** GTCRN ‡ is the quality and cost leader (16 ms, RTF 0.03), but its weights are research-only. DenseUNet LL is the
  licence-clean AI option that beats OM-LSA, but it costs 24 ms latency and 61 % of a P-core (or most of the NPU's
  capacity for one stream), so it suits one post-filter stream, not per-mic NS. OM-LSA
  stays the classical fallback. **DeepFilterNet3 is the commercially usable AI NS to carry forward**: licence-clean,
  best on the real sets (RealMAN, DNS 5), 30 ms latency and RTF 0.058 on one P-core thread at 48 kHz, so per-mic
  use is affordable. It needs the input level normalised (or an AGC in front of it). It also runs on the NPU at the
  same quality (FP16 export, RTF 0.087), so it can move off the CPU. Use it as the post-filter after BF / AEC.
- **BF:** use MVDR (SPP) for apertures of about 10 cm or more, and mvdr_rtf for the small ring. The noise-statistics
  estimator is worth more than the beamformer type (oracle noise is +0.7 to +2.7 dB). SD is the data-independent fallback.
  A single-channel NS mask does not supply better noise statistics (mask-MVDR loses 0.7–1.6 dB SNR gain). Use the neural
  NS as a post-filter on the BF output instead (cascade). Update (2026-12-21): with the tuned mvdr_rtf params, `gev`
  (GEV + BAN) gives the largest SNR gain on RealMAN (10.1 dB, +2.0 over tuned mvdr_rtf), at somewhat more target
  distortion; mvdr_rtf + DF3 mask keeps more speech (ESTOI +0.06). Choose by whether noise reduction or intelligibility
  matters more.
- **DoA:** the single-target tracker is the steering source. Moving and multi-talker scenes need either a
  multi-target tracker or the raw estimate. Tracker parameters need a dev set with moving / multi-talker scenes
  first: SYN has none, and LOCATA is a test set. The uca4 array is too small for robust single-peak SRP.
- **AEC:** the choice does not depend on the topology, because 1 × 1 and M → M rank the methods the same way and
  agree per mic to ≤ 0.2 dB for the linear AECs.
  - pbfdaf_vss (two-path) is the linear candidate with the best near-end preservation (+5 to +7 dB over speex_mdf).
  - speex_mdf is still +0.6 to +1.3 dB ERLE on real echo.
  - AEC3-style suppression should be judged on near-end preservation, not ERLE.
  - Neural AECs alone (ms_aec ‡, DTLN-aec ‡) do not reach pbfdaf's near-end. **Linear pbfdaf followed by a neural
    residual-echo suppressor is the best structure measured:** pbfdaf → DTLN 512 has AEC3's ERLE with pbfdaf's
    near-end (+11 dB over AEC3 in double talk); pbfdaf → ms_aec gives 7 dB more ERLE for 2 dB near-end and is cheaper.
    Both RES models are research-only. **Licence-clean replacements (2026-12-20, section "Training-free completion"):**
    pbfdaf → pf keeps the near-end (12.2 dB) at 22 dB ERLE; pbfdaf → pf → dfn3_rs reaches DTLN's ERLE but loses near-end
    in double talk (5.3 dB). Matching DTLN on both at once still needs a trained RES.
- **Full chain:** without an interfering talker (syn_bench_aec at 20–30 dB SNR, syn_bench_aecn at 0–10 dB) the best
  chain is AEC (pbfdaf → DTLN ‡) → NS without BF; no BF tested (adaptive, static, chain-tuned, oracle-steered) improves
  the near-end, because DTLN already removes the diffuse noise. **With a competing talker (syn_bench_aeci) the BF earns
  its place:** steered MVDR removes 6–9 dB of the interferer, and at SIR 0 dB structure B + MVDR beats the no-BF chain
  by +2.0 dB near-end SI-SDR. **Steering: use a wake-word (enrollment) lock, not the continuous tracker** — one
  SRP-PHAT estimate from a second of target-only speech reaches the oracle gain (+1.9 dB), the tracker loses it
  (−0.8 dB). **The BF switch** (a second RES on the ref mic, cross-faded with the beam by the post-RES beamforming
  gain, tuned on syn_dev_aeci) keeps that gain and removes the losses at SIR 5–10 dB: +1.1 dB [+0.7, +1.7] near-end
  over the no-BF chain across all SIRs, and −0.8 dB near-end / +5.7 dB ERLE without an interferer. Recommended:
  structure B (linear AEC per mic → MVDR → RES on the beam ∥ RES on the ref mic → G-weighted blend → optional NS),
  steered by a held wake-word direction. Licence-clean form (2026-12-20): the same structure with `pf` as RES equals the
  DTLN ‡ chain on near-end and ERLE in the interferer set at 3.5 % of a core and 20 ms (10 ms in the fused form,
  2026-12-24, section "Implementation optimizations"); under 0–10 dB noise it trails by
  about 5 dB near-end. **Next:** re-locking for moving talkers; a licence-clean RES (DTLN ‡ does
  most of the chain's echo and noise reduction and now runs twice); test the switch on real recordings.
- **Data:** real multi-mic echo recordings on the PTL 358H remain the main gap (protocol §7).

## Not done in this round

- AEC M sweep (uca4 / uca8 / ula6 exist in syn_bench_aec, but the configs use uca6 only) and R = 2.
- FDKF (double-talk / re-convergence comparator, P1) is not implemented. NLMS (the P0 wiring check) is in since
  2026-12-21 (`nlms`, see "Design P0 completion"). SpeexDSP's residual echo suppressor is now in (`speex_mdf_res`, 2026-12-20); it runs
  with the preprocessor's denoiser on, so its scores include some noise suppression.
- Training-free round (2026-12-20): the new modules ran on the same sets as their neighbours (full tables). The licence-clean
  chains ran on uca6 / ula6 (aeci), uca6 (aec / aecn); no SMARD chain runs. `pf` and `speex_mdf_res` were tuned on
  syn_dev_aec only; dfn3_rs and RNNoise use default models.
- Full chain (structures A and B): uca6 on syn_bench_aec (high SNR) and syn_bench_aecn (0–10 dB); uca6 and ula6 on
  syn_bench_aeci (interferer, 16 near-end items per array, so per-SIR cells are small); no SMARD / real recordings;
  steering: tracker, oracle and the emulated wake-word lock (static talkers only); the BF switch was tuned on
  syn_dev_aeci and run with MVDR + quiet lock only (not with MPDR, oracle or tracker steering, nor on syn_bench_aec);
  the BFs themselves use default parameters in the interferer chains (not tuned on syn_dev_aeci). Inside the chains the AEC runs with filter_ms 200, not the tuned 100.
- AI modules: the 16 kHz models (GTCRN, DenseUNet, MS AEC, DTLN-aec) have no DNS 5 / 48 kHz runs, and DF3 (48 kHz only) has no
  DiPCo / AMI runs (16 kHz recordings; `dfn3_rs` now covers them). No LOCATA / STARSS runs of the NS models. Idle timing covers 16 SYN items per module, not the full
  sets. No GPU runs of the test sets (only the per-device micro-benchmark); no GTCRN on the NPU (does not compile); no
  DF3 on the GPU (compile fails). DTLN-aec: 256 units not run; no FP16-aware variant for the NPU.
- AI / hybrid DoA comparator (design priority P1): not done in this round. The candidates (Cross3D, SELDnet-style DCASE
  baselines) are trained for their own array geometries, so a comparator on our arrays needs training or fine-tuning
  first.
- Tuning covers pbfdaf_vss, srp_phat, omlsa, mvdr, mvdr_rtf and mvdr_rtf inside chain B (one coordinate-descent pass). Not tuned: AI modules,
  speex_mdf / AEC3, the DoA tracker on moving / multi-talker scenes (no such dev set).
- AECMOS and P.808 DNSMOS.

## Full tables

Generated by `python scripts/benchmark_report.py results/benchmark`.
### NS

‡ = model weights not cleared for commercial use (research / evaluation only).

| run | manifest | n | si_sdr_in | si_sdr_i | pesq_wb_in | pesq_wb | estoi | dnsmos_ovrl_in | dnsmos_ovrl | dnsmos_ovrl_delta | dnsmos_sig | dnsmos_bak | lsd_hb | alg_latency_ms | us_p99 | rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ns_denseunet_ll_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 2.1 (2.1) | 0.722 (0.738) | 2.7 (2.7) | 3.7 (3.8) | – | 24.0 (24.0) | 10003.8 (11349.9) | 1.2 (1.4) |
| ns_denseunet_ll_npu_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 2.1 (2.1) | 0.717 (0.741) | 2.7 (2.7) | 3.7 (3.8) | – | 24.0 (24.0) | 15838.2 (17382.2) | 1.8 (2.1) |
| ns_dfn3_rs_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 2.3 (2.3) | 0.878 (0.875) | 2.8 (2.8) | 4.0 (4.0) | – | 34.0 (34.0) | 1777.8 (1317.6) | 0.161 (0.122) |
| ns_gtcrn_ami ‡ | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 2.2 (2.2) | 0.817 (0.804) | 2.7 (2.7) | 3.9 (3.9) | – | 16.0 (16.0) | 930.5 (604.9) | 0.032 (0.034) |
| ns_lsa_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 1.8 (1.8) | 0.441 (0.400) | 2.4 (2.4) | 3.0 (3.1) | – | 10.0 (10.0) | 17.4 (18.6) | 0.001 (0.001) |
| ns_omlsa_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 2.0 (1.9) | 0.580 (0.592) | 2.5 (2.5) | 3.4 (3.4) | – | 10.0 (10.0) | 41.8 (43.4) | 0.004 (0.004) |
| ns_rnnoise_rs_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 2.2 (2.3) | 0.842 (0.869) | 2.7 (2.8) | 3.9 (4.0) | – | 24.0 (24.0) | 724.2 (444.9) | 0.043 (0.041) |
| ns_speex_ns_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 1.9 (1.9) | 0.461 (0.417) | 2.4 (2.5) | 3.2 (3.3) | – | 10.0 (10.0) | 34.3 (30.0) | 0.001 (0.001) |
| ns_webrtc_ns_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 1.9 (1.8) | 0.469 (0.468) | 2.4 (2.4) | 3.2 (3.3) | – | 6.0 (6.0) | 11.1 (11.4) | 0.001 (0.001) |
| ns_wiener_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 1.9 (1.8) | 0.544 (0.517) | 2.5 (2.5) | 3.3 (3.4) | – | 10.0 (10.0) | 17.8 (18.6) | 0.001 (0.001) |
| ns_denseunet_ll_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 1.9 (1.9) | 0.386 (0.379) | 2.5 (2.5) | 3.6 (3.6) | – | 24.0 (24.0) | 9886.5 (10586.4) | 1.2 (1.3) |
| ns_denseunet_ll_npu_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 1.9 (1.9) | 0.405 (0.400) | 2.5 (2.5) | 3.6 (3.7) | – | 24.0 (24.0) | 16719.5 (17523.6) | 2.0 (2.1) |
| ns_dfn3_rs_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 2.0 (2.0) | 0.446 (0.441) | 2.5 (2.5) | 3.9 (3.9) | – | 34.0 (34.0) | 1707.5 (1327.4) | 0.153 (0.119) |
| ns_gtcrn_dipco ‡ | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 2.0 (2.0) | 0.474 (0.470) | 2.5 (2.5) | 3.8 (3.8) | – | 16.0 (16.0) | 589.0 (598.3) | 0.031 (0.034) |
| ns_lsa_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 1.8 (1.8) | 0.237 (0.236) | 2.4 (2.4) | 3.1 (3.1) | – | 10.0 (10.0) | 18.4 (19.7) | 0.001 (0.002) |
| ns_omlsa_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 1.8 (1.8) | 0.298 (0.296) | 2.4 (2.4) | 3.2 (3.3) | – | 10.0 (10.0) | 42.3 (44.1) | 0.004 (0.004) |
| ns_rnnoise_rs_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 2.0 (2.0) | 0.449 (0.451) | 2.5 (2.5) | 3.8 (3.9) | – | 24.0 (24.0) | 416.9 (381.3) | 0.039 (0.034) |
| ns_speex_ns_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 1.7 (1.7) | 0.177 (0.171) | 2.3 (2.3) | 3.2 (3.3) | – | 10.0 (10.0) | 43.8 (40.1) | 0.001 (0.001) |
| ns_webrtc_ns_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 1.8 (1.8) | 0.286 (0.286) | 2.4 (2.4) | 3.3 (3.4) | – | 6.0 (6.0) | 12.2 (12.4) | 0.001 (0.001) |
| ns_wiener_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 1.8 (1.8) | 0.280 (0.280) | 2.4 (2.4) | 3.2 (3.3) | – | 10.0 (10.0) | 18.7 (19.9) | 0.001 (0.002) |
| ns_dfn3_dns5hs | dns5_dev_test_headset | 641 | – | – | – | – | – | 2.3 (2.3) | 2.9 (3.0) | 0.557 (0.473) | 3.2 (3.3) | 4.0 (4.1) | – | 30.0 (30.0) | 1812.0 (1832.8) | 0.167 (0.119) |
| ns_dfn3_npu_dns5hs | dns5_dev_test_headset | 641 | – | – | – | – | – | 2.3 (2.3) | 2.9 (3.0) | 0.556 (0.480) | 3.2 (3.3) | 4.0 (4.1) | – | 30.0 (30.0) | 2390.0 (2377.7) | 0.211 (0.213) |
| ns_lsa_dns5hs | dns5_dev_test_headset | 641 | – | – | – | – | – | 2.3 (2.3) | 2.4 (2.4) | 0.078 (0.042) | 3.2 (3.3) | 2.9 (2.9) | – | 10.0 (10.0) | 49.1 (50.8) | 0.004 (0.004) |
| ns_omlsa_dns5hs | dns5_dev_test_headset | 641 | – | – | – | – | – | 2.3 (2.3) | 2.4 (2.4) | 0.097 (0.047) | 3.2 (3.3) | 2.9 (3.0) | – | 10.0 (10.0) | 123.7 (135.0) | 0.011 (0.012) |
| ns_rnnoise_dns5hs | dns5_dev_test_headset | 641 | – | – | – | – | – | 2.3 (2.3) | 2.8 (2.9) | 0.453 (0.422) | 3.1 (3.2) | 4.0 (4.0) | – | 20.0 (20.0) | 396.6 (411.1) | 0.035 (0.038) |
| ns_speex_ns_dns5hs | dns5_dev_test_headset | 641 | – | – | – | – | – | 2.3 (2.3) | 2.4 (2.4) | 0.096 (0.057) | 3.2 (3.3) | 2.9 (3.0) | – | 10.0 (10.0) | 99.9 (96.6) | 0.003 (0.003) |
| ns_webrtc_ns_dns5hs | dns5_dev_test_headset | 641 | – | – | – | – | – | 2.3 (2.3) | 2.4 (2.4) | 0.081 (0.053) | 3.1 (3.2) | 3.0 (3.1) | – | 7.0 (7.0) | 17.4 (18.1) | 0.001 (0.002) |
| ns_wiener_dns5hs | dns5_dev_test_headset | 641 | – | – | – | – | – | 2.3 (2.3) | 2.4 (2.4) | 0.075 (0.039) | 3.2 (3.3) | 2.9 (3.0) | – | 10.0 (10.0) | 50.1 (50.8) | 0.004 (0.004) |
| ns_dfn3_dns5sp | dns5_dev_test_speakerphone | 600 | – | – | – | – | – | 2.2 (2.2) | 2.9 (3.1) | 0.719 (0.698) | 3.3 (3.4) | 3.9 (4.0) | – | 30.0 (30.0) | 1814.7 (1573.3) | 0.166 (0.149) |
| ns_dfn3_npu_dns5sp | dns5_dev_test_speakerphone | 600 | – | – | – | – | – | 2.2 (2.2) | 2.9 (3.0) | 0.718 (0.703) | 3.3 (3.4) | 3.9 (4.0) | – | 30.0 (30.0) | 2368.5 (2369.0) | 0.211 (0.212) |
| ns_lsa_dns5sp | dns5_dev_test_speakerphone | 600 | – | – | – | – | – | 2.2 (2.2) | 2.3 (2.3) | 0.115 (0.061) | 3.3 (3.4) | 2.6 (2.6) | – | 10.0 (10.0) | 53.9 (54.9) | 0.004 (0.004) |
| ns_omlsa_dns5sp | dns5_dev_test_speakerphone | 600 | – | – | – | – | – | 2.2 (2.2) | 2.4 (2.3) | 0.122 (0.062) | 3.2 (3.4) | 2.6 (2.6) | – | 10.0 (10.0) | 128.6 (136.2) | 0.011 (0.011) |
| ns_rnnoise_dns5sp | dns5_dev_test_speakerphone | 600 | – | – | – | – | – | 2.2 (2.2) | 2.8 (2.9) | 0.602 (0.590) | 3.1 (3.2) | 3.9 (4.0) | – | 20.0 (20.0) | 402.8 (417.3) | 0.035 (0.038) |
| ns_speex_ns_dns5sp | dns5_dev_test_speakerphone | 600 | – | – | – | – | – | 2.2 (2.2) | 2.3 (2.3) | 0.117 (0.078) | 3.2 (3.4) | 2.6 (2.6) | – | 10.0 (10.0) | 72.9 (64.8) | 0.003 (0.003) |
| ns_webrtc_ns_dns5sp | dns5_dev_test_speakerphone | 600 | – | – | – | – | – | 2.2 (2.2) | 2.4 (2.3) | 0.124 (0.089) | 3.2 (3.3) | 2.7 (2.7) | – | 7.0 (7.0) | 17.2 (18.3) | 0.001 (0.002) |
| ns_wiener_dns5sp | dns5_dev_test_speakerphone | 600 | – | – | – | – | – | 2.2 (2.2) | 2.3 (2.3) | 0.106 (0.059) | 3.2 (3.4) | 2.6 (2.6) | – | 10.0 (10.0) | 54.4 (54.6) | 0.004 (0.004) |
| ns_denseunet_ll_npu_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 3.2 (1.7) | 1.1 (1.1) | 1.3 (1.2) | 0.575 (0.598) | 1.4 (1.4) | 2.0 (2.0) | 0.582 (0.569) | 2.6 (2.5) | 3.5 (3.6) | – | 24.0 (24.0) | 16945.5 (17417.8) | 2.0 (2.1) |
| ns_denseunet_ll_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 3.2 (1.7) | 1.1 (1.1) | 1.3 (1.2) | 0.577 (0.594) | 1.4 (1.4) | 2.0 (2.0) | 0.593 (0.571) | 2.6 (2.5) | 3.6 (3.6) | – | 24.0 (24.0) | 9873.8 (11029.5) | 1.2 (1.3) |
| ns_dfn3_rs_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 4.7 (3.9) | 1.1 (1.1) | 1.4 (1.3) | 0.598 (0.641) | 1.4 (1.4) | 2.3 (2.3) | 0.861 (0.871) | 2.8 (2.8) | 4.0 (4.0) | – | 34.0 (34.0) | 1853.9 (1432.2) | 0.156 (0.121) |
| ns_gtcrn_realman16k ‡ | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 2.5 (1.7) | 1.1 (1.1) | 1.3 (1.2) | 0.580 (0.607) | 1.4 (1.4) | 2.1 (2.0) | 0.614 (0.614) | 2.6 (2.6) | 3.7 (3.8) | – | 16.0 (16.0) | 728.1 (612.6) | 0.031 (0.034) |
| ns_lsa_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 2.2 (1.9) | 1.1 (1.1) | 1.3 (1.2) | 0.552 (0.561) | 1.4 (1.4) | 1.8 (1.7) | 0.320 (0.310) | 2.3 (2.3) | 3.0 (3.1) | – | 10.0 (10.0) | 18.0 (18.6) | 0.001 (0.001) |
| ns_omlsa_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 2.4 (2.0) | 1.1 (1.1) | 1.3 (1.2) | 0.551 (0.559) | 1.4 (1.4) | 1.9 (1.8) | 0.448 (0.453) | 2.4 (2.4) | 3.3 (3.4) | – | 10.0 (10.0) | 41.8 (43.0) | 0.004 (0.004) |
| ns_omlsa_tuned_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 2.4 (2.0) | 1.1 (1.1) | 1.3 (1.2) | 0.550 (0.558) | 1.4 (1.4) | 1.9 (1.9) | 0.484 (0.494) | 2.5 (2.4) | 3.4 (3.5) | – | 10.0 (10.0) | 37.9 (37.3) | 0.003 (0.003) |
| ns_rnnoise_rs_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 3.4 (2.8) | 1.1 (1.1) | 1.3 (1.2) | 0.555 (0.589) | 1.4 (1.4) | 2.3 (2.2) | 0.815 (0.864) | 2.7 (2.7) | 3.9 (4.0) | – | 24.0 (24.0) | 524.5 (468.8) | 0.042 (0.044) |
| ns_speex_ns_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 0.925 (0.931) | 1.1 (1.1) | 1.2 (1.1) | 0.523 (0.536) | 1.4 (1.4) | 1.8 (1.7) | 0.315 (0.300) | 2.3 (2.3) | 3.1 (3.2) | – | 10.0 (10.0) | 33.0 (30.4) | 0.001 (0.001) |
| ns_webrtc_ns_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | -0.092 (-0.419) | 1.1 (1.1) | 1.2 (1.2) | 0.526 (0.545) | 1.4 (1.4) | 1.9 (1.8) | 0.426 (0.451) | 2.4 (2.4) | 3.3 (3.4) | – | 6.0 (6.0) | 13.6 (12.3) | 0.001 (0.001) |
| ns_wiener_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 2.4 (2.0) | 1.1 (1.1) | 1.3 (1.2) | 0.554 (0.564) | 1.4 (1.4) | 1.8 (1.8) | 0.408 (0.393) | 2.4 (2.4) | 3.2 (3.3) | – | 10.0 (10.0) | 21.7 (19.5) | 0.002 (0.002) |
| ns_dfn3_npu_realman48k | realman_test_sub6_48k | 350 | -6.8 (-6.2) | 4.5 (3.7) | 1.1 (1.1) | 1.5 (1.3) | 0.623 (0.666) | 1.4 (1.4) | 2.4 (2.4) | 0.924 (0.938) | 2.8 (2.8) | 4.0 (4.0) | 1.1 (0.9) | 30.0 (30.0) | 3645.4 (3812.5) | 0.223 (0.229) |
| ns_dfn3_raw_realman48k | realman_test_sub6_48k | 350 | -6.8 (-6.2) | -7.9 (-3.1) | 1.1 (1.1) | 1.3 (1.1) | 0.435 (0.375) | 1.4 (1.4) | 2.2 (2.1) | 0.733 (0.775) | 2.7 (2.7) | 3.9 (4.0) | 0.837 (0.566) | 30.0 (30.0) | 1767.2 (1413.7) | 0.155 (0.119) |
| ns_dfn3_realman48k | realman_test_sub6_48k | 350 | -6.8 (-6.2) | 4.5 (3.7) | 1.1 (1.1) | 1.5 (1.3) | 0.623 (0.666) | 1.4 (1.4) | 2.4 (2.4) | 0.924 (0.935) | 2.8 (2.8) | 4.0 (4.0) | 1.1 (0.9) | 30.0 (30.0) | 1768.1 (1477.3) | 0.154 (0.120) |
| ns_omlsa_realman48k | realman_test_sub6_48k | 350 | -6.8 (-6.2) | 2.3 (1.9) | 1.1 (1.1) | 1.3 (1.2) | 0.551 (0.560) | 1.4 (1.4) | 1.9 (1.8) | 0.452 (0.456) | 2.4 (2.4) | 3.3 (3.4) | 1.6 (1.4) | 10.0 (10.0) | 112.2 (104.2) | 0.010 (0.010) |
| ns_rnnoise_realman48k | realman_test_sub6_48k | 350 | -6.8 (-6.2) | 3.3 (2.6) | 1.1 (1.1) | 1.3 (1.2) | 0.541 (0.582) | 1.4 (1.4) | 2.2 (2.2) | 0.807 (0.848) | 2.7 (2.7) | 3.9 (4.0) | 0.929 (0.788) | 20.0 (20.0) | 397.7 (421.5) | 0.034 (0.029) |
| ns_denseunet_ll_npu_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 4.7 (4.7) | 1.2 (1.1) | 1.5 (1.4) | 0.684 (0.684) | 1.3 (1.1) | 2.5 (2.6) | 1.2 (1.2) | 3.0 (3.1) | 3.4 (3.6) | – | 24.0 (24.0) | 17352.8 (17310.6) | 2.1 (2.1) |
| ns_denseunet_ll_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 4.7 (4.8) | 1.2 (1.1) | 1.5 (1.4) | 0.684 (0.683) | 1.3 (1.1) | 2.5 (2.6) | 1.2 (1.2) | 3.0 (3.1) | 3.4 (3.6) | – | 24.0 (24.0) | 9905.7 (10496.5) | 1.2 (1.2) |
| ns_dfn3_rs_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 3.8 (4.2) | 1.2 (1.1) | 1.6 (1.6) | 0.676 (0.690) | 1.3 (1.1) | 2.8 (2.8) | 1.4 (1.5) | 3.1 (3.1) | 3.9 (4.0) | – | 34.0 (34.0) | 1775.2 (1512.0) | 0.166 (0.146) |
| ns_gtcrn_synenh16k ‡ | syn_bench_enh_16k | 128 | 2.7 (3.1) | 6.1 (5.5) | 1.2 (1.1) | 1.7 (1.7) | 0.713 (0.717) | 1.3 (1.1) | 2.6 (2.6) | 1.2 (1.3) | 2.9 (3.0) | 3.7 (3.8) | – | 16.0 (16.0) | 563.1 (590.1) | 0.032 (0.035) |
| ns_lsa_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 3.8 (3.4) | 1.2 (1.1) | 1.4 (1.3) | 0.656 (0.656) | 1.3 (1.1) | 1.8 (1.8) | 0.506 (0.362) | 2.4 (2.6) | 2.1 (2.0) | – | 10.0 (10.0) | 18.4 (19.4) | 0.001 (0.001) |
| ns_omlsa_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 3.9 (3.5) | 1.2 (1.1) | 1.5 (1.4) | 0.656 (0.654) | 1.3 (1.1) | 2.0 (2.0) | 0.677 (0.688) | 2.6 (2.9) | 2.4 (2.4) | – | 10.0 (10.0) | 43.9 (46.4) | 0.004 (0.004) |
| ns_omlsa_tuned_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 4.0 (3.5) | 1.2 (1.1) | 1.5 (1.4) | 0.657 (0.652) | 1.3 (1.1) | 2.1 (2.1) | 0.728 (0.726) | 2.6 (2.9) | 2.5 (2.6) | – | 10.0 (10.0) | 37.4 (37.1) | 0.003 (0.003) |
| ns_rnnoise_rs_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 1.9 (2.2) | 1.2 (1.1) | 1.3 (1.2) | 0.603 (0.623) | 1.3 (1.1) | 2.5 (2.6) | 1.2 (1.2) | 2.8 (2.9) | 3.7 (3.8) | – | 24.0 (24.0) | 633.3 (498.7) | 0.043 (0.046) |
| ns_speex_ns_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 3.2 (2.9) | 1.2 (1.1) | 1.4 (1.3) | 0.648 (0.650) | 1.3 (1.1) | 1.9 (1.9) | 0.523 (0.391) | 2.4 (2.6) | 2.1 (2.0) | – | 10.0 (10.0) | 16.3 (11.6) | 0.001 (0.001) |
| ns_webrtc_ns_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 1.0 (0.9) | 1.2 (1.1) | 1.5 (1.4) | 0.631 (0.636) | 1.3 (1.1) | 2.0 (2.0) | 0.631 (0.548) | 2.5 (2.9) | 2.3 (2.3) | – | 6.0 (6.0) | 12.0 (12.1) | 0.001 (0.001) |
| ns_wiener_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 3.9 (3.6) | 1.2 (1.1) | 1.4 (1.4) | 0.656 (0.654) | 1.3 (1.1) | 1.9 (2.0) | 0.605 (0.599) | 2.5 (2.8) | 2.3 (2.3) | – | 10.0 (10.0) | 21.1 (19.9) | 0.002 (0.001) |
| ns_dfn3_npu_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 3.8 (4.0) | 1.2 (1.1) | 1.7 (1.5) | 0.669 (0.680) | 1.4 (1.1) | 2.8 (2.8) | 1.4 (1.5) | 3.1 (3.1) | 4.0 (4.0) | 0.069 (0.057) | 30.0 (30.0) | 3687.5 (3839.8) | 0.235 (0.238) |
| ns_dfn3_raw_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 4.5 (4.4) | 1.2 (1.1) | 1.7 (1.6) | 0.696 (0.711) | 1.4 (1.1) | 2.8 (2.8) | 1.4 (1.5) | 3.1 (3.1) | 3.9 (4.0) | 0.017 (0.012) | 30.0 (30.0) | 1814.3 (1801.2) | 0.167 (0.147) |
| ns_dfn3_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 3.8 (4.0) | 1.2 (1.1) | 1.7 (1.5) | 0.670 (0.678) | 1.4 (1.1) | 2.8 (2.8) | 1.4 (1.4) | 3.1 (3.1) | 3.9 (4.0) | 0.049 (0.040) | 30.0 (30.0) | 1826.5 (1834.1) | 0.166 (0.146) |
| ns_lsa_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 3.9 (3.4) | 1.2 (1.1) | 1.5 (1.4) | 0.661 (0.664) | 1.4 (1.1) | 1.9 (1.9) | 0.505 (0.457) | 2.4 (2.7) | 2.2 (2.0) | 0.013 (0.007) | 10.0 (10.0) | 64.7 (68.7) | 0.003 (0.004) |
| ns_omlsa_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 4.1 (3.5) | 1.2 (1.1) | 1.5 (1.4) | 0.660 (0.661) | 1.4 (1.1) | 2.1 (2.2) | 0.658 (0.639) | 2.6 (2.9) | 2.5 (2.6) | 0.013 (0.007) | 10.0 (10.0) | 139.3 (148.3) | 0.011 (0.011) |
| ns_omlsa_tuned_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 4.1 (3.5) | 1.2 (1.1) | 1.5 (1.4) | 0.661 (0.662) | 1.4 (1.1) | 2.1 (2.2) | 0.709 (0.703) | 2.7 (2.9) | 2.6 (2.7) | 0.013 (0.007) | 10.0 (10.0) | 124.6 (125.0) | 0.010 (0.010) |
| ns_rnnoise_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 2.3 (2.8) | 1.2 (1.1) | 1.3 (1.3) | 0.614 (0.629) | 1.4 (1.1) | 2.6 (2.6) | 1.2 (1.3) | 2.9 (3.0) | 3.8 (3.9) | 0.015 (0.010) | 20.0 (20.0) | 411.9 (444.3) | 0.035 (0.034) |
| ns_speex_ns_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 3.3 (2.7) | 1.2 (1.1) | 1.4 (1.3) | 0.653 (0.657) | 1.4 (1.1) | 1.9 (1.8) | 0.462 (0.353) | 2.4 (2.6) | 2.1 (2.0) | 0.016 (0.012) | 10.0 (10.0) | 107.6 (115.4) | 0.003 (0.003) |
| ns_webrtc_ns_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 2.0 (1.5) | 1.2 (1.1) | 1.5 (1.4) | 0.636 (0.645) | 1.4 (1.1) | 1.9 (2.0) | 0.542 (0.502) | 2.5 (2.8) | 2.3 (2.4) | 2.0 (2.0) | 7.0 (7.0) | 17.5 (18.7) | 0.001 (0.002) |
| ns_wiener_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 4.1 (3.5) | 1.2 (1.1) | 1.5 (1.4) | 0.661 (0.666) | 1.4 (1.1) | 2.0 (2.0) | 0.584 (0.550) | 2.6 (2.9) | 2.3 (2.4) | 0.013 (0.007) | 10.0 (10.0) | 65.1 (69.6) | 0.003 (0.004) |

### DOA

| run | manifest | n | doa_mae_deg | doa_median_deg | doa_acc10 | doa_acc20 | doa_recall | doa_precision | us_p99 | rtf |
|---|---|---|---|---|---|---|---|---|---|---|
| doa_gcc_phat_locata_b2 | locata_dev_benchmark2 | 11 | 6.7 (6.4) | 3.8 (3.3) | 0.837 (0.913) | 0.946 (0.957) | 0.791 (0.956) | 0.942 (0.956) | 1126.0 (1244.3) | 0.015 (0.016) |
| doa_srp_phat_locata_b2 | locata_dev_benchmark2 | 11 | 5.5 (5.7) | 3.1 (2.9) | 0.903 (0.934) | 0.967 (0.983) | 0.806 (0.983) | 0.963 (0.969) | 1369.1 (1247.0) | 0.016 (0.016) |
| doa_srp_phat_mask_locata_b2 | locata_dev_benchmark2 | 11 | 7.5 (6.8) | 3.1 (2.9) | 0.861 (0.859) | 0.932 (0.937) | 0.773 (0.857) | 0.929 (0.934) | 2806.4 (2323.2) | 0.157 (0.121) |
| doa_srp_phat_mask_raw_locata_b2 | locata_dev_benchmark2 | 11 | 4.1 (2.9) | 2.8 (2.2) | 0.916 (0.935) | 0.977 (0.977) | 0.813 (0.972) | 0.973 (0.977) | 2788.9 (2273.9) | 0.158 (0.123) |
| doa_srp_phat_raw_locata_b2 | locata_dev_benchmark2 | 11 | 4.0 (4.1) | 2.9 (2.2) | 0.932 (0.957) | 0.985 (0.990) | 0.818 (0.977) | 0.981 (0.983) | 1323.0 (1258.3) | 0.016 (0.018) |
| doa_srp_phat_tuned_locata_b2 | locata_dev_benchmark2 | 11 | 4.3 (3.2) | 3.0 (2.7) | 0.914 (0.957) | 1.0 (1.0) | 0.814 (0.989) | 0.977 (0.989) | 1042.4 (981.9) | 0.014 (0.013) |
| doa_gcc_phat_locata_dicit | locata_dev_dicit | 11 | 10.8 (7.9) | 10.7 (4.3) | 0.750 (0.751) | 0.863 (0.856) | 0.716 (0.657) | 0.860 (0.854) | 398.1 (317.5) | 0.006 (0.005) |
| doa_srp_phat_locata_dicit | locata_dev_dicit | 11 | 6.3 (6.4) | 3.8 (3.7) | 0.845 (0.913) | 0.940 (0.944) | 0.780 (0.873) | 0.936 (0.944) | 370.0 (406.8) | 0.006 (0.005) |
| doa_srp_phat_mask_locata_dicit | locata_dev_dicit | 11 | 7.6 (7.0) | 4.1 (3.7) | 0.816 (0.870) | 0.926 (0.944) | 0.770 (0.857) | 0.923 (0.936) | 2013.8 (1548.2) | 0.150 (0.112) |
| doa_srp_phat_mask_raw_locata_dicit | locata_dev_dicit | 11 | 5.0 (4.4) | 3.6 (3.0) | 0.867 (0.913) | 0.964 (0.981) | 0.800 (0.901) | 0.960 (0.979) | 2033.9 (1546.5) | 0.152 (0.115) |
| doa_srp_phat_raw_locata_dicit | locata_dev_dicit | 11 | 4.9 (4.0) | 3.5 (2.9) | 0.885 (0.955) | 0.962 (0.981) | 0.796 (0.890) | 0.958 (0.979) | 366.0 (411.5) | 0.006 (0.006) |
| doa_srp_phat_tuned_locata_dicit | locata_dev_dicit | 11 | 5.5 (4.6) | 3.6 (3.2) | 0.862 (0.930) | 0.949 (0.962) | 0.785 (0.890) | 0.945 (0.962) | 343.3 (321.4) | 0.006 (0.005) |
| doa_gcc_phat_realman16k | realman_test_sub6_16k | 350 | 24.1 (9.3) | 19.8 (2.6) | 0.661 (0.861) | 0.715 (0.918) | 0.715 (0.918) | 0.715 (0.918) | 121.5 (127.7) | 0.002 (0.002) |
| doa_srp_phat_mask_m2_realman16k | realman_test_sub6_16k | 350 | 17.1 (8.5) | 13.2 (2.4) | 0.777 (0.923) | 0.826 (0.939) | 0.826 (0.939) | 0.826 (0.939) | 1832.9 (1417.1) | 0.157 (0.121) |
| doa_srp_phat_mask_raw_realman16k | realman_test_sub6_16k | 350 | 10.8 (5.1) | 6.7 (2.1) | 0.857 (0.958) | 0.897 (0.967) | 0.897 (0.967) | 0.897 (0.967) | 1842.2 (1485.5) | 0.158 (0.123) |
| doa_srp_phat_mask_realman16k | realman_test_sub6_16k | 350 | 13.2 (8.0) | 8.5 (2.4) | 0.814 (0.929) | 0.877 (0.945) | 0.877 (0.945) | 0.877 (0.945) | 1829.7 (1426.1) | 0.157 (0.122) |
| doa_srp_phat_raw_realman16k | realman_test_sub6_16k | 350 | 25.1 (9.6) | 19.5 (2.6) | 0.698 (0.898) | 0.721 (0.911) | 0.721 (0.911) | 0.721 (0.911) | 122.3 (127.4) | 0.002 (0.002) |
| doa_srp_phat_realman16k | realman_test_sub6_16k | 350 | 23.8 (9.6) | 20.1 (4.1) | 0.702 (0.898) | 0.744 (0.939) | 0.744 (0.939) | 0.744 (0.939) | 135.5 (136.9) | 0.002 (0.002) |
| doa_srp_phat_tuned_realman16k | realman_test_sub6_16k | 350 | 20.5 (5.4) | 18.5 (3.4) | 0.737 (0.962) | 0.8 (1.0) | 0.8 (1.0) | 0.8 (1.0) | 110.8 (105.2) | 0.002 (0.002) |
| doa_gcc_phat_starss23speech | starss23_mic_eval_speech | 73 | 37.7 (23.4) | 32.8 (16.1) | 0.417 (0.306) | 0.568 (0.603) | 0.512 (0.544) | 0.568 (0.603) | 59.3 (63.6) | 0.001 (0.001) |
| doa_srp_phat_mask_raw_starss23speech | starss23_mic_eval_speech | 73 | 22.9 (16.2) | 11.8 (7.0) | 0.587 (0.667) | 0.749 (0.820) | 0.680 (0.756) | 0.749 (0.820) | 1828.1 (1369.8) | 0.166 (0.124) |
| doa_srp_phat_mask_starss23speech | starss23_mic_eval_speech | 73 | 24.6 (18.8) | 13.9 (7.5) | 0.552 (0.610) | 0.735 (0.812) | 0.667 (0.719) | 0.735 (0.812) | 1817.5 (1504.6) | 0.166 (0.124) |
| doa_srp_phat_raw_starss23speech | starss23_mic_eval_speech | 73 | 39.9 (27.9) | 34.3 (13.0) | 0.452 (0.445) | 0.584 (0.647) | 0.526 (0.550) | 0.584 (0.647) | 59.7 (64.6) | 0.001 (0.001) |
| doa_srp_phat_starss23speech | starss23_mic_eval_speech | 73 | 37.4 (23.4) | 32.9 (11.2) | 0.453 (0.418) | 0.598 (0.638) | 0.538 (0.605) | 0.598 (0.638) | 60.9 (66.4) | 0.001 (0.001) |
| doa_srp_phat_tuned_starss23speech | starss23_mic_eval_speech | 73 | 33.5 (22.9) | 25.3 (11.0) | 0.479 (0.491) | 0.628 (0.710) | 0.566 (0.662) | 0.628 (0.710) | 53.9 (58.9) | 0.001 (0.001) |
| doa_gcc_phat_synenh16k | syn_bench_enh_16k | 128 | 22.8 (7.3) | 20.0 (2.7) | 0.709 (0.918) | 0.789 (0.956) | 0.789 (0.956) | 0.789 (0.956) | 96.3 (90.2) | 0.002 (0.002) |
| doa_srp_phat_mask_m2_synenh16k | syn_bench_enh_16k | 128 | 7.9 (4.9) | 4.4 (2.5) | 0.890 (0.967) | 0.9 (1.0) | 0.9 (1.0) | 0.9 (1.0) | 1887.7 (1644.9) | 0.169 (0.150) |
| doa_srp_phat_mask_raw_synenh16k | syn_bench_enh_16k | 128 | 4.6 (3.4) | 3.1 (2.0) | 0.924 (0.986) | 0.971 (0.995) | 0.971 (0.995) | 0.971 (0.995) | 1869.4 (1630.7) | 0.168 (0.148) |
| doa_srp_phat_mask_synenh16k | syn_bench_enh_16k | 128 | 5.5 (4.2) | 3.2 (1.9) | 0.921 (0.977) | 1.0 (1.0) | 1.0 (1.0) | 1.0 (1.0) | 1885.4 (1660.6) | 0.170 (0.151) |
| doa_srp_phat_raw_synenh16k | syn_bench_enh_16k | 128 | 25.0 (9.2) | 18.7 (3.2) | 0.725 (0.886) | 0.784 (0.938) | 0.784 (0.938) | 0.784 (0.938) | 96.1 (91.9) | 0.002 (0.002) |
| doa_srp_phat_synenh16k | syn_bench_enh_16k | 128 | 20.7 (7.3) | 16.7 (3.1) | 0.775 (0.943) | 0.835 (0.959) | 0.835 (0.959) | 0.835 (0.959) | 97.1 (94.2) | 0.002 (0.002) |
| doa_srp_phat_tuned_synenh16k | syn_bench_enh_16k | 128 | 17.9 (6.4) | 15.4 (3.0) | 0.803 (0.955) | 0.860 (0.969) | 0.860 (0.969) | 0.860 (0.969) | 85.2 (81.8) | 0.001 (0.001) |

### BF

‡ = model weights not cleared for commercial use (research / evaluation only).

| run | manifest | n | nr_db | sdi_db | snr_gain | si_sdr_i | pesq_wb | estoi | dnsmos_ovrl | dnsmos_ovrl_delta | dnsmos_sig | dnsmos_bak | wng_db | alg_latency_ms | us_p99 | rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf_das_estimated_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.5 (1.5) | 0.089 (0.091) | 2.0 (2.1) | 2.3 (2.3) | 9.0 (9.0) | 10.0 (10.0) | 180.7 (198.4) | 0.004 (0.004) |
| bf_gev_estimated_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.6 (1.6) | 0.237 (0.236) | 2.2 (2.2) | 2.7 (2.7) | -1.5 (-1.4) | 10.0 (10.0) | 381.6 (343.1) | 0.023 (0.021) |
| bf_gev_mask_dfn3rs_maskdoa_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.7 (1.8) | 0.343 (0.341) | 2.3 (2.4) | 2.8 (2.9) | 0.383 (0.767) | 44.0 (44.0) | 4080.0 (3051.4) | 0.374 (0.291) |
| bf_mvdr_estimated_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.7 (1.7) | 0.321 (0.328) | 2.4 (2.4) | 2.9 (3.0) | 5.4 (5.4) | 10.0 (10.0) | 258.7 (256.4) | 0.013 (0.011) |
| bf_mvdr_mask_dfn3rs_maskdoa_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.6 (1.7) | 0.244 (0.270) | 2.3 (2.3) | 3.0 (3.0) | 4.9 (4.8) | 44.0 (44.0) | 4029.4 (3023.2) | 0.369 (0.284) |
| bf_mvdr_mask_gtcrn_estimated_ami ‡ | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.7 (1.7) | 0.274 (0.302) | 2.3 (2.3) | 3.0 (3.0) | 4.8 (4.7) | 40.0 (40.0) | 835.6 (903.5) | 0.048 (0.050) |
| bf_mvdr_rtf_estimated_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.6 (1.6) | 0.169 (0.163) | 2.1 (2.2) | 2.6 (2.6) | -1.5 (-1.4) | 10.0 (10.0) | 376.0 (410.0) | 0.024 (0.025) |
| bf_mvdr_rtf_mask_dfn3rs_maskdoa_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.7 (1.7) | 0.282 (0.282) | 2.3 (2.3) | 2.8 (2.8) | 0.383 (0.767) | 44.0 (44.0) | 4099.7 (3105.2) | 0.375 (0.291) |
| bf_mvdr_rtf_mask_gtcrn_estimated_ami ‡ | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.5 (1.5) | 0.143 (0.117) | 2.1 (2.1) | 2.5 (2.6) | 0.086 (0.331) | 40.0 (40.0) | 979.9 (1029.7) | 0.059 (0.062) |
| bf_mvdr_souden_estimated_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.3 (1.3) | -0.090 (-0.126) | 1.7 (1.7) | 2.6 (2.7) | -0.343 (-0.227) | 10.0 (10.0) | 450.8 (486.1) | 0.031 (0.031) |
| bf_sd_estimated_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.8 (1.7) | 0.359 (0.369) | 2.4 (2.4) | 2.9 (2.9) | 7.1 (7.1) | 10.0 (10.0) | 295.9 (309.1) | 0.005 (0.005) |
| bf_das_estimated_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.5 (1.5) | -0.048 (-0.045) | 2.2 (2.2) | 2.5 (2.5) | 8.5 (8.5) | 10.0 (10.0) | 140.0 (152.0) | 0.003 (0.004) |
| bf_gev_estimated_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.6 (1.6) | 0.102 (0.090) | 2.3 (2.3) | 3.0 (3.1) | -3.1 (-3.2) | 10.0 (10.0) | 308.6 (312.1) | 0.019 (0.018) |
| bf_gev_mask_dfn3rs_maskdoa_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.6 (1.6) | 0.038 (0.031) | 2.3 (2.3) | 2.7 (2.8) | -3.2 (-3.0) | 44.0 (44.0) | 3892.1 (2990.0) | 0.359 (0.285) |
| bf_mvdr_estimated_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.5 (1.5) | -0.060 (-0.056) | 2.2 (2.2) | 2.6 (2.6) | 5.0 (4.9) | 10.0 (10.0) | 204.9 (219.8) | 0.010 (0.011) |
| bf_mvdr_mask_dfn3rs_maskdoa_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.4 (1.4) | -0.122 (-0.120) | 2.1 (2.1) | 2.6 (2.6) | 4.3 (4.2) | 44.0 (44.0) | 3852.3 (3012.8) | 0.353 (0.280) |
| bf_mvdr_mask_gtcrn_estimated_dipco ‡ | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.4 (1.4) | -0.116 (-0.118) | 2.1 (2.1) | 2.6 (2.6) | 4.4 (4.3) | 40.0 (40.0) | 756.7 (785.5) | 0.044 (0.047) |
| bf_mvdr_rtf_estimated_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.6 (1.6) | 0.098 (0.090) | 2.3 (2.3) | 2.9 (3.0) | -3.1 (-3.2) | 10.0 (10.0) | 296.6 (319.2) | 0.019 (0.021) |
| bf_mvdr_rtf_mask_dfn3rs_maskdoa_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.6 (1.6) | 0.049 (0.043) | 2.3 (2.3) | 2.8 (2.8) | -3.2 (-3.0) | 44.0 (44.0) | 3903.9 (3020.5) | 0.360 (0.286) |
| bf_mvdr_rtf_mask_gtcrn_estimated_dipco ‡ | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.5 (1.5) | -0.010 (-0.012) | 2.2 (2.2) | 2.6 (2.6) | -2.2 (-2.2) | 40.0 (40.0) | 869.0 (894.4) | 0.054 (0.056) |
| bf_mvdr_souden_estimated_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.3 (1.3) | -0.214 (-0.202) | 1.8 (1.8) | 2.8 (2.9) | -1.7 (-1.8) | 10.0 (10.0) | 332.2 (366.0) | 0.023 (0.026) |
| bf_sd_estimated_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.4 (1.4) | -0.108 (-0.104) | 2.1 (2.2) | 2.4 (2.4) | 3.7 (3.6) | 10.0 (10.0) | 210.0 (198.8) | 0.004 (0.004) |
| bf_das_estimated_realman16k | realman_test_sub6_16k | 350 | 0.408 (0.084) | -14.8 (-14.8) | 0.314 (0.217) | 0.145 (0.129) | 1.2 (1.1) | 0.569 (0.605) | 1.5 (1.4) | 0.022 (0.012) | 2.0 (1.9) | 2.3 (2.2) | 8.5 (8.5) | 10.0 (10.0) | 162.5 (168.2) | 0.005 (0.006) |
| bf_das_oracle_realman16k | realman_test_sub6_16k | 350 | 0.481 (0.092) | -15.6 (-15.6) | 0.523 (0.308) | 0.715 (0.453) | 1.2 (1.1) | 0.610 (0.624) | 1.5 (1.4) | 0.039 (0.024) | 2.1 (1.9) | 2.3 (2.2) | 8.5 (8.5) | 10.0 (10.0) | 38.9 (41.9) | 0.003 (0.004) |
| bf_gev_estimated_realman16k | realman_test_sub6_16k | 350 | 5.9 (3.7) | -8.2 (-8.3) | 5.3 (3.2) | 2.2 (1.6) | 1.2 (1.2) | 0.618 (0.638) | 1.8 (1.7) | 0.337 (0.321) | 2.4 (2.3) | 3.0 (3.1) | -1.8 (-0.6) | 10.0 (10.0) | 343.2 (311.9) | 0.022 (0.020) |
| bf_gev_mask_denseunet_oracle_realman16k | realman_test_sub6_16k | 350 | 2.3 (1.6) | -9.6 (-9.8) | 2.0 (1.1) | 1.7 (1.2) | 1.3 (1.2) | 0.636 (0.665) | 1.7 (1.5) | 0.216 (0.170) | 2.2 (2.2) | 2.6 (2.5) | 1.4 (1.6) | 40.0 (40.0) | 16106.3 (16131.3) | 0.998 (0.897) |
| bf_gev_mask_dfn3rs_maskdoa_realman16k | realman_test_sub6_16k | 350 | 7.6 (6.7) | -8.8 (-8.8) | 6.6 (5.6) | 3.3 (2.8) | 1.3 (1.2) | 0.610 (0.652) | 1.7 (1.6) | 0.276 (0.248) | 2.3 (2.2) | 2.8 (2.8) | -0.450 (0.085) | 44.0 (44.0) | 4259.6 (3317.1) | 0.368 (0.312) |
| bf_gev_mask_dfn3rs_oracle_realman16k | realman_test_sub6_16k | 350 | 7.6 (6.7) | -8.8 (-8.8) | 6.6 (5.6) | 3.3 (2.8) | 1.3 (1.2) | 0.610 (0.652) | 1.7 (1.6) | 0.276 (0.248) | 2.3 (2.2) | 2.8 (2.8) | -0.427 (0.190) | 44.0 (44.0) | 1939.5 (1533.6) | 0.177 (0.139) |
| bf_gev_mask_gtcrn_oracle_realman16k ‡ | realman_test_sub6_16k | 350 | 1.8 (1.3) | -10.8 (-11.1) | 1.6 (1.0) | 1.3 (1.0) | 1.2 (1.2) | 0.615 (0.647) | 1.6 (1.5) | 0.156 (0.141) | 2.2 (2.1) | 2.5 (2.4) | 1.2 (1.5) | 40.0 (40.0) | 702.7 (721.8) | 0.048 (0.051) |
| bf_gev_oracle_oraclenoise_realman16k | realman_test_sub6_16k | 350 | 8.2 (4.5) | -8.0 (-8.2) | 7.8 (4.3) | 3.7 (2.8) | 1.3 (1.2) | 0.691 (0.725) | 1.7 (1.6) | 0.295 (0.264) | 2.3 (2.3) | 2.7 (2.6) | 3.9 (4.2) | 10.0 (10.0) | 213.1 (216.0) | 0.020 (0.019) |
| bf_gev_oracle_realman16k | realman_test_sub6_16k | 350 | 5.9 (3.7) | -8.2 (-8.3) | 5.3 (3.2) | 2.2 (1.6) | 1.2 (1.2) | 0.618 (0.638) | 1.8 (1.7) | 0.337 (0.321) | 2.4 (2.3) | 3.0 (3.1) | 0.106 (0.218) | 10.0 (10.0) | 203.5 (191.9) | 0.019 (0.018) |
| bf_gev_tuned_estimated_realman16k | realman_test_sub6_16k | 350 | 11.5 (11.1) | -6.7 (-6.6) | 10.1 (9.7) | 2.6 (2.1) | 1.2 (1.1) | 0.541 (0.551) | 1.9 (1.8) | 0.421 (0.433) | 2.4 (2.4) | 3.3 (3.5) | -4.0 (-3.4) | 10.0 (10.0) | 327.1 (285.6) | 0.021 (0.019) |
| bf_mpdr_oracle_realman16k | realman_test_sub6_16k | 350 | 8.7 (9.4) | -2.8 (-2.7) | 1.0 (1.1) | 0.682 (0.957) | 1.1 (1.1) | 0.548 (0.565) | 1.5 (1.5) | 0.066 (0.112) | 2.2 (2.2) | 2.8 (2.9) | 2.2 (2.2) | 10.0 (10.0) | 108.7 (116.3) | 0.010 (0.011) |
| bf_mvdr_estimated_maskdoa_realman16k | realman_test_sub6_16k | 350 | 7.9 (8.4) | -4.1 (-3.9) | 2.8 (2.9) | 1.5 (1.6) | 1.2 (1.1) | 0.621 (0.653) | 1.7 (1.6) | 0.232 (0.245) | 2.3 (2.3) | 2.9 (2.9) | 4.2 (4.4) | 10.0 (10.0) | 1959.3 (1583.1) | 0.170 (0.134) |
| bf_mvdr_estimated_realman16k | realman_test_sub6_16k | 350 | 7.7 (8.2) | -3.8 (-3.7) | 2.3 (2.5) | -0.629 (0.535) | 1.2 (1.1) | 0.570 (0.631) | 1.7 (1.6) | 0.215 (0.208) | 2.3 (2.3) | 2.9 (2.9) | 4.0 (4.1) | 10.0 (10.0) | 234.2 (246.2) | 0.013 (0.014) |
| bf_mvdr_mask_denseunet_oracle_realman16k | realman_test_sub6_16k | 350 | 8.8 (9.6) | -3.6 (-3.4) | 2.3 (2.7) | 2.9 (3.2) | 1.2 (1.1) | 0.647 (0.667) | 1.7 (1.7) | 0.280 (0.291) | 2.4 (2.4) | 3.0 (3.1) | 3.2 (3.3) | 40.0 (40.0) | 16009.6 (16140.1) | 0.990 (0.878) |
| bf_mvdr_mask_dfn3rs_maskdoa_realman16k | realman_test_sub6_16k | 350 | 8.7 (9.5) | -2.8 (-2.7) | 1.2 (1.2) | 0.177 (0.651) | 1.1 (1.1) | 0.558 (0.589) | 1.6 (1.5) | 0.140 (0.177) | 2.3 (2.2) | 2.9 (3.0) | 2.8 (2.9) | 44.0 (44.0) | 3974.6 (3034.1) | 0.362 (0.287) |
| bf_mvdr_mask_dfn3rs_oracle_realman16k | realman_test_sub6_16k | 350 | 8.8 (9.6) | -3.1 (-2.9) | 1.5 (1.7) | 1.8 (2.2) | 1.1 (1.1) | 0.603 (0.621) | 1.6 (1.6) | 0.177 (0.209) | 2.3 (2.3) | 2.9 (3.0) | 2.5 (2.5) | 44.0 (44.0) | 1884.7 (1432.0) | 0.171 (0.133) |
| bf_mvdr_mask_gtcrn_oracle_realman16k ‡ | realman_test_sub6_16k | 350 | 8.8 (9.6) | -3.2 (-3.1) | 1.7 (1.9) | 1.9 (2.4) | 1.1 (1.1) | 0.610 (0.632) | 1.6 (1.6) | 0.183 (0.209) | 2.3 (2.3) | 2.9 (3.0) | 2.8 (2.7) | 40.0 (40.0) | 726.5 (740.7) | 0.045 (0.048) |
| bf_mvdr_oracle_oraclenoise_realman16k | realman_test_sub6_16k | 350 | 9.4 (9.7) | -4.5 (-4.6) | 6.0 (6.0) | 4.4 (4.2) | 1.3 (1.2) | 0.710 (0.741) | 1.8 (1.8) | 0.381 (0.384) | 2.5 (2.4) | 3.0 (3.1) | 5.8 (5.8) | 10.0 (10.0) | 125.2 (125.4) | 0.011 (0.012) |
| bf_mvdr_oracle_realman16k | realman_test_sub6_16k | 350 | 7.9 (8.5) | -4.7 (-4.4) | 3.3 (3.3) | 3.3 (3.1) | 1.2 (1.2) | 0.658 (0.683) | 1.7 (1.7) | 0.274 (0.296) | 2.4 (2.4) | 2.9 (3.0) | 4.1 (4.3) | 10.0 (10.0) | 110.6 (119.7) | 0.010 (0.011) |
| bf_mvdr_rtf_estimated_realman16k | realman_test_sub6_16k | 350 | 5.5 (3.3) | -8.5 (-8.5) | 4.4 (2.5) | 1.9 (1.4) | 1.2 (1.1) | 0.607 (0.621) | 1.7 (1.6) | 0.272 (0.257) | 2.3 (2.2) | 2.8 (2.8) | -1.8 (-0.6) | 10.0 (10.0) | 298.4 (300.7) | 0.020 (0.020) |
| bf_mvdr_rtf_mask_denseunet_oracle_realman16k | realman_test_sub6_16k | 350 | 3.0 (1.5) | -9.9 (-10.0) | 2.2 (0.8) | 1.8 (1.0) | 1.3 (1.2) | 0.629 (0.659) | 1.6 (1.5) | 0.205 (0.171) | 2.2 (2.2) | 2.6 (2.5) | 1.4 (1.6) | 40.0 (40.0) | 15943.1 (13046.3) | 0.996 (0.831) |
| bf_mvdr_rtf_mask_dfn3rs_maskdoa_realman16k | realman_test_sub6_16k | 350 | 8.1 (7.2) | -9.0 (-9.0) | 6.7 (5.8) | 3.3 (2.6) | 1.3 (1.2) | 0.603 (0.646) | 1.7 (1.6) | 0.266 (0.249) | 2.3 (2.2) | 2.8 (2.8) | -0.450 (0.085) | 44.0 (44.0) | 4044.5 (3227.8) | 0.369 (0.292) |
| bf_mvdr_rtf_mask_dfn3rs_oracle_realman16k | realman_test_sub6_16k | 350 | 8.1 (7.2) | -9.0 (-9.0) | 6.7 (5.8) | 3.3 (2.6) | 1.3 (1.2) | 0.603 (0.646) | 1.7 (1.6) | 0.266 (0.249) | 2.3 (2.2) | 2.8 (2.8) | -0.427 (0.190) | 44.0 (44.0) | 1962.5 (1485.3) | 0.179 (0.142) |
| bf_mvdr_rtf_mask_gtcrn_oracle_realman16k ‡ | realman_test_sub6_16k | 350 | 2.4 (1.2) | -11.2 (-11.4) | 1.8 (0.7) | 1.3 (0.8) | 1.2 (1.2) | 0.608 (0.638) | 1.6 (1.5) | 0.154 (0.134) | 2.2 (2.1) | 2.5 (2.4) | 1.2 (1.5) | 40.0 (40.0) | 837.7 (895.8) | 0.055 (0.058) |
| bf_mvdr_rtf_oracle_oraclenoise_realman16k | realman_test_sub6_16k | 350 | 8.1 (4.8) | -8.4 (-8.3) | 7.2 (4.1) | 3.7 (2.5) | 1.3 (1.2) | 0.683 (0.718) | 1.7 (1.6) | 0.289 (0.269) | 2.3 (2.3) | 2.7 (2.6) | 3.9 (4.2) | 10.0 (10.0) | 211.3 (227.7) | 0.020 (0.021) |
| bf_mvdr_rtf_oracle_realman16k | realman_test_sub6_16k | 350 | 5.5 (3.3) | -8.5 (-8.5) | 4.4 (2.5) | 1.9 (1.4) | 1.2 (1.1) | 0.607 (0.621) | 1.7 (1.6) | 0.272 (0.257) | 2.3 (2.2) | 2.8 (2.8) | 0.106 (0.218) | 10.0 (10.0) | 202.2 (215.1) | 0.019 (0.020) |
| bf_mvdr_rtf_tuned_estimated_realman16k | realman_test_sub6_16k | 350 | 9.7 (9.4) | -7.0 (-7.0) | 8.0 (7.6) | 2.0 (1.8) | 1.2 (1.1) | 0.534 (0.541) | 1.8 (1.7) | 0.312 (0.312) | 2.3 (2.3) | 3.1 (3.2) | -4.0 (-3.4) | 10.0 (10.0) | 293.4 (259.5) | 0.020 (0.017) |
| bf_mvdr_souden_oracle_realman16k | realman_test_sub6_16k | 350 | -7.2 (-4.7) | 1.8 (-1.4) | -2.4 (-0.7) | -8.9 (-5.5) | 1.1 (1.1) | 0.567 (0.589) | 1.4 (1.3) | -0.043 (-0.041) | 1.8 (1.7) | 2.5 (2.5) | 0.669 (0.771) | 10.0 (10.0) | 249.0 (264.8) | 0.023 (0.026) |
| bf_mvdr_tuned_estimated_realman16k | realman_test_sub6_16k | 350 | 9.9 (10.1) | -2.6 (-2.6) | 2.8 (2.5) | -1.2 (-0.2) | 1.2 (1.1) | 0.567 (0.624) | 1.7 (1.7) | 0.276 (0.300) | 2.4 (2.4) | 3.0 (3.1) | 3.3 (3.3) | 10.0 (10.0) | 211.8 (195.7) | 0.012 (0.011) |
| bf_sd_estimated_realman16k | realman_test_sub6_16k | 350 | 1.0 (1.1) | -2.6 (-2.8) | -0.340 (-0.584) | -2.7 (-1.1) | 1.2 (1.1) | 0.616 (0.696) | 1.6 (1.6) | 0.197 (0.167) | 2.3 (2.2) | 2.6 (2.6) | 5.6 (5.5) | 10.0 (10.0) | 246.9 (222.3) | 0.006 (0.006) |
| bf_sd_oracle_realman16k | realman_test_sub6_16k | 350 | 1.1 (1.2) | -3.5 (-3.8) | 0.488 (0.117) | 1.6 (1.6) | 1.2 (1.2) | 0.704 (0.738) | 1.7 (1.7) | 0.290 (0.260) | 2.4 (2.3) | 2.7 (2.7) | 5.6 (5.5) | 10.0 (10.0) | 57.8 (41.5) | 0.004 (0.004) |
| bf_das_estimated_synenh16k | syn_bench_enh_16k | 128 | 0.765 (0.310) | -8.2 (-7.9) | -0.019 (-0.246) | -2.1 (-1.7) | 1.2 (1.2) | 0.606 (0.620) | 1.4 (1.1) | 0.065 (0.011) | 1.8 (1.3) | 1.5 (1.2) | 7.7 (7.8) | 10.0 (10.0) | 134.6 (136.8) | 0.005 (0.005) |
| bf_das_oracle_synenh16k | syn_bench_enh_16k | 128 | 0.969 (0.310) | -9.6 (-9.0) | 0.391 (-0.057) | -1.2 (-1.2) | 1.3 (1.2) | 0.626 (0.627) | 1.4 (1.2) | 0.093 (0.025) | 1.8 (1.3) | 1.5 (1.2) | 7.7 (7.8) | 10.0 (10.0) | 36.0 (33.7) | 0.003 (0.003) |
| bf_gev_estimated_synenh16k | syn_bench_enh_16k | 128 | 2.0 (1.2) | -7.3 (-7.0) | 0.909 (0.389) | -1.6 (-1.7) | 1.2 (1.2) | 0.616 (0.626) | 1.6 (1.2) | 0.234 (0.056) | 2.0 (1.5) | 1.7 (1.3) | -4.7 (-4.4) | 10.0 (10.0) | 279.3 (263.0) | 0.018 (0.018) |
| bf_gev_mask_denseunet_oracle_synenh16k | syn_bench_enh_16k | 128 | 2.6 (1.6) | -7.8 (-7.2) | 1.5 (0.9) | -0.942 (-0.927) | 1.3 (1.2) | 0.642 (0.653) | 1.7 (1.4) | 0.344 (0.124) | 2.2 (2.1) | 1.8 (1.4) | 0.875 (0.915) | 40.0 (40.0) | 16269.3 (17078.0) | 1.0 (1.0) |
| bf_gev_mask_dfn3rs_maskdoa_synenh16k | syn_bench_enh_16k | 128 | 3.3 (2.0) | -7.7 (-7.1) | 2.0 (1.1) | -0.808 (-0.933) | 1.3 (1.2) | 0.629 (0.641) | 1.7 (1.4) | 0.337 (0.147) | 2.2 (2.0) | 1.8 (1.4) | 0.201 (0.680) | 44.0 (44.0) | 4100.4 (3675.8) | 0.385 (0.347) |
| bf_gev_mask_dfn3rs_oracle_synenh16k | syn_bench_enh_16k | 128 | 3.3 (2.0) | -7.7 (-7.1) | 2.0 (1.1) | -0.808 (-0.933) | 1.3 (1.2) | 0.629 (0.641) | 1.7 (1.4) | 0.337 (0.147) | 2.2 (2.0) | 1.8 (1.4) | 0.043 (0.614) | 44.0 (44.0) | 2180.7 (2030.7) | 0.185 (0.178) |
| bf_gev_mask_gtcrn_oracle_synenh16k ‡ | syn_bench_enh_16k | 128 | 2.1 (1.2) | -8.3 (-8.0) | 1.2 (0.5) | -0.8 (-1.0) | 1.3 (1.2) | 0.644 (0.649) | 1.7 (1.3) | 0.334 (0.147) | 2.2 (1.8) | 1.8 (1.4) | 0.421 (0.532) | 40.0 (40.0) | 634.5 (629.2) | 0.044 (0.043) |
| bf_gev_oracle_oraclenoise_synenh16k | syn_bench_enh_16k | 128 | 9.1 (8.1) | -7.7 (-7.2) | 8.2 (7.0) | 1.8 (1.6) | 1.5 (1.4) | 0.684 (0.691) | 1.9 (2.0) | 0.612 (0.519) | 2.6 (3.0) | 2.1 (2.1) | 2.5 (2.9) | 10.0 (10.0) | 282.8 (189.0) | 0.019 (0.016) |
| bf_gev_oracle_synenh16k | syn_bench_enh_16k | 128 | 2.0 (1.2) | -7.3 (-7.0) | 0.909 (0.389) | -1.6 (-1.7) | 1.2 (1.2) | 0.616 (0.626) | 1.6 (1.2) | 0.234 (0.056) | 2.0 (1.5) | 1.7 (1.3) | -4.1 (-3.7) | 10.0 (10.0) | 267.7 (183.2) | 0.019 (0.017) |
| bf_gev_tuned_estimated_synenh16k | syn_bench_enh_16k | 128 | 4.0 (2.7) | -6.5 (-6.3) | 2.4 (1.1) | -1.7 (-1.8) | 1.2 (1.2) | 0.606 (0.619) | 1.7 (1.3) | 0.345 (0.134) | 2.1 (1.7) | 1.9 (1.4) | -5.3 (-5.1) | 10.0 (10.0) | 403.0 (291.1) | 0.021 (0.019) |
| bf_mpdr_oracle_synenh16k | syn_bench_enh_16k | 128 | 3.4 (2.5) | -4.9 (-4.7) | 0.009 (-0.627) | -3.7 (-3.9) | 1.2 (1.2) | 0.605 (0.604) | 1.5 (1.2) | 0.196 (0.041) | 2.0 (1.4) | 1.6 (1.2) | 2.1 (2.3) | 10.0 (10.0) | 95.2 (96.9) | 0.008 (0.009) |
| bf_mvdr_estimated_maskdoa_synenh16k | syn_bench_enh_16k | 128 | 3.5 (2.5) | -5.7 (-5.6) | 1.5 (0.8) | -2.3 (-2.2) | 1.3 (1.2) | 0.641 (0.640) | 1.7 (1.6) | 0.409 (0.246) | 2.3 (2.1) | 1.8 (1.6) | 3.0 (3.5) | 10.0 (10.0) | 2205.9 (1971.5) | 0.181 (0.167) |
| bf_mvdr_estimated_synenh16k | syn_bench_enh_16k | 128 | 2.9 (2.3) | -4.8 (-4.9) | 0.289 (0.070) | -4.2 (-3.4) | 1.2 (1.2) | 0.600 (0.625) | 1.7 (1.3) | 0.321 (0.114) | 2.2 (1.8) | 1.7 (1.4) | 2.8 (3.2) | 10.0 (10.0) | 187.9 (188.5) | 0.011 (0.010) |
| bf_mvdr_mask_denseunet_oracle_synenh16k | syn_bench_enh_16k | 128 | 3.7 (2.6) | -5.9 (-5.6) | 1.1 (0.5) | -2.2 (-2.3) | 1.3 (1.2) | 0.640 (0.643) | 1.8 (1.7) | 0.475 (0.289) | 2.4 (2.5) | 1.9 (1.8) | 2.9 (3.2) | 40.0 (40.0) | 16204.5 (16893.0) | 0.996 (0.960) |
| bf_mvdr_mask_dfn3rs_maskdoa_synenh16k | syn_bench_enh_16k | 128 | 3.4 (2.5) | -5.1 (-5.0) | 0.380 (-0.176) | -3.2 (-3.5) | 1.2 (1.2) | 0.612 (0.613) | 1.7 (1.4) | 0.348 (0.184) | 2.2 (2.0) | 1.8 (1.4) | 2.4 (2.7) | 44.0 (44.0) | 4002.1 (3542.7) | 0.380 (0.341) |
| bf_mvdr_mask_dfn3rs_oracle_synenh16k | syn_bench_enh_16k | 128 | 3.5 (2.5) | -5.5 (-5.2) | 0.667 (0.015) | -2.7 (-3.1) | 1.2 (1.2) | 0.624 (0.627) | 1.7 (1.4) | 0.366 (0.184) | 2.3 (2.1) | 1.8 (1.5) | 2.5 (2.7) | 44.0 (44.0) | 2396.1 (1888.2) | 0.181 (0.183) |
| bf_mvdr_mask_gtcrn_oracle_synenh16k ‡ | syn_bench_enh_16k | 128 | 3.6 (2.5) | -6.0 (-5.7) | 1.0 (0.4) | -2.1 (-2.3) | 1.3 (1.2) | 0.641 (0.642) | 1.8 (1.6) | 0.434 (0.216) | 2.3 (2.2) | 1.9 (1.6) | 3.0 (3.3) | 40.0 (40.0) | 709.0 (753.0) | 0.044 (0.047) |
| bf_mvdr_oracle_oraclenoise_synenh16k | syn_bench_enh_16k | 128 | 4.0 (2.9) | -6.4 (-5.9) | 2.5 (1.7) | -1.2 (-1.4) | 1.3 (1.3) | 0.674 (0.677) | 1.9 (1.8) | 0.522 (0.334) | 2.4 (2.7) | 2.0 (1.8) | 4.4 (4.5) | 10.0 (10.0) | 104.0 (103.0) | 0.009 (0.009) |
| bf_mvdr_oracle_synenh16k | syn_bench_enh_16k | 128 | 3.6 (2.5) | -6.3 (-6.1) | 1.8 (0.9) | -1.7 (-1.8) | 1.3 (1.3) | 0.650 (0.652) | 1.8 (1.6) | 0.425 (0.256) | 2.3 (2.2) | 1.8 (1.6) | 3.0 (3.5) | 10.0 (10.0) | 98.0 (94.4) | 0.009 (0.008) |
| bf_mvdr_rtf_estimated_synenh16k | syn_bench_enh_16k | 128 | 2.0 (1.2) | -7.8 (-7.4) | 0.915 (0.283) | -1.4 (-1.4) | 1.2 (1.2) | 0.617 (0.625) | 1.6 (1.2) | 0.231 (0.043) | 2.0 (1.3) | 1.7 (1.2) | -4.7 (-4.4) | 10.0 (10.0) | 246.0 (241.6) | 0.017 (0.017) |
| bf_mvdr_rtf_mask_denseunet_oracle_synenh16k | syn_bench_enh_16k | 128 | 2.6 (1.6) | -8.3 (-8.0) | 1.5 (0.8) | -0.681 (-0.803) | 1.3 (1.2) | 0.644 (0.657) | 1.7 (1.3) | 0.334 (0.090) | 2.2 (1.9) | 1.8 (1.3) | 0.875 (0.915) | 40.0 (40.0) | 16122.6 (15373.9) | 1.000 (0.960) |
| bf_mvdr_rtf_mask_dfn3rs_maskdoa_synenh16k | syn_bench_enh_16k | 128 | 3.2 (2.0) | -8.1 (-7.6) | 2.0 (1.1) | -0.596 (-0.897) | 1.3 (1.2) | 0.629 (0.643) | 1.7 (1.4) | 0.331 (0.100) | 2.2 (2.0) | 1.8 (1.4) | 0.201 (0.680) | 44.0 (44.0) | 4073.8 (3604.2) | 0.383 (0.346) |
| bf_mvdr_rtf_mask_dfn3rs_oracle_synenh16k | syn_bench_enh_16k | 128 | 3.2 (2.0) | -8.1 (-7.6) | 2.0 (1.1) | -0.596 (-0.897) | 1.3 (1.2) | 0.629 (0.643) | 1.7 (1.4) | 0.331 (0.100) | 2.2 (2.0) | 1.8 (1.4) | 0.043 (0.614) | 44.0 (44.0) | 1999.6 (1816.5) | 0.185 (0.165) |
| bf_mvdr_rtf_mask_gtcrn_oracle_synenh16k ‡ | syn_bench_enh_16k | 128 | 2.1 (1.2) | -8.9 (-8.6) | 1.2 (0.5) | -0.507 (-0.842) | 1.3 (1.2) | 0.645 (0.650) | 1.6 (1.3) | 0.304 (0.115) | 2.1 (1.6) | 1.7 (1.3) | 0.421 (0.532) | 40.0 (40.0) | 801.5 (854.6) | 0.053 (0.054) |
| bf_mvdr_rtf_oracle_oraclenoise_synenh16k | syn_bench_enh_16k | 128 | 9.0 (8.0) | -8.3 (-7.5) | 8.0 (6.9) | 2.2 (1.9) | 1.5 (1.4) | 0.686 (0.696) | 1.9 (2.0) | 0.600 (0.470) | 2.6 (3.0) | 2.1 (2.0) | 2.5 (2.9) | 10.0 (10.0) | 180.4 (180.5) | 0.017 (0.016) |
| bf_mvdr_rtf_oracle_synenh16k | syn_bench_enh_16k | 128 | 2.0 (1.2) | -7.8 (-7.4) | 0.915 (0.283) | -1.4 (-1.4) | 1.2 (1.2) | 0.617 (0.625) | 1.6 (1.2) | 0.231 (0.043) | 2.0 (1.3) | 1.7 (1.2) | -4.1 (-3.7) | 10.0 (10.0) | 174.6 (175.9) | 0.016 (0.016) |
| bf_mvdr_rtf_tuned_estimated_synenh16k | syn_bench_enh_16k | 128 | 3.9 (2.7) | -6.9 (-6.7) | 2.3 (1.2) | -1.4 (-1.6) | 1.2 (1.2) | 0.607 (0.620) | 1.6 (1.3) | 0.302 (0.069) | 2.1 (1.7) | 1.8 (1.4) | -5.3 (-5.1) | 10.0 (10.0) | 240.6 (231.1) | 0.017 (0.016) |
| bf_mvdr_souden_oracle_synenh16k | syn_bench_enh_16k | 128 | -7.7 (-4.4) | -2.9 (-6.0) | -7.3 (-5.5) | -11.0 (-7.2) | 1.2 (1.1) | 0.625 (0.624) | 1.5 (1.2) | 0.168 (0.033) | 1.8 (1.4) | 1.8 (1.4) | -0.976 (-0.432) | 10.0 (10.0) | 197.1 (194.8) | 0.018 (0.016) |
| bf_mvdr_tuned_estimated_synenh16k | syn_bench_enh_16k | 128 | 3.7 (3.3) | -4.2 (-4.2) | 1.0 (0.9) | -4.7 (-3.6) | 1.3 (1.2) | 0.597 (0.616) | 1.7 (1.4) | 0.359 (0.097) | 2.2 (1.9) | 1.8 (1.4) | 1.7 (2.3) | 10.0 (10.0) | 169.2 (168.3) | 0.010 (0.009) |
| bf_sd_estimated_synenh16k | syn_bench_enh_16k | 128 | 3.3 (3.0) | -4.6 (-4.5) | 0.508 (0.551) | -4.4 (-3.2) | 1.3 (1.2) | 0.599 (0.623) | 1.8 (1.5) | 0.434 (0.215) | 2.3 (2.2) | 1.9 (1.5) | 4.3 (4.2) | 10.0 (10.0) | 202.4 (174.1) | 0.005 (0.005) |
| bf_sd_oracle_synenh16k | syn_bench_enh_16k | 128 | 3.9 (3.3) | -5.9 (-5.3) | 2.1 (1.8) | -1.7 (-1.9) | 1.3 (1.2) | 0.647 (0.651) | 1.9 (2.0) | 0.583 (0.405) | 2.6 (2.9) | 2.0 (1.9) | 4.3 (4.2) | 10.0 (10.0) | 32.8 (34.3) | 0.003 (0.003) |
| bf_das_estimated_synenh48k | syn_bench_enh_48k | 128 | 0.774 (0.316) | -8.5 (-8.5) | 0.004 (-0.164) | -2.0 (-1.7) | 1.2 (1.2) | 0.607 (0.619) | 1.5 (1.1) | 0.067 (0.015) | 1.8 (1.3) | 1.5 (1.2) | 7.7 (7.8) | 10.0 (10.0) | 450.7 (467.2) | 0.016 (0.017) |
| bf_das_oracle_synenh48k | syn_bench_enh_48k | 128 | 0.969 (0.333) | -9.9 (-9.8) | 0.407 (-0.003) | -1.1 (-1.0) | 1.3 (1.2) | 0.631 (0.635) | 1.5 (1.2) | 0.100 (0.021) | 1.9 (1.4) | 1.6 (1.2) | 7.7 (7.8) | 10.0 (10.0) | 112.8 (116.9) | 0.010 (0.010) |
| bf_gev_estimated_synenh48k | syn_bench_enh_48k | 128 | 2.2 (1.1) | -7.5 (-7.0) | 1.1 (0.3) | -1.6 (-1.5) | 1.3 (1.2) | 0.623 (0.625) | 1.6 (1.2) | 0.223 (0.041) | 2.1 (1.5) | 1.8 (1.3) | -3.4 (-2.6) | 10.0 (10.0) | 840.6 (806.0) | 0.053 (0.052) |
| bf_gev_mask_dfn3_oracle_synenh48k | syn_bench_enh_48k | 128 | 4.9 (4.5) | -7.7 (-7.5) | 3.5 (3.1) | -0.135 (-0.320) | 1.3 (1.3) | 0.632 (0.639) | 1.8 (1.6) | 0.386 (0.234) | 2.3 (2.4) | 1.9 (1.6) | -2.1 (-2.1) | 40.0 (40.0) | 2256.6 (2174.0) | 0.211 (0.202) |
| bf_gev_oracle_oraclenoise_synenh48k | syn_bench_enh_48k | 128 | 9.6 (8.7) | -8.0 (-7.5) | 8.7 (7.9) | 2.2 (1.5) | 1.5 (1.4) | 0.688 (0.691) | 2.0 (2.1) | 0.632 (0.587) | 2.7 (3.2) | 2.2 (2.3) | 1.1 (0.7) | 10.0 (10.0) | 540.4 (546.5) | 0.051 (0.051) |
| bf_gev_oracle_synenh48k | syn_bench_enh_48k | 128 | 2.2 (1.1) | -7.5 (-7.0) | 1.1 (0.3) | -1.6 (-1.5) | 1.3 (1.2) | 0.623 (0.625) | 1.6 (1.2) | 0.223 (0.041) | 2.1 (1.5) | 1.8 (1.3) | -3.2 (-2.1) | 10.0 (10.0) | 499.5 (487.8) | 0.047 (0.046) |
| bf_gev_tuned_estimated_synenh48k | syn_bench_enh_48k | 128 | 4.5 (2.6) | -6.5 (-6.0) | 3.0 (1.4) | -1.6 (-1.5) | 1.3 (1.2) | 0.612 (0.611) | 1.7 (1.4) | 0.305 (0.091) | 2.2 (1.9) | 1.9 (1.5) | -2.8 (-2.7) | 10.0 (10.0) | 856.9 (818.9) | 0.055 (0.054) |
| bf_mpdr_oracle_synenh48k | syn_bench_enh_48k | 128 | 3.4 (2.8) | -5.1 (-4.7) | 0.059 (-0.498) | -3.5 (-3.9) | 1.2 (1.2) | 0.611 (0.613) | 1.6 (1.2) | 0.192 (0.054) | 2.1 (1.5) | 1.7 (1.3) | 4.1 (4.3) | 10.0 (10.0) | 281.9 (287.3) | 0.026 (0.027) |
| bf_mvdr_estimated_synenh48k | syn_bench_enh_48k | 128 | 2.9 (2.6) | -4.7 (-4.8) | 0.185 (0.177) | -4.2 (-3.4) | 1.3 (1.2) | 0.602 (0.628) | 1.7 (1.3) | 0.285 (0.073) | 2.2 (1.6) | 1.8 (1.3) | 4.3 (4.7) | 10.0 (10.0) | 602.6 (601.0) | 0.033 (0.031) |
| bf_mvdr_mask_dfn3_oracle_synenh48k | syn_bench_enh_48k | 128 | 3.5 (2.9) | -5.7 (-5.3) | 0.747 (0.168) | -2.6 (-3.0) | 1.3 (1.2) | 0.631 (0.631) | 1.8 (1.6) | 0.376 (0.250) | 2.4 (2.4) | 1.9 (1.7) | 4.1 (4.3) | 40.0 (40.0) | 2088.6 (1984.0) | 0.195 (0.181) |
| bf_mvdr_oracle_oraclenoise_synenh48k | syn_bench_enh_48k | 128 | 4.0 (3.2) | -6.6 (-5.9) | 2.5 (1.9) | -1.1 (-1.6) | 1.4 (1.3) | 0.677 (0.682) | 1.9 (2.0) | 0.548 (0.471) | 2.6 (2.9) | 2.1 (2.0) | 5.4 (5.7) | 10.0 (10.0) | 311.5 (314.2) | 0.029 (0.027) |
| bf_mvdr_oracle_synenh48k | syn_bench_enh_48k | 128 | 3.5 (2.9) | -6.4 (-6.0) | 1.8 (1.2) | -1.6 (-1.9) | 1.3 (1.2) | 0.655 (0.654) | 1.8 (1.7) | 0.439 (0.338) | 2.4 (2.6) | 2.0 (1.8) | 4.3 (4.9) | 10.0 (10.0) | 288.2 (291.4) | 0.027 (0.024) |
| bf_mvdr_rtf_estimated_synenh48k | syn_bench_enh_48k | 128 | 2.1 (1.0) | -7.9 (-7.4) | 1.1 (0.1) | -1.3 (-1.4) | 1.3 (1.2) | 0.623 (0.622) | 1.6 (1.2) | 0.193 (0.030) | 2.0 (1.4) | 1.7 (1.3) | -3.4 (-2.6) | 10.0 (10.0) | 729.0 (704.6) | 0.049 (0.047) |
| bf_mvdr_rtf_mask_dfn3_oracle_synenh48k | syn_bench_enh_48k | 128 | 4.5 (4.1) | -8.2 (-8.0) | 3.1 (2.6) | -0.012 (-0.040) | 1.3 (1.2) | 0.632 (0.638) | 1.8 (1.6) | 0.371 (0.189) | 2.3 (2.4) | 1.9 (1.5) | -2.1 (-2.1) | 40.0 (40.0) | 2227.2 (2044.8) | 0.209 (0.194) |
| bf_mvdr_rtf_oracle_oraclenoise_synenh48k | syn_bench_enh_48k | 128 | 9.4 (8.7) | -8.5 (-7.9) | 8.5 (7.6) | 2.5 (1.8) | 1.5 (1.4) | 0.690 (0.694) | 2.0 (2.1) | 0.610 (0.510) | 2.7 (3.1) | 2.2 (2.3) | 1.1 (0.7) | 10.0 (10.0) | 564.4 (549.8) | 0.051 (0.049) |
| bf_mvdr_rtf_oracle_synenh48k | syn_bench_enh_48k | 128 | 2.1 (1.0) | -7.9 (-7.4) | 1.1 (0.1) | -1.3 (-1.4) | 1.3 (1.2) | 0.623 (0.622) | 1.6 (1.2) | 0.193 (0.030) | 2.0 (1.4) | 1.7 (1.3) | -3.2 (-2.1) | 10.0 (10.0) | 528.9 (505.3) | 0.048 (0.047) |
| bf_mvdr_rtf_tuned_estimated_synenh48k | syn_bench_enh_48k | 128 | 4.4 (2.5) | -6.9 (-6.3) | 2.8 (1.3) | -1.4 (-1.4) | 1.3 (1.2) | 0.612 (0.609) | 1.6 (1.2) | 0.236 (0.036) | 2.1 (1.5) | 1.8 (1.3) | -2.8 (-2.7) | 10.0 (10.0) | 755.2 (738.8) | 0.051 (0.050) |
| bf_mvdr_souden_oracle_synenh48k | syn_bench_enh_48k | 128 | -8.4 (-4.2) | -1.4 (-5.5) | -6.5 (-4.9) | -12.1 (-8.2) | 1.1 (1.1) | 0.627 (0.632) | 1.5 (1.1) | 0.088 (0.022) | 1.8 (1.3) | 1.8 (1.3) | -0.496 (-0.316) | 10.0 (10.0) | 600.9 (607.3) | 0.055 (0.053) |
| bf_mvdr_tuned_estimated_synenh48k | syn_bench_enh_48k | 128 | 3.7 (3.8) | -4.1 (-4.1) | 0.931 (0.881) | -4.9 (-3.8) | 1.3 (1.2) | 0.599 (0.626) | 1.7 (1.4) | 0.347 (0.153) | 2.3 (2.0) | 1.9 (1.4) | 3.6 (4.0) | 10.0 (10.0) | 538.5 (580.6) | 0.030 (0.029) |
| bf_sd_estimated_synenh48k | syn_bench_enh_48k | 128 | 3.3 (3.2) | -4.6 (-4.6) | 0.516 (0.612) | -4.5 (-3.0) | 1.3 (1.2) | 0.601 (0.627) | 1.8 (1.6) | 0.420 (0.213) | 2.4 (2.4) | 1.9 (1.7) | 6.5 (6.7) | 10.0 (10.0) | 654.6 (574.8) | 0.017 (0.017) |
| bf_sd_oracle_synenh48k | syn_bench_enh_48k | 128 | 4.1 (3.7) | -6.1 (-5.8) | 2.3 (2.0) | -1.4 (-1.9) | 1.3 (1.2) | 0.657 (0.659) | 2.0 (2.0) | 0.574 (0.460) | 2.6 (3.1) | 2.1 (2.1) | 6.5 (6.6) | 10.0 (10.0) | 110.4 (114.5) | 0.010 (0.011) |

### AEC

‡ = model weights not cleared for commercial use (research / evaluation only).

| run | manifest | n | erle_mean | near_si_sdr_mean | near_si_sdr_dt | erle_double_talk | conv_time_s | conv_time_proxy_s | reconv_time_s | dnsmos_ovrl_in | dnsmos_ovrl | alg_latency_ms | us_p99 | rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aec_cascade_pbfdaf_denseunet_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 15.1 (14.9) | – | – | – | – | 0.787 (0.000) | – | 2.3 (2.4) | 2.3 (2.4) | 24.0 (24.0) | 8241.7 (7939.0) | 0.983 (0.953) |
| aec_cascade_pbfdaf_dfn3rs_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 19.3 (20.8) | – | – | – | – | 0.487 (0.000) | – | 2.3 (2.4) | 2.5 (2.6) | 34.0 (34.0) | 1875.6 (1618.9) | 0.170 (0.152) |
| aec_cascade_pbfdaf_dtln128_aecc22_16k_aligned ‡ | aecc_test_icassp2022_16k | 32 | 30.1 (32.5) | – | – | – | – | 2.1 (1.4) | – | 2.3 (2.4) | 2.1 (1.9) | 24.0 (24.0) | 623.7 (570.1) | 0.070 (0.066) |
| aec_cascade_pbfdaf_dtln_aecc22_16k_aligned ‡ | aecc_test_icassp2022_16k | 32 | 29.0 (29.3) | – | – | – | – | 3.2 (2.2) | – | 2.3 (2.4) | 2.1 (1.9) | 24.0 (24.0) | 3619.2 (3043.7) | 0.407 (0.358) |
| aec_cascade_pbfdaf_hop8_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 5.3 (4.7) | – | – | – | – | 2.1 (1.8) | – | 2.3 (2.4) | 1.8 (1.5) | 0.000 (0.000) | 66.9 (67.0) | 0.008 (0.008) |
| aec_cascade_pbfdaf_msaec_aecc22_16k_aligned ‡ | aecc_test_icassp2022_16k | 32 | 31.2 (33.9) | – | – | – | – | 9.6 (9.9) | – | 2.3 (2.4) | 2.3 (2.1) | 10.0 (10.0) | 353.5 (377.5) | 0.031 (0.029) |
| aec_cascade_pbfdaf_pf_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 8.0 (6.7) | – | – | – | – | 2.4 (1.6) | – | 2.3 (2.4) | 1.9 (1.7) | 10.0 (10.0) | 80.0 (82.0) | 0.007 (0.008) |
| aec_cascade_pbfdaf_pf_dfn3rs_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 29.6 (28.4) | – | – | – | – | 0.631 (0.050) | – | 2.3 (2.4) | 2.3 (2.1) | 44.0 (44.0) | 1863.0 (1598.5) | 0.172 (0.154) |
| aec_dtln_aec_128_aecc22_16k_aligned ‡ | aecc_test_icassp2022_16k | 32 | 30.4 (31.0) | – | – | – | – | 2.1 (1.8) | – | 2.3 (2.4) | 2.1 (2.0) | 24.0 (24.0) | 574.7 (505.9) | 0.064 (0.059) |
| aec_dtln_aec_aecc22_16k_aligned ‡ | aecc_test_icassp2022_16k | 32 | 28.2 (27.1) | – | – | – | – | 2.5 (2.1) | – | 2.3 (2.4) | 2.1 (2.0) | 24.0 (24.0) | 3699.0 (3123.3) | 0.411 (0.360) |
| aec_dtln_aec_npu_aecc22_16k_aligned ‡ | aecc_test_icassp2022_16k | 32 | 25.0 (25.9) | – | – | – | – | 3.0 (3.1) | – | 2.3 (2.4) | 2.0 (1.7) | 24.0 (24.0) | 4890.0 (4755.0) | 0.545 (0.550) |
| aec_ms_aec_icassp2022_aecc22_16k_aligned ‡ | aecc_test_icassp2022_16k | 32 | 32.0 (30.3) | – | – | – | – | 7.3 (6.7) | – | 2.3 (2.4) | 2.3 (2.1) | 10.0 (10.0) | 390.2 (388.5) | 0.035 (0.038) |
| aec_ms_aec_icassp2022_npu_aecc22_16k_aligned ‡ | aecc_test_icassp2022_16k | 32 | 31.9 (29.5) | – | – | – | – | 7.4 (6.6) | – | 2.3 (2.4) | 2.3 (2.1) | 10.0 (10.0) | 977.7 (919.6) | 0.074 (0.074) |
| aec_nlms_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 6.4 (5.1) | – | – | – | – | 1.5 (1.2) | – | 2.3 (2.4) | 1.7 (1.4) | 0.000 (0.000) | 201.9 (204.7) | 0.019 (0.019) |
| aec_nlms_geigel_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 0.478 (0.144) | – | – | – | – | 0.263 (0.000) | – | 2.3 (2.4) | 2.2 (2.3) | 0.000 (0.000) | 203.9 (196.0) | 0.017 (0.018) |
| aec_pbfdaf_vss_1path_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 2.5 (3.7) | – | – | – | – | 1.8 (1.1) | – | 2.3 (2.4) | 1.9 (1.9) | 0.000 (0.000) | 60.0 (64.4) | 0.006 (0.006) |
| aec_pbfdaf_vss_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 4.7 (3.9) | – | – | – | – | 1.8 (1.1) | – | 2.3 (2.4) | 1.9 (1.7) | 0.000 (0.000) | 67.4 (71.8) | 0.006 (0.006) |
| aec_pbfdaf_vss_tuned_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 5.5 (5.4) | – | – | – | – | 2.2 (1.1) | – | 2.3 (2.4) | 1.8 (1.6) | 0.000 (0.000) | 34.8 (34.8) | 0.003 (0.003) |
| aec_speex_mdf_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 5.8 (6.6) | – | – | – | – | 2.0 (0.2) | – | 2.3 (2.4) | 1.9 (1.7) | 0.000 (0.000) | 20.9 (21.6) | 0.002 (0.002) |
| aec_speex_mdf_res_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 9.0 (9.5) | – | – | – | – | 1.9 (0.9) | – | 2.3 (2.4) | 2.1 (2.1) | 10.0 (10.0) | 39.8 (37.9) | 0.003 (0.003) |
| aec_speex_mdf_res_tuned_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 8.7 (9.2) | – | – | – | – | 1.7 (0.7) | – | 2.3 (2.4) | 2.2 (2.1) | 10.0 (10.0) | 39.8 (38.0) | 0.003 (0.003) |
| aec_webrtc_aec3_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 17.9 (15.2) | – | – | – | – | 2.3 (1.4) | – | 2.3 (2.4) | 1.9 (1.8) | 8.0 (8.0) | 155.4 (67.0) | 0.007 (0.005) |
| aec_cascade_pbfdaf_pf_smard16k | smard_uca_sub6_16k | 24 | 15.8 (15.1) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.6 (1.5) | 10.0 (10.0) | 429.1 (444.6) | 0.040 (0.041) |
| aec_dtln_aec_128_smard16k ‡ | smard_uca_sub6_16k | 24 | 31.2 (34.3) | – | – | – | – | 1.4 (0.2) | – | 2.6 (2.7) | 2.0 (2.1) | 24.0 (24.0) | 4734.9 (3569.9) | 0.519 (0.405) |
| aec_dtln_aec_smard16k ‡ | smard_uca_sub6_16k | 24 | 30.2 (31.9) | – | – | – | – | 0.075 (0.000) | – | 2.6 (2.7) | 2.1 (2.1) | 24.0 (24.0) | 22004.0 (16306.9) | 2.5 (1.9) |
| aec_ms_aec_icassp2022_smard16k ‡ | smard_uca_sub6_16k | 24 | 69.0 (69.2) | – | – | – | – | 0.025 (0.000) | – | 2.6 (2.7) | 2.1 (2.1) | 10.0 (10.0) | 4014.7 (3987.4) | 0.350 (0.348) |
| aec_nlms_geigel_smard16k | smard_uca_sub6_16k | 24 | 13.5 (12.8) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.7 (1.7) | 0.000 (0.000) | 1191.4 (1247.6) | 0.109 (0.109) |
| aec_nlms_smard16k | smard_uca_sub6_16k | 24 | 11.7 (12.4) | – | – | – | – | 0.008 (0.000) | – | 2.6 (2.7) | 1.6 (1.5) | 0.000 (0.000) | 1185.6 (1232.6) | 0.115 (0.116) |
| aec_pbfdaf_vss_1path_smard16k | smard_uca_sub6_16k | 24 | 8.9 (8.7) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.8 (1.6) | 0.000 (0.000) | 336.4 (365.6) | 0.031 (0.032) |
| aec_pbfdaf_vss_smard16k | smard_uca_sub6_16k | 24 | 9.9 (9.8) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.7 (1.7) | 0.000 (0.000) | 379.5 (413.2) | 0.035 (0.038) |
| aec_speex_mdf_res_smard16k | smard_uca_sub6_16k | 24 | 12.7 (13.2) | – | – | – | – | 3.3 (3.3) | – | 2.6 (2.7) | 1.9 (1.9) | 10.0 (10.0) | 299.6 (288.0) | 0.018 (0.018) |
| aec_speex_mdf_smard16k | smard_uca_sub6_16k | 24 | 11.2 (11.2) | – | – | – | – | 1.7 (1.6) | – | 2.6 (2.7) | 2.0 (2.0) | 0.000 (0.000) | 111.3 (118.1) | 0.010 (0.010) |
| aec_webrtc_aec3_smard16k | smard_uca_sub6_16k | 24 | 32.6 (29.7) | – | – | – | – | 0.442 (0.350) | – | 2.6 (2.7) | 2.2 (2.2) | 8.0 (8.0) | 148.6 (160.1) | 0.011 (0.012) |
| aec_cascade_pbfdaf_denseunet_smard16k_mic0 | smard_uca_sub6_16k_mic0 | 24 | 12.4 (11.8) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.9 (1.9) | 24.0 (24.0) | 8247.1 (7351.5) | 0.981 (0.863) |
| aec_cascade_pbfdaf_dfn3rs_smard16k_mic0 | smard_uca_sub6_16k_mic0 | 24 | 17.6 (17.8) | – | – | – | – | 0.304 (0.000) | – | 2.6 (2.7) | 2.1 (2.1) | 34.0 (34.0) | 1835.5 (1330.7) | 0.162 (0.125) |
| aec_cascade_pbfdaf_dtln128_smard16k_mic0 ‡ | smard_uca_sub6_16k_mic0 | 24 | 26.2 (27.5) | – | – | – | – | 2.0 (1.9) | – | 2.6 (2.7) | 1.9 (1.9) | 24.0 (24.0) | 608.2 (443.4) | 0.066 (0.049) |
| aec_cascade_pbfdaf_dtln_smard16k_mic0 ‡ | smard_uca_sub6_16k_mic0 | 24 | 27.6 (29.3) | – | – | – | – | 1.2 (0.4) | – | 2.6 (2.7) | 2.0 (2.0) | 24.0 (24.0) | 3694.7 (3247.1) | 0.397 (0.303) |
| aec_cascade_pbfdaf_hop8_smard16k_mic0 | smard_uca_sub6_16k_mic0 | 24 | 10.2 (10.4) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.7 (1.8) | 0.000 (0.000) | 65.8 (65.8) | 0.008 (0.008) |
| aec_cascade_pbfdaf_msaec_smard16k_mic0 ‡ | smard_uca_sub6_16k_mic0 | 24 | 58.6 (62.0) | – | – | – | – | 0.025 (0.000) | – | 2.6 (2.7) | 2.1 (2.1) | 10.0 (10.0) | 327.7 (223.5) | 0.029 (0.021) |
| aec_cascade_pbfdaf_pf_dfn3rs_smard16k_mic0 | smard_uca_sub6_16k_mic0 | 24 | 30.6 (29.1) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 2.0 (2.0) | 44.0 (44.0) | 1844.2 (1339.3) | 0.163 (0.125) |
| aec_cascade_pbfdaf_pf_smard16k_mic0 | smard_uca_sub6_16k_mic0 | 24 | 15.8 (14.9) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.6 (1.5) | 10.0 (10.0) | 76.4 (76.8) | 0.007 (0.007) |
| aec_dtln_aec_128_smard16k_mic0 ‡ | smard_uca_sub6_16k_mic0 | 24 | 31.2 (34.3) | – | – | – | – | 1.6 (0.2) | – | 2.6 (2.7) | 2.0 (2.1) | 24.0 (24.0) | 571.9 (466.4) | 0.059 (0.045) |
| aec_dtln_aec_npu_smard16k_mic0 ‡ | smard_uca_sub6_16k_mic0 | 24 | 19.9 (21.0) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.8 (1.9) | 24.0 (24.0) | 5418.2 (4993.8) | 0.497 (0.539) |
| aec_dtln_aec_smard16k_mic0 ‡ | smard_uca_sub6_16k_mic0 | 24 | 30.2 (31.6) | – | – | – | – | 0.075 (0.000) | – | 2.6 (2.7) | 2.1 (2.1) | 24.0 (24.0) | 4554.0 (5193.0) | 0.424 (0.351) |
| aec_ms_aec_icassp2022_npu_smard16k_mic0 ‡ | smard_uca_sub6_16k_mic0 | 24 | 69.1 (70.1) | – | – | – | – | 0.029 (0.000) | – | 2.6 (2.7) | 2.1 (2.1) | 10.0 (10.0) | 1002.4 (907.8) | 0.069 (0.070) |
| aec_ms_aec_icassp2022_smard16k_mic0 ‡ | smard_uca_sub6_16k_mic0 | 24 | 68.8 (70.3) | – | – | – | – | 0.029 (0.000) | – | 2.6 (2.7) | 2.1 (2.1) | 10.0 (10.0) | 405.9 (448.8) | 0.033 (0.039) |
| aec_nlms_geigel_smard16k_mic0 | smard_uca_sub6_16k_mic0 | 24 | 13.6 (12.9) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.7 (1.7) | 0.000 (0.000) | 203.4 (210.3) | 0.018 (0.018) |
| aec_nlms_smard16k_mic0 | smard_uca_sub6_16k_mic0 | 24 | 12.1 (12.4) | – | – | – | – | 0.004 (0.000) | – | 2.6 (2.7) | 1.6 (1.5) | 0.000 (0.000) | 201.7 (202.3) | 0.019 (0.019) |
| aec_pbfdaf_vss_smard16k_mic0 | smard_uca_sub6_16k_mic0 | 24 | 10.0 (9.8) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.7 (1.7) | 0.000 (0.000) | 68.2 (71.1) | 0.006 (0.006) |
| aec_pbfdaf_vss_tuned_smard16k_mic0 | smard_uca_sub6_16k_mic0 | 24 | 10.7 (10.7) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.7 (1.8) | 0.000 (0.000) | 34.4 (34.4) | 0.003 (0.003) |
| aec_speex_mdf_res_smard16k_mic0 | smard_uca_sub6_16k_mic0 | 24 | 12.7 (13.2) | – | – | – | – | 3.3 (3.3) | – | 2.6 (2.7) | 1.9 (1.9) | 10.0 (10.0) | 48.6 (49.0) | 0.003 (0.003) |
| aec_speex_mdf_res_tuned_smard16k_mic0 | smard_uca_sub6_16k_mic0 | 24 | 12.7 (13.2) | – | – | – | – | 2.6 (3.2) | – | 2.6 (2.7) | 1.9 (1.8) | 10.0 (10.0) | 47.7 (48.5) | 0.003 (0.003) |
| aec_speex_mdf_smard16k_mic0 | smard_uca_sub6_16k_mic0 | 24 | 11.0 (11.0) | – | – | – | – | 1.8 (1.7) | – | 2.6 (2.7) | 2.1 (2.1) | 0.000 (0.000) | 27.2 (22.8) | 0.002 (0.002) |
| aec_webrtc_aec3_smard16k_mic0 | smard_uca_sub6_16k_mic0 | 24 | 31.7 (29.1) | – | – | – | – | 0.483 (0.400) | – | 2.6 (2.7) | 2.1 (2.2) | 8.0 (8.0) | 57.7 (62.7) | 0.004 (0.004) |
| aec_pbfdaf_vss_smard48k | smard_uca_sub6_48k | 24 | 10.0 (9.9) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.7 (1.7) | 0.000 (0.000) | 1911.3 (1766.5) | 0.120 (0.120) |
| aec_speex_mdf_res_smard48k | smard_uca_sub6_48k | 24 | 12.1 (12.3) | – | – | – | – | 2.9 (3.3) | – | 2.6 (2.7) | 1.9 (1.9) | 10.0 (10.0) | 994.8 (1003.6) | 0.053 (0.054) |
| aec_speex_mdf_smard48k | smard_uca_sub6_48k | 24 | 10.7 (11.0) | – | – | – | – | 2.0 (2.2) | – | 2.6 (2.7) | 2.1 (2.1) | 0.000 (0.000) | 368.8 (398.2) | 0.033 (0.035) |
| aec_webrtc_aec3_smard48k | smard_uca_sub6_48k | 24 | 32.4 (30.1) | – | – | – | – | 0.279 (0.100) | – | 2.6 (2.7) | 2.2 (2.2) | 9.0 (9.0) | 188.4 (208.0) | 0.014 (0.016) |
| aec_cascade_pbfdaf_dfn3_smard48k_mic0 | smard_uca_sub6_48k_mic0 | 24 | 15.3 (15.8) | – | – | – | – | 0.142 (0.000) | – | 2.6 (2.7) | 2.1 (2.2) | 30.0 (30.0) | 2209.5 (2337.9) | 0.180 (0.167) |
| aec_cascade_pbfdaf_pf_dfn3_smard48k_mic0 | smard_uca_sub6_48k_mic0 | 24 | 26.6 (25.9) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 2.0 (2.0) | 40.0 (40.0) | 5063.8 (2169.0) | 0.206 (0.198) |
| aec_cascade_pbfdaf_pf_smard48k_mic0 | smard_uca_sub6_48k_mic0 | 24 | 15.8 (15.0) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.6 (1.6) | 10.0 (10.0) | 253.4 (257.7) | 0.024 (0.025) |
| aec_nlms_geigel_smard48k_mic0 | smard_uca_sub6_48k_mic0 | 24 | 15.9 (15.4) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.7 (1.7) | 0.000 (0.000) | 1807.5 (1868.1) | 0.167 (0.168) |
| aec_nlms_smard48k_mic0 | smard_uca_sub6_48k_mic0 | 24 | 14.4 (14.0) | – | – | – | – | 0.008 (0.000) | – | 2.6 (2.7) | 1.6 (1.7) | 0.000 (0.000) | 1807.2 (1848.5) | 0.176 (0.177) |
| aec_pbfdaf_vss_smard48k_mic0 | smard_uca_sub6_48k_mic0 | 24 | 10.0 (9.8) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.7 (1.7) | 0.000 (0.000) | 230.8 (252.4) | 0.021 (0.023) |
| aec_speex_mdf_res_smard48k_mic0 | smard_uca_sub6_48k_mic0 | 24 | 12.1 (12.4) | – | – | – | – | 2.8 (3.3) | – | 2.6 (2.7) | 1.9 (1.9) | 10.0 (10.0) | 163.2 (164.8) | 0.009 (0.009) |
| aec_speex_mdf_res_tuned_smard48k_mic0 | smard_uca_sub6_48k_mic0 | 24 | 12.1 (12.3) | – | – | – | – | 2.5 (3.2) | – | 2.6 (2.7) | 1.9 (1.9) | 10.0 (10.0) | 163.6 (164.4) | 0.009 (0.009) |
| aec_speex_mdf_smard48k_mic0 | smard_uca_sub6_48k_mic0 | 24 | 10.6 (10.8) | – | – | – | – | 2.3 (2.9) | – | 2.6 (2.7) | 2.2 (2.1) | 0.000 (0.000) | 108.8 (107.8) | 0.008 (0.007) |
| aec_webrtc_aec3_smard48k_mic0 | smard_uca_sub6_48k_mic0 | 24 | 31.6 (29.4) | – | – | – | – | 0.300 (0.100) | – | 2.6 (2.7) | 2.2 (2.2) | 9.0 (9.0) | 68.8 (73.6) | 0.005 (0.005) |
| aec_cascade_pbfdaf_pf_synaec16k | syn_bench_aec_16k | 32 | 21.0 (21.8) | 13.2 (13.2) | 12.7 (12.9) | – | – | 0.338 (0.250) | – | 2.8 (2.9) | 1.8 (1.6) | 10.0 (10.0) | 434.5 (457.3) | 0.041 (0.041) |
| aec_dtln_aec_128_synaec16k ‡ | syn_bench_aec_16k | 32 | 18.8 (19.2) | 7.5 (7.7) | 7.0 (7.2) | – | – | 0.181 (0.000) | – | 2.8 (2.9) | 1.8 (1.8) | 24.0 (24.0) | 4873.9 (4218.1) | 0.566 (0.496) |
| aec_dtln_aec_synaec16k ‡ | syn_bench_aec_16k | 32 | 22.8 (24.3) | 10.3 (10.7) | 9.8 (10.4) | – | – | 0.656 (0.100) | – | 2.8 (2.9) | 1.9 (1.8) | 24.0 (24.0) | 59312.7 (54858.3) | 3.5 (3.1) |
| aec_ms_aec_icassp2022_synaec16k ‡ | syn_bench_aec_16k | 32 | 34.3 (34.7) | 8.6 (8.7) | 8.1 (8.4) | – | – | 3.2 (3.1) | – | 2.8 (2.9) | 2.0 (2.0) | 10.0 (10.0) | 4092.4 (4141.3) | 0.366 (0.353) |
| aec_nlms_geigel_synaec16k | syn_bench_aec_16k | 32 | 14.5 (14.3) | 3.9 (3.4) | 3.3 (3.0) | 3.5 (4.2) | 1.5 (1.3) | 1.5 (1.3) | 0.412 (0.000) | 2.8 (2.9) | 1.9 (1.9) | 0.000 (0.000) | 1178.1 (1176.7) | 0.110 (0.107) |
| aec_nlms_synaec16k | syn_bench_aec_16k | 32 | 13.7 (14.8) | -2.0 (-2.3) | -3.1 (-3.0) | 0.712 (-0.595) | 1.7 (1.6) | 1.7 (1.4) | 0.400 (0.000) | 2.8 (2.9) | 1.5 (1.2) | 0.000 (0.000) | 1185.8 (1203.9) | 0.115 (0.115) |
| aec_pbfdaf_vss_1path_synaec16k | syn_bench_aec_16k | 32 | 13.5 (14.0) | 14.2 (14.3) | 13.8 (14.2) | 13.8 (14.7) | 2.6 (2.7) | 1.8 (1.6) | 1.3 (1.4) | 2.8 (2.9) | 1.7 (1.6) | 0.000 (0.000) | 337.7 (365.2) | 0.031 (0.032) |
| aec_pbfdaf_vss_synaec16k | syn_bench_aec_16k | 32 | 14.7 (15.2) | 14.6 (14.6) | 14.2 (14.4) | 14.3 (15.3) | 2.5 (2.7) | 1.6 (1.5) | 1.3 (1.4) | 2.8 (2.9) | 1.7 (1.5) | 0.000 (0.000) | 561.2 (411.8) | 0.036 (0.035) |
| aec_speex_mdf_res_synaec16k | syn_bench_aec_16k | 32 | 19.5 (18.7) | 9.3 (9.9) | 9.2 (10.0) | – | – | 1.7 (1.3) | – | 2.8 (2.9) | 2.0 (2.0) | 10.0 (10.0) | 220.2 (215.2) | 0.016 (0.015) |
| aec_speex_mdf_synaec16k | syn_bench_aec_16k | 32 | 15.5 (15.6) | 9.5 (10.4) | 9.4 (10.4) | – | – | 1.7 (1.3) | – | 2.8 (2.9) | 1.7 (1.5) | 0.000 (0.000) | 105.6 (104.5) | 0.009 (0.009) |
| aec_webrtc_aec3_synaec16k | syn_bench_aec_16k | 32 | 28.8 (28.5) | 2.3 (2.6) | 1.7 (2.5) | – | – | 0.244 (0.150) | – | 2.8 (2.9) | 1.8 (1.9) | 8.0 (8.0) | 238.5 (171.2) | 0.013 (0.013) |
| aec_cascade_pbfdaf_denseunet_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 18.6 (18.2) | 9.7 (9.9) | 9.4 (9.5) | – | – | 3.3 (3.7) | – | 2.8 (2.9) | 2.3 (2.2) | 24.0 (24.0) | 9500.3 (9800.6) | 1.0 (1.1) |
| aec_cascade_pbfdaf_dfn3rs_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 23.5 (22.6) | 8.8 (8.7) | 8.6 (8.5) | – | – | 2.1 (2.0) | – | 2.8 (2.9) | 2.4 (2.4) | 34.0 (34.0) | 1849.6 (1603.5) | 0.174 (0.153) |
| aec_cascade_pbfdaf_dtln128_synaec16k_mic0 ‡ | syn_bench_aec_16k_mic0 | 32 | 28.8 (28.8) | 10.8 (10.4) | 10.4 (9.7) | – | – | 1.7 (1.2) | – | 2.8 (2.9) | 1.9 (1.7) | 24.0 (24.0) | 621.2 (570.5) | 0.072 (0.067) |
| aec_cascade_pbfdaf_dtln_synaec16k_mic0 ‡ | syn_bench_aec_16k_mic0 | 32 | 31.2 (32.6) | 13.3 (13.6) | 13.0 (13.5) | – | – | 1.0 (0.0) | – | 2.8 (2.9) | 2.0 (1.7) | 24.0 (24.0) | 3597.2 (2993.8) | 0.420 (0.359) |
| aec_cascade_pbfdaf_hop8_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 15.7 (16.1) | 13.8 (14.4) | 13.4 (14.3) | 15.5 (16.4) | 2.4 (2.6) | 1.8 (1.4) | 1.3 (1.4) | 2.8 (2.9) | 1.6 (1.4) | 0.000 (0.000) | 66.2 (67.4) | 0.008 (0.008) |
| aec_cascade_pbfdaf_msaec_synaec16k_mic0 ‡ | syn_bench_aec_16k_mic0 | 32 | 38.7 (37.8) | 11.6 (11.5) | 11.3 (11.5) | – | – | 3.3 (3.3) | – | 2.8 (2.9) | 2.2 (2.1) | 10.0 (10.0) | 363.2 (372.7) | 0.031 (0.029) |
| aec_cascade_pbfdaf_pf_dfn3rs_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 47.6 (47.5) | 5.7 (6.2) | 5.3 (6.2) | – | – | 0.238 (0.150) | – | 2.8 (2.9) | 2.2 (2.1) | 44.0 (44.0) | 1860.5 (1594.8) | 0.175 (0.153) |
| aec_cascade_pbfdaf_pf_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 22.2 (22.3) | 12.7 (12.7) | 12.2 (12.6) | – | – | 0.375 (0.300) | – | 2.8 (2.9) | 1.8 (1.6) | 10.0 (10.0) | 76.9 (77.7) | 0.007 (0.007) |
| aec_cascade_pbfdaf_pfdef_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 19.8 (19.8) | 14.2 (14.2) | 13.7 (14.1) | – | – | 1.0 (0.6) | – | 2.8 (2.9) | 1.7 (1.6) | 10.0 (10.0) | 77.5 (78.1) | 0.007 (0.007) |
| aec_dtln_aec_128_synaec16k_mic0 ‡ | syn_bench_aec_16k_mic0 | 32 | 18.5 (18.3) | 6.4 (6.3) | 5.8 (5.7) | – | – | 0.288 (0.000) | – | 2.8 (2.9) | 1.8 (1.8) | 24.0 (24.0) | 591.6 (530.2) | 0.066 (0.060) |
| aec_dtln_aec_npu_synaec16k_mic0 ‡ | syn_bench_aec_16k_mic0 | 32 | 20.5 (21.1) | 9.2 (9.7) | 8.7 (9.4) | – | – | 0.544 (0.250) | – | 2.8 (2.9) | 1.9 (1.9) | 24.0 (24.0) | 5535.5 (5389.5) | 0.547 (0.550) |
| aec_dtln_aec_synaec16k_mic0 ‡ | syn_bench_aec_16k_mic0 | 32 | 22.5 (24.2) | 9.2 (9.8) | 8.6 (9.5) | – | – | 0.706 (0.100) | – | 2.8 (2.9) | 1.9 (1.8) | 24.0 (24.0) | 11614.0 (10999.2) | 0.559 (0.503) |
| aec_ms_aec_icassp2022_npu_synaec16k_mic0 ‡ | syn_bench_aec_16k_mic0 | 32 | 36.2 (35.3) | 7.7 (7.7) | 7.2 (7.6) | – | – | 3.2 (3.1) | – | 2.8 (2.9) | 2.0 (2.0) | 10.0 (10.0) | 1009.0 (902.4) | 0.074 (0.073) |
| aec_ms_aec_icassp2022_synaec16k_mic0 ‡ | syn_bench_aec_16k_mic0 | 32 | 36.2 (35.5) | 7.7 (7.7) | 7.2 (7.6) | – | – | 3.1 (3.1) | – | 2.8 (2.9) | 2.0 (2.0) | 10.0 (10.0) | 383.0 (418.4) | 0.034 (0.036) |
| aec_nlms_geigel_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 9.2 (8.9) | 2.6 (1.9) | 2.1 (1.0) | 4.1 (5.0) | 2.1 (2.0) | 1.9 (1.8) | 0.350 (0.100) | 2.8 (2.9) | 1.9 (1.9) | 0.000 (0.000) | 212.5 (212.6) | 0.018 (0.018) |
| aec_nlms_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 14.8 (16.4) | -2.1 (-2.4) | -3.2 (-3.1) | 2.7 (1.3) | 1.8 (1.6) | 1.7 (1.4) | 0.400 (0.000) | 2.8 (2.9) | 1.5 (1.2) | 0.000 (0.000) | 201.1 (202.6) | 0.019 (0.019) |
| aec_pbfdaf_vss_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 15.6 (16.4) | 13.9 (13.9) | 13.5 (13.8) | 15.6 (16.7) | 2.5 (2.7) | 1.9 (1.6) | 1.3 (1.4) | 2.8 (2.9) | 1.7 (1.5) | 0.000 (0.000) | 69.3 (73.7) | 0.006 (0.006) |
| aec_pbfdaf_vss_tuned_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 16.7 (17.6) | 13.9 (14.3) | 13.5 (14.1) | 15.5 (16.7) | 2.3 (2.4) | 1.7 (1.5) | 0.913 (0.600) | 2.8 (2.9) | 1.7 (1.5) | 0.000 (0.000) | 34.2 (34.4) | 0.003 (0.003) |
| aec_speex_mdf_res_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 20.0 (18.9) | 9.0 (9.8) | 9.0 (9.8) | – | – | 2.1 (1.5) | – | 2.8 (2.9) | 2.0 (2.0) | 10.0 (10.0) | 36.9 (37.1) | 0.003 (0.003) |
| aec_speex_mdf_res_tuned_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 20.3 (18.9) | 9.2 (9.9) | 9.1 (9.9) | – | – | 2.0 (1.6) | – | 2.8 (2.9) | 2.1 (2.0) | 10.0 (10.0) | 36.9 (36.9) | 0.003 (0.003) |
| aec_speex_mdf_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 16.5 (16.8) | 9.0 (9.7) | 8.9 (9.7) | – | – | 2.0 (1.8) | – | 2.8 (2.9) | 1.7 (1.5) | 0.000 (0.000) | 32.4 (29.8) | 0.002 (0.002) |
| aec_webrtc_aec3_synaec16k_mic0 | syn_bench_aec_16k_mic0 | 32 | 29.5 (29.2) | 2.5 (3.1) | 2.0 (2.8) | – | – | 0.275 (0.150) | – | 2.8 (2.9) | 1.9 (1.9) | 8.0 (8.0) | 61.5 (65.8) | 0.004 (0.004) |
| aec_pbfdaf_vss_synaec48k | syn_bench_aec_48k | 32 | 16.2 (16.2) | 15.0 (13.8) | 14.6 (13.0) | 14.5 (15.9) | 2.5 (2.5) | 1.9 (1.6) | 1.3 (0.9) | 2.8 (2.9) | 1.5 (1.4) | 0.000 (0.000) | 1283.6 (1391.3) | 0.119 (0.126) |
| aec_speex_mdf_res_synaec48k | syn_bench_aec_48k | 32 | 19.5 (18.1) | 8.0 (8.6) | 8.0 (8.9) | – | – | 2.2 (2.1) | – | 2.8 (2.9) | 2.2 (2.3) | 10.0 (10.0) | 862.3 (864.4) | 0.052 (0.050) |
| aec_speex_mdf_synaec48k | syn_bench_aec_48k | 32 | 16.2 (16.0) | 8.1 (8.8) | 8.1 (8.9) | – | – | 2.1 (2.2) | – | 2.8 (2.9) | 1.8 (1.8) | 0.000 (0.000) | 354.2 (357.6) | 0.032 (0.031) |
| aec_webrtc_aec3_synaec48k | syn_bench_aec_48k | 32 | 29.4 (28.7) | 3.0 (3.7) | 2.5 (3.2) | – | – | 0.263 (0.200) | – | 2.8 (2.9) | 1.8 (1.8) | 9.0 (9.0) | 268.7 (216.4) | 0.016 (0.015) |
| aec_cascade_pbfdaf_dfn3_synaec48k_mic0 | syn_bench_aec_48k_mic0 | 32 | 27.4 (25.3) | 8.8 (8.4) | 8.6 (8.1) | – | – | 2.4 (1.4) | – | 2.8 (2.9) | 2.4 (2.4) | 30.0 (30.0) | 1899.5 (1674.4) | 0.180 (0.160) |
| aec_cascade_pbfdaf_pf_dfn3_synaec48k_mic0 | syn_bench_aec_48k_mic0 | 32 | 50.4 (51.3) | 5.8 (7.1) | 5.4 (6.9) | – | – | 0.550 (0.100) | – | 2.8 (2.9) | 2.3 (2.2) | 40.0 (40.0) | 1964.7 (1718.5) | 0.188 (0.166) |
| aec_cascade_pbfdaf_pf_synaec48k_mic0 | syn_bench_aec_48k_mic0 | 32 | 23.6 (24.2) | 12.9 (12.9) | 12.4 (12.5) | – | – | 0.575 (0.400) | – | 2.8 (2.9) | 1.8 (1.7) | 10.0 (10.0) | 257.3 (272.8) | 0.025 (0.025) |
| aec_nlms_geigel_synaec48k_mic0 | syn_bench_aec_48k_mic0 | 32 | 7.0 (6.7) | -0.9 (-1.8) | -1.6 (-1.9) | 0.874 (0.425) | 1.2 (1.0) | 1.2 (1.1) | 0.238 (0.000) | 2.8 (2.9) | 1.8 (1.8) | 0.000 (0.000) | 1809.5 (1798.3) | 0.163 (0.160) |
| aec_nlms_synaec48k_mic0 | syn_bench_aec_48k_mic0 | 32 | 17.4 (18.4) | -5.3 (-5.4) | -7.4 (-8.0) | 2.0 (0.5) | 1.6 (0.9) | 1.5 (1.0) | 0.237 (0.000) | 2.8 (2.9) | 1.4 (1.3) | 0.000 (0.000) | 1799.0 (1788.6) | 0.176 (0.176) |
| aec_pbfdaf_vss_synaec48k_mic0 | syn_bench_aec_48k_mic0 | 32 | 17.2 (17.4) | 14.4 (13.8) | 14.0 (12.8) | 16.1 (17.8) | 2.6 (2.8) | 2.0 (1.8) | 1.5 (1.0) | 2.8 (2.9) | 1.5 (1.4) | 0.000 (0.000) | 234.6 (251.6) | 0.021 (0.021) |
| aec_speex_mdf_res_synaec48k_mic0 | syn_bench_aec_48k_mic0 | 32 | 19.9 (18.6) | 7.7 (8.3) | 7.7 (8.5) | – | – | 2.3 (2.5) | – | 2.8 (2.9) | 2.2 (2.3) | 10.0 (10.0) | 138.5 (138.2) | 0.008 (0.008) |
| aec_speex_mdf_res_tuned_synaec48k_mic0 | syn_bench_aec_48k_mic0 | 32 | 20.2 (18.6) | 7.8 (8.4) | 7.8 (8.7) | – | – | 2.4 (2.4) | – | 2.8 (2.9) | 2.3 (2.3) | 10.0 (10.0) | 139.6 (138.1) | 0.008 (0.008) |
| aec_speex_mdf_synaec48k_mic0 | syn_bench_aec_48k_mic0 | 32 | 16.8 (16.7) | 7.8 (8.3) | 7.8 (8.4) | – | – | 2.3 (2.6) | – | 2.8 (2.9) | 1.8 (1.9) | 0.000 (0.000) | 66.7 (68.9) | 0.006 (0.006) |
| aec_webrtc_aec3_synaec48k_mic0 | syn_bench_aec_48k_mic0 | 32 | 30.5 (30.0) | 3.1 (3.9) | 2.5 (3.5) | – | – | 0.256 (0.250) | – | 2.8 (2.9) | 1.8 (1.8) | 9.0 (9.0) | 71.0 (76.7) | 0.005 (0.005) |

### PIPELINE

‡ = model weights not cleared for commercial use (research / evaluation only).

| run | manifest | n | erle_mean | near_si_sdr_mean | near_si_sdr_dt | dnsmos_ovrl_in | dnsmos_ovrl | dnsmos_bak | alg_latency_ms | us_p99 | rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pipeB_lin_mvdr_dtln_nons_synaec16k ‡ | syn_bench_aec_16k | 32 | 38.0 (37.6) | 2.4 (2.0) | 2.1 (1.9) | 2.8 (2.9) | 2.3 (2.1) | 3.8 (3.9) | 32.0 (32.0) | 3898.2 (3439.4) | 0.455 (0.395) |
| pipeB_lin_mvdrrtf_dtln_gtcrn_synaec16k ‡ | syn_bench_aec_16k | 32 | 33.0 (33.1) | 4.4 (4.3) | 4.3 (4.3) | 2.8 (2.9) | 2.2 (2.1) | 4.0 (4.0) | 56.0 (56.0) | 5002.5 (4302.1) | 0.510 (0.462) |
| pipeB_lin_mvdrrtf_dtln_nons_synaec16k ‡ | syn_bench_aec_16k | 32 | 30.9 (31.3) | 4.6 (4.7) | 4.5 (4.3) | 2.8 (2.9) | 2.1 (2.0) | 3.7 (3.8) | 32.0 (32.0) | 3975.6 (3461.2) | 0.463 (0.404) |
| pipe_lin_mvdr_denseunet_ll_synaec16k | syn_bench_aec_16k | 32 | 28.7 (30.6) | 2.2 (2.1) | 2.0 (2.0) | 2.8 (2.9) | 2.3 (2.0) | 3.7 (3.8) | 40.0 (40.0) | 16672.7 (16106.4) | 1.0 (1.0) |
| pipe_lin_mvdr_nons_synaec16k | syn_bench_aec_16k | 32 | 22.0 (23.3) | 2.1 (1.6) | 1.9 (1.6) | 2.8 (2.9) | 1.8 (1.5) | 2.6 (2.6) | 10.0 (10.0) | 463.1 (462.3) | 0.039 (0.039) |
| pipe_lin_mvdr_omlsa_synaec16k | syn_bench_aec_16k | 32 | 24.2 (25.1) | 2.1 (1.7) | 1.9 (1.6) | 2.8 (2.9) | 2.1 (1.9) | 3.3 (3.4) | 20.0 (20.0) | 526.5 (515.7) | 0.044 (0.043) |
| pipe_lin_none_dfn3rs_synaec16k | syn_bench_aec_16k | 32 | 23.5 (22.6) | 8.8 (8.7) | 8.6 (8.5) | 2.8 (2.9) | 2.4 (2.4) | 3.9 (3.9) | 34.0 (34.0) | 2208.6 (1992.5) | 0.202 (0.186) |
| pipe_pf_none_dfn3rs_synaec16k | syn_bench_aec_16k | 32 | 47.6 (47.5) | 5.7 (6.2) | 5.3 (6.2) | 2.8 (2.9) | 2.2 (2.1) | 3.9 (4.0) | 44.0 (44.0) | 2275.0 (2017.5) | 0.207 (0.189) |
| pipe_pf_none_nons_synaec16k | syn_bench_aec_16k | 32 | 22.2 (22.3) | 12.7 (12.7) | 12.2 (12.6) | 2.8 (2.9) | 1.8 (1.6) | 2.9 (3.1) | 10.0 (10.0) | 430.7 (428.5) | 0.041 (0.041) |
| pipe_res_mvdr_gtcrn_oracle_synaec16k ‡ | syn_bench_aec_16k | 32 | 40.0 (40.6) | 4.5 (4.7) | 4.4 (4.6) | 2.8 (2.9) | 2.3 (2.1) | 4.0 (4.0) | 56.0 (56.0) | 22558.6 (19068.8) | 2.7 (2.3) |
| pipe_res_mvdr_gtcrn_synaec16k ‡ | syn_bench_aec_16k | 32 | 38.5 (39.5) | 3.6 (3.8) | 3.3 (3.5) | 2.8 (2.9) | 2.3 (2.0) | 3.9 (4.0) | 56.0 (56.0) | 22595.1 (19189.8) | 2.7 (2.3) |
| pipe_res_mvdr_nons_synaec16k ‡ | syn_bench_aec_16k | 32 | 35.5 (35.4) | 3.7 (4.0) | 3.4 (3.7) | 2.8 (2.9) | 2.1 (1.9) | 3.7 (3.8) | 32.0 (32.0) | 21908.8 (18415.5) | 2.6 (2.2) |
| pipe_res_mvdr_omlsa_oracle_synaec16k ‡ | syn_bench_aec_16k | 32 | 36.8 (37.3) | 4.6 (4.7) | 4.4 (4.5) | 2.8 (2.9) | 2.2 (1.9) | 3.8 (3.9) | 40.0 (40.0) | 21849.6 (18385.3) | 2.6 (2.2) |
| pipe_res_mvdr_omlsa_synaec16k ‡ | syn_bench_aec_16k | 32 | 35.7 (36.0) | 3.7 (4.0) | 3.4 (3.7) | 2.8 (2.9) | 2.2 (1.9) | 3.8 (3.8) | 40.0 (40.0) | 21967.5 (18442.6) | 2.6 (2.2) |
| pipe_res_mvdrrtf_gtcrn_synaec16k ‡ | syn_bench_aec_16k | 32 | 36.0 (36.4) | 4.9 (5.0) | 4.8 (4.9) | 2.8 (2.9) | 2.2 (2.0) | 3.9 (3.9) | 56.0 (56.0) | 22698.2 (19298.0) | 2.7 (2.3) |
| pipe_res_mvdrrtf_nons_synaec16k ‡ | syn_bench_aec_16k | 32 | 33.3 (34.8) | 5.1 (5.6) | 5.0 (5.5) | 2.8 (2.9) | 2.1 (1.8) | 3.7 (3.8) | 32.0 (32.0) | 21992.2 (18575.7) | 2.6 (2.3) |
| pipe_res_none_gtcrn_synaec16k ‡ | syn_bench_aec_16k | 32 | 33.5 (34.4) | 12.1 (12.7) | 11.8 (12.5) | 2.8 (2.9) | 2.2 (2.1) | 3.9 (3.9) | 48.0 (48.0) | 22509.1 (19005.3) | 2.7 (2.3) |
| pipe_res_none_nons_synaec16k ‡ | syn_bench_aec_16k | 32 | 31.2 (32.6) | 13.3 (13.6) | 13.0 (13.5) | 2.8 (2.9) | 2.0 (1.7) | 3.6 (3.7) | 24.0 (24.0) | 21918.8 (18549.4) | 2.6 (2.2) |
| pipe_lin_mvdr_dfn3_synaec48k | syn_bench_aec_48k | 32 | 36.8 (35.5) | 2.5 (1.9) | 2.3 (1.4) | 2.8 (2.9) | 2.4 (2.2) | 3.9 (3.9) | 40.0 (40.0) | 3335.5 (3124.3) | 0.294 (0.279) |
| pipe_lin_mvdr_nons_synaec48k | syn_bench_aec_48k | 32 | 22.8 (22.4) | 2.6 (1.9) | 2.3 (1.5) | 2.8 (2.9) | 1.7 (1.4) | 2.5 (2.5) | 10.0 (10.0) | 1600.2 (1594.0) | 0.132 (0.132) |
| pipe_lin_mvdr_omlsa_synaec48k | syn_bench_aec_48k | 32 | 25.1 (25.5) | 2.6 (1.9) | 2.3 (1.6) | 2.8 (2.9) | 2.0 (1.9) | 3.2 (3.4) | 20.0 (20.0) | 1676.9 (1643.9) | 0.141 (0.140) |
| pipe_lin_none_dfn3_synaec48k | syn_bench_aec_48k | 32 | 27.4 (25.3) | 8.8 (8.4) | 8.6 (8.1) | 2.8 (2.9) | 2.4 (2.4) | 3.9 (3.9) | 30.0 (30.0) | 2913.9 (2738.2) | 0.271 (0.261) |
| pipeB_lin_mpdr_dtln_nons_lockn_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 17.8 (17.1) | -0.006 (0.951) | 0.024 (0.977) | 2.1 (2.4) | 2.3 (2.3) | 3.5 (3.6) | 32.0 (32.0) | 3906.9 (3445.8) | 0.458 (0.396) |
| pipeB_lin_mpdr_dtln_nons_lockn_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 16.6 (14.6) | 0.377 (0.307) | 0.294 (0.504) | 1.9 (2.1) | 2.1 (2.1) | 3.2 (3.4) | 32.0 (32.0) | 3903.4 (3459.9) | 0.456 (0.404) |
| pipeB_lin_mpdr_dtln_nons_lockq_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 18.5 (18.3) | 1.7 (2.0) | 1.7 (2.2) | 2.1 (2.4) | 2.3 (2.3) | 3.5 (3.6) | 32.0 (32.0) | 3876.6 (3343.1) | 0.453 (0.395) |
| pipeB_lin_mpdr_dtln_nons_lockq_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 17.3 (14.8) | 1.5 (0.8) | 1.4 (0.8) | 1.9 (2.1) | 2.2 (2.2) | 3.2 (3.4) | 32.0 (32.0) | 3891.0 (3351.8) | 0.454 (0.396) |
| pipeB_lin_mpdr_dtln_nons_oracle_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 18.4 (18.2) | 1.9 (2.3) | 1.9 (2.3) | 2.1 (2.4) | 2.3 (2.3) | 3.5 (3.5) | 32.0 (32.0) | 3855.2 (3422.1) | 0.447 (0.392) |
| pipeB_lin_mpdr_dtln_nons_oracle_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 17.5 (15.4) | 1.3 (0.8) | 1.2 (0.9) | 1.9 (2.1) | 2.2 (2.2) | 3.3 (3.4) | 32.0 (32.0) | 4272.8 (4297.1) | 0.454 (0.405) |
| pipeB_lin_mpdr_dtln_nons_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 14.4 (12.6) | -1.8 (-1.0) | -1.7 (-1.0) | 2.1 (2.4) | 2.4 (2.5) | 3.5 (3.6) | 32.0 (32.0) | 3875.2 (3352.8) | 0.451 (0.390) |
| pipeB_lin_mpdr_dtln_nons_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 13.5 (12.3) | -1.1 (-0.6) | -1.3 (-0.8) | 1.9 (2.1) | 2.2 (2.3) | 3.1 (3.2) | 32.0 (32.0) | 3890.5 (3380.1) | 0.455 (0.395) |
| pipeB_lin_mvdr_dtln_nons_lockn_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 15.1 (14.9) | 2.0 (2.2) | 2.0 (2.3) | 2.1 (2.4) | 2.4 (2.4) | 3.5 (3.6) | 32.0 (32.0) | 3867.2 (3396.5) | 0.454 (0.399) |
| pipeB_lin_mvdr_dtln_nons_lockn_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 14.4 (12.3) | 0.932 (0.870) | 0.9 (1.0) | 1.9 (2.1) | 2.2 (2.2) | 3.2 (3.4) | 32.0 (32.0) | 3929.8 (3419.8) | 0.456 (0.400) |
| pipeB_lin_mvdr_dtln_nons_lockq_mix05_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 12.5 (11.8) | 4.7 (5.0) | 4.7 (5.0) | 2.1 (2.4) | 2.3 (2.3) | 3.3 (3.4) | 32.0 (32.0) | 7505.8 (6404.9) | 0.887 (0.765) |
| pipeB_lin_mvdr_dtln_nons_lockq_mix05_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 12.5 (9.6) | 3.9 (3.7) | 3.7 (4.0) | 1.9 (2.1) | 2.1 (2.3) | 3.0 (3.1) | 32.0 (32.0) | 7514.1 (6390.9) | 0.888 (0.765) |
| pipeB_lin_mvdr_dtln_nons_lockq_sw_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 14.4 (13.6) | 4.2 (4.5) | 4.1 (4.5) | 2.1 (2.4) | 2.3 (2.3) | 3.4 (3.5) | 32.0 (32.0) | 7472.9 (6386.9) | 0.886 (0.763) |
| pipeB_lin_mvdr_dtln_nons_lockq_sw_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 13.8 (12.5) | 4.0 (3.6) | 3.8 (3.5) | 1.9 (2.1) | 2.1 (2.2) | 3.1 (3.1) | 32.0 (32.0) | 7527.1 (6494.6) | 0.892 (0.770) |
| pipeB_lin_mvdr_dtln_nons_lockq_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 15.4 (15.4) | 2.8 (3.1) | 2.8 (3.1) | 2.1 (2.4) | 2.4 (2.4) | 3.5 (3.5) | 32.0 (32.0) | 3874.4 (3388.0) | 0.453 (0.395) |
| pipeB_lin_mvdr_dtln_nons_lockq_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 14.9 (13.0) | 1.9 (1.8) | 1.9 (1.8) | 1.9 (2.1) | 2.2 (2.4) | 3.3 (3.4) | 32.0 (32.0) | 3874.2 (3330.0) | 0.453 (0.395) |
| pipeB_lin_mvdr_dtln_nons_oracle_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 15.4 (15.4) | 2.9 (3.3) | 2.9 (3.3) | 2.1 (2.4) | 2.4 (2.4) | 3.5 (3.5) | 32.0 (32.0) | 3837.8 (3318.2) | 0.449 (0.390) |
| pipeB_lin_mvdr_dtln_nons_oracle_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 15.1 (13.7) | 1.9 (1.7) | 1.8 (1.7) | 1.9 (2.1) | 2.2 (2.2) | 3.3 (3.4) | 32.0 (32.0) | 3911.1 (3453.8) | 0.453 (0.397) |
| pipeB_lin_mvdr_dtln_nons_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 11.8 (10.7) | 0.447 (0.267) | 0.502 (0.267) | 2.1 (2.4) | 2.5 (2.5) | 3.5 (3.5) | 32.0 (32.0) | 3812.4 (3244.3) | 0.441 (0.374) |
| pipeB_lin_mvdr_dtln_nons_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 11.7 (9.4) | 0.6 (1.2) | 0.486 (0.970) | 1.9 (2.1) | 2.3 (2.4) | 3.2 (3.4) | 32.0 (32.0) | 3847.0 (3298.9) | 0.448 (0.385) |
| pipeB_lin_mvdr_nsdfn3rs_nons_lockq_sw_synaeci16k_uca6 | syn_bench_aeci_16k | 32 | 19.9 (21.5) | 2.7 (2.4) | 2.6 (2.3) | 2.1 (2.4) | 2.4 (2.5) | 3.8 (3.9) | 44.0 (44.0) | 4426.2 (3854.6) | 0.406 (0.369) |
| pipeB_lin_mvdr_nsdfn3rs_nons_lockq_sw_synaeci16k_ula6 | syn_bench_aeci_16k | 32 | 21.1 (17.6) | 2.4 (2.6) | 2.3 (2.4) | 1.9 (2.1) | 2.3 (2.3) | 3.8 (3.9) | 44.0 (44.0) | 4419.8 (3780.9) | 0.405 (0.369) |
| pipeB_lin_mvdr_pf_dfn3rs_lockq_sw_synaeci16k_uca6 | syn_bench_aeci_16k | 32 | 21.3 (20.8) | 2.8 (3.3) | 2.5 (3.3) | 2.1 (2.4) | 2.3 (2.2) | 3.8 (3.9) | 54.0 (54.0) | 2313.5 (2071.2) | 0.212 (0.196) |
| pipeB_lin_mvdr_pf_dfn3rs_lockq_sw_synaeci16k_ula6 | syn_bench_aeci_16k | 32 | 21.7 (18.2) | 2.2 (3.0) | 2.0 (2.7) | 1.9 (2.1) | 2.3 (2.4) | 3.8 (3.9) | 54.0 (54.0) | 2312.2 (2036.4) | 0.212 (0.198) |
| pipeB_lin_mvdr_pf_dfn3rs_lockq_synaeci16k_uca6 | syn_bench_aeci_16k | 32 | 22.8 (22.6) | 1.6 (2.0) | 1.5 (2.1) | 2.1 (2.4) | 2.4 (2.4) | 3.8 (3.9) | 54.0 (54.0) | 2329.3 (1976.6) | 0.213 (0.190) |
| pipeB_lin_mvdr_pf_dfn3rs_lockq_synaeci16k_ula6 | syn_bench_aeci_16k | 32 | 22.8 (18.8) | 1.0 (1.7) | 0.9 (1.7) | 1.9 (2.1) | 2.4 (2.4) | 3.9 (3.9) | 54.0 (54.0) | 2310.0 (2075.4) | 0.211 (0.192) |
| pipeB_lin_mvdr_pf_nons_lockq_sw_synaeci16k_uca6 | syn_bench_aeci_16k | 32 | 13.5 (13.7) | 4.7 (4.7) | 4.6 (4.7) | 2.1 (2.4) | 1.7 (1.7) | 2.3 (2.6) | 20.0 (20.0) | 473.8 (475.5) | 0.046 (0.046) |
| pipeB_lin_mvdr_pf_nons_lockq_sw_synaeci16k_ula6 | syn_bench_aeci_16k | 32 | 13.2 (12.1) | 4.7 (4.6) | 4.5 (4.4) | 1.9 (2.1) | 1.7 (1.6) | 2.2 (2.1) | 20.0 (20.0) | 475.3 (477.5) | 0.046 (0.046) |
| pipeB_lin_mvdr_pf_nons_lockq_synaeci16k_uca6 | syn_bench_aeci_16k | 32 | 14.7 (14.6) | 2.5 (2.2) | 2.5 (2.1) | 2.1 (2.4) | 1.9 (1.9) | 2.6 (2.8) | 20.0 (20.0) | 466.9 (471.1) | 0.045 (0.045) |
| pipeB_lin_mvdr_pf_nons_lockq_synaeci16k_ula6 | syn_bench_aeci_16k | 32 | 13.9 (12.7) | 1.9 (1.5) | 1.8 (1.6) | 1.9 (2.1) | 1.8 (1.8) | 2.4 (2.5) | 20.0 (20.0) | 474.7 (482.7) | 0.045 (0.046) |
| pipeB_lin_mvdrrtfc_dtln_nons_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 9.7 (8.3) | 2.6 (2.5) | 2.5 (2.5) | 2.1 (2.4) | 2.3 (2.3) | 3.3 (3.4) | 32.0 (32.0) | 3980.3 (3478.1) | 0.463 (0.403) |
| pipeB_lin_mvdrrtfc_dtln_nons_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 10.8 (8.7) | 0.663 (0.877) | 0.572 (0.966) | 1.9 (2.1) | 2.0 (1.9) | 2.8 (3.0) | 32.0 (32.0) | 3949.8 (3449.4) | 0.463 (0.407) |
| pipe_lin_none_dfn3rs_synaeci16k_uca6 | syn_bench_aeci_16k | 32 | 13.1 (11.9) | 2.1 (2.6) | 1.9 (2.6) | 2.1 (2.4) | 2.4 (2.4) | 3.7 (3.9) | 34.0 (34.0) | 2141.6 (1948.3) | 0.199 (0.180) |
| pipe_lin_none_dfn3rs_synaeci16k_ula6 | syn_bench_aeci_16k | 32 | 16.4 (13.5) | 1.9 (1.8) | 1.8 (1.6) | 1.9 (2.1) | 2.3 (2.3) | 3.6 (3.8) | 34.0 (34.0) | 2203.3 (1891.4) | 0.202 (0.182) |
| pipe_pf_none_dfn3rs_synaeci16k_uca6 | syn_bench_aeci_16k | 32 | 15.9 (12.4) | 1.0 (0.5) | 0.819 (0.272) | 2.1 (2.4) | 2.3 (2.3) | 3.8 (3.9) | 44.0 (44.0) | 2246.3 (2002.0) | 0.207 (0.193) |
| pipe_pf_none_dfn3rs_synaeci16k_ula6 | syn_bench_aeci_16k | 32 | 17.2 (15.2) | 0.1 (1.1) | -0.070 (0.485) | 1.9 (2.1) | 2.3 (2.2) | 3.8 (3.9) | 44.0 (44.0) | 2260.9 (2019.9) | 0.207 (0.187) |
| pipe_pf_none_nons_synaeci16k_uca6 | syn_bench_aeci_16k | 32 | 7.8 (6.8) | 3.9 (4.3) | 3.8 (4.3) | 2.1 (2.4) | 1.7 (1.6) | 2.1 (1.9) | 10.0 (10.0) | 430.9 (430.0) | 0.041 (0.041) |
| pipe_pf_none_nons_synaeci16k_ula6 | syn_bench_aeci_16k | 32 | 8.6 (7.0) | 3.8 (3.8) | 3.6 (3.5) | 1.9 (2.1) | 1.8 (1.7) | 2.2 (2.3) | 10.0 (10.0) | 426.1 (443.1) | 0.041 (0.041) |
| pipe_res_das_nons_oracle_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 10.1 (9.2) | 2.9 (3.5) | 2.8 (3.3) | 2.1 (2.4) | 2.2 (2.2) | 3.3 (3.4) | 32.0 (32.0) | 21965.3 (18672.2) | 2.6 (2.2) |
| pipe_res_das_nons_oracle_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 11.4 (9.3) | 1.5 (1.4) | 1.4 (1.6) | 1.9 (2.1) | 2.2 (2.3) | 3.1 (3.3) | 32.0 (32.0) | 21897.8 (18452.9) | 2.6 (2.2) |
| pipe_res_mpdr_nons_oracle_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 18.1 (18.2) | -0.187 (0.312) | -0.243 (0.115) | 2.1 (2.4) | 2.1 (2.2) | 3.3 (3.5) | 32.0 (32.0) | 21916.0 (18513.7) | 2.6 (2.2) |
| pipe_res_mpdr_nons_oracle_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 16.7 (15.2) | -0.881 (-0.596) | -1.1 (-1.1) | 1.9 (2.1) | 2.0 (2.0) | 3.0 (3.1) | 32.0 (32.0) | 22073.5 (18606.2) | 2.6 (2.2) |
| pipe_res_mpdr_nons_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 14.6 (13.4) | -2.3 (-2.4) | -2.4 (-2.4) | 2.1 (2.4) | 2.3 (2.3) | 3.4 (3.5) | 32.0 (32.0) | 21945.8 (18497.8) | 2.6 (2.2) |
| pipe_res_mpdr_nons_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 13.2 (12.1) | -2.2 (-1.3) | -2.4 (-1.6) | 1.9 (2.1) | 2.1 (2.1) | 2.9 (3.1) | 32.0 (32.0) | 21937.9 (18539.1) | 2.6 (2.2) |
| pipe_res_mvdr_nons_oracle_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 14.0 (13.8) | 2.2 (2.2) | 2.2 (2.2) | 2.1 (2.4) | 2.3 (2.3) | 3.4 (3.6) | 32.0 (32.0) | 21946.9 (18574.2) | 2.6 (2.2) |
| pipe_res_mvdr_nons_oracle_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 13.3 (11.6) | 0.565 (0.797) | 0.500 (0.718) | 1.9 (2.1) | 2.1 (2.2) | 3.0 (3.2) | 32.0 (32.0) | 21946.5 (18524.2) | 2.6 (2.2) |
| pipe_res_none_gtcrn_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 9.9 (8.3) | 2.5 (2.1) | 2.4 (2.2) | 2.1 (2.4) | 2.6 (2.5) | 3.8 (3.9) | 48.0 (48.0) | 22615.3 (19165.1) | 2.7 (2.3) |
| pipe_res_none_gtcrn_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 9.9 (7.7) | 2.0 (1.5) | 1.8 (1.6) | 1.9 (2.1) | 2.5 (2.5) | 3.6 (3.8) | 48.0 (48.0) | 22714.1 (19217.3) | 2.7 (2.3) |
| pipe_res_none_nons_synaeci16k_uca6 ‡ | syn_bench_aeci_16k | 32 | 8.9 (7.6) | 3.3 (4.2) | 3.3 (4.3) | 2.1 (2.4) | 2.2 (2.3) | 3.2 (3.4) | 24.0 (24.0) | 21907.2 (18469.7) | 2.6 (2.2) |
| pipe_res_none_nons_synaeci16k_ula6 ‡ | syn_bench_aeci_16k | 32 | 9.3 (7.3) | 2.5 (2.2) | 2.3 (2.1) | 1.9 (2.1) | 2.0 (1.9) | 2.7 (2.7) | 24.0 (24.0) | 21886.3 (18487.4) | 2.6 (2.2) |
| pipeB_lin_mvdr_dtln_nons_lockq_sw_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 33.7 (35.0) | 9.3 (9.3) | 9.0 (9.2) | 2.1 (2.0) | 2.0 (1.9) | 3.7 (3.8) | 32.0 (32.0) | 7518.8 (6450.9) | 0.892 (0.772) |
| pipeB_lin_mvdr_dtln_nons_lockq_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 34.1 (34.3) | 3.8 (3.3) | 3.7 (3.2) | 2.1 (2.0) | 2.2 (2.0) | 3.8 (3.8) | 32.0 (32.0) | 3872.5 (3424.9) | 0.453 (0.394) |
| pipeB_lin_mvdr_nsdfn3rs_nons_lockq_sw_synaecn16k | syn_bench_aecn_16k | 32 | 38.2 (37.5) | 4.3 (6.5) | 4.1 (6.5) | 2.1 (2.0) | 2.2 (2.1) | 4.0 (4.0) | 44.0 (44.0) | 4373.4 (3855.1) | 0.404 (0.369) |
| pipeB_lin_mvdr_pf_dfn3rs_lockq_sw_synaecn16k | syn_bench_aecn_16k | 32 | 49.0 (50.4) | 3.7 (3.2) | 3.5 (3.2) | 2.1 (2.0) | 2.2 (2.1) | 4.0 (4.0) | 54.0 (54.0) | 2297.4 (1952.5) | 0.210 (0.188) |
| pipeB_lin_mvdr_pf_dfn3rs_lockq_synaecn16k | syn_bench_aecn_16k | 32 | 50.6 (52.0) | 2.0 (2.0) | 1.8 (1.8) | 2.1 (2.0) | 2.4 (2.2) | 4.0 (4.0) | 54.0 (54.0) | 2296.6 (2040.4) | 0.208 (0.190) |
| pipeB_lin_mvdr_pf_nons_lockq_sw_synaecn16k | syn_bench_aecn_16k | 32 | 11.6 (11.8) | 4.4 (4.0) | 4.2 (4.1) | 2.1 (2.0) | 1.4 (1.2) | 1.8 (1.5) | 20.0 (20.0) | 480.7 (488.4) | 0.046 (0.046) |
| pipeB_lin_mvdr_pf_nons_lockq_synaecn16k | syn_bench_aecn_16k | 32 | 13.1 (12.7) | 1.2 (0.7) | 1.1 (0.5) | 2.1 (2.0) | 1.7 (1.5) | 2.3 (2.1) | 20.0 (20.0) | 469.8 (472.8) | 0.045 (0.045) |
| pipeB_lin_mvdrrtf_dtln_gtcrn_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 30.7 (29.3) | 4.2 (3.9) | 4.1 (4.0) | 2.1 (2.0) | 2.1 (2.0) | 3.9 (3.9) | 56.0 (56.0) | 4773.3 (4290.9) | 0.503 (0.452) |
| pipeB_lin_mvdrrtf_dtln_nons_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 28.6 (26.9) | 4.5 (4.1) | 4.3 (4.1) | 2.1 (2.0) | 2.0 (1.9) | 3.7 (3.8) | 32.0 (32.0) | 3893.8 (3370.7) | 0.452 (0.390) |
| pipeB_lin_mvdrrtfc_dtln_nons_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 29.8 (31.2) | 7.6 (7.5) | 7.4 (7.3) | 2.1 (2.0) | 1.9 (1.8) | 3.6 (3.8) | 32.0 (32.0) | 3946.9 (3439.5) | 0.461 (0.403) |
| pipe_lin_none_dfn3rs_synaecn16k | syn_bench_aecn_16k | 32 | 27.3 (24.1) | 4.4 (6.5) | 4.2 (6.6) | 2.1 (2.0) | 2.2 (2.2) | 4.0 (4.0) | 34.0 (34.0) | 2199.8 (1892.8) | 0.201 (0.180) |
| pipe_lin_none_nons_synaecn16k | syn_bench_aecn_16k | 32 | 6.2 (5.9) | 4.3 (4.1) | 4.1 (4.1) | 2.1 (2.0) | 1.2 (1.1) | 1.2 (1.2) | 0.000 (0.000) | 328.0 (329.5) | 0.031 (0.031) |
| pipe_pf_none_dfn3rs_synaecn16k | syn_bench_aecn_16k | 32 | 44.9 (44.7) | 2.2 (2.3) | 2.0 (2.2) | 2.1 (2.0) | 2.1 (2.1) | 3.9 (4.0) | 44.0 (44.0) | 2269.5 (1991.2) | 0.205 (0.186) |
| pipe_pf_none_nons_synaecn16k | syn_bench_aecn_16k | 32 | 8.3 (7.9) | 4.4 (4.3) | 4.2 (4.6) | 2.1 (2.0) | 1.3 (1.1) | 1.5 (1.2) | 10.0 (10.0) | 424.8 (428.0) | 0.041 (0.041) |
| pipe_res_das_nons_oracle_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 30.1 (32.2) | 5.5 (6.2) | 5.4 (6.1) | 2.1 (2.0) | 1.9 (1.7) | 3.6 (3.7) | 32.0 (32.0) | 21876.4 (18393.9) | 2.6 (2.2) |
| pipe_res_das_nons_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 29.9 (32.0) | 3.7 (2.9) | 3.5 (2.6) | 2.1 (2.0) | 1.9 (1.7) | 3.5 (3.7) | 32.0 (32.0) | 21870.5 (18451.0) | 2.6 (2.2) |
| pipe_res_mvdr_nons_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 31.4 (32.7) | -0.4 (1.3) | -0.6 (1.0) | 2.1 (2.0) | 2.0 (1.9) | 3.7 (3.7) | 32.0 (32.0) | 21895.8 (18499.5) | 2.6 (2.2) |
| pipe_res_mvdrrtf_gtcrn_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 32.2 (32.3) | 4.0 (3.5) | 3.9 (3.3) | 2.1 (2.0) | 2.0 (1.8) | 3.9 (3.9) | 56.0 (56.0) | 22614.6 (19129.9) | 2.7 (2.3) |
| pipe_res_mvdrrtf_nons_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 30.1 (30.6) | 4.3 (3.5) | 4.2 (3.5) | 2.1 (2.0) | 1.9 (1.7) | 3.7 (3.8) | 32.0 (32.0) | 21981.5 (18538.2) | 2.6 (2.2) |
| pipe_res_mvdrrtf_omlsa_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 30.3 (30.6) | 4.3 (3.5) | 4.2 (3.5) | 2.1 (2.0) | 1.9 (1.7) | 3.7 (3.8) | 40.0 (40.0) | 21890.3 (18459.0) | 2.6 (2.2) |
| pipe_res_mvdrrtfc_nons_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 28.7 (29.6) | 6.3 (6.6) | 6.2 (6.7) | 2.1 (2.0) | 1.9 (1.7) | 3.6 (3.7) | 32.0 (32.0) | 21966.2 (18610.9) | 2.6 (2.2) |
| pipe_res_none_gtcrn_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 30.1 (30.9) | 8.4 (8.4) | 8.2 (8.3) | 2.1 (2.0) | 2.0 (1.9) | 3.9 (3.9) | 48.0 (48.0) | 22555.6 (19164.0) | 2.7 (2.3) |
| pipe_res_none_nons_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 28.0 (29.1) | 10.1 (9.1) | 9.8 (9.0) | 2.1 (2.0) | 1.8 (1.7) | 3.5 (3.7) | 24.0 (24.0) | 21888.2 (18607.2) | 2.6 (2.2) |
| pipe_res_none_omlsa_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 28.5 (29.7) | 10.1 (9.1) | 9.8 (9.0) | 2.1 (2.0) | 1.9 (1.8) | 3.7 (3.7) | 32.0 (32.0) | 21937.1 (18549.2) | 2.6 (2.2) |
| pipe_res_sd_nons_oracle_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 30.5 (32.2) | 0.9 (2.8) | 0.1 (2.7) | 2.1 (2.0) | 2.0 (1.8) | 3.7 (3.7) | 32.0 (32.0) | 21871.3 (18431.2) | 2.6 (2.2) |
| pipe_res_sd_nons_synaecn16k ‡ | syn_bench_aecn_16k | 32 | 29.2 (30.9) | -2.5 (0.1) | -3.5 (-0.0) | 2.1 (2.0) | 2.0 (1.8) | 3.6 (3.7) | 32.0 (32.0) | 21922.5 (18453.5) | 2.6 (2.2) |

### Per-array breakdown (SYN 16 kHz, representative runs; `--by g_array`)

#### NS

| run | manifest | g_array | n | si_sdr_in | si_sdr_i | pesq_wb_in | pesq_wb | estoi | dnsmos_ovrl_in | dnsmos_ovrl | dnsmos_ovrl_delta | dnsmos_sig | dnsmos_bak | lsd_hb | alg_latency_ms | us_p99 | rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ns_omlsa_synenh16k | syn_bench_enh_16k | uca4_r4.63cm | 32 | 2.9 (2.8) | 4.2 (4.1) | 1.2 (1.1) | 1.4 (1.3) | 0.650 (0.634) | 1.5 (1.1) | 2.1 (2.2) | 0.650 (0.656) | 2.8 (3.0) | 2.5 (2.4) | – | 10.0 (10.0) | 43.7 (47.0) | 0.004 (0.004) |
| ns_omlsa_synenh16k | syn_bench_enh_16k | uca6_r4.63cm | 32 | 2.4 (3.4) | 4.2 (3.2) | 1.2 (1.1) | 1.5 (1.4) | 0.676 (0.660) | 1.3 (1.1) | 2.0 (2.0) | 0.703 (0.708) | 2.5 (2.8) | 2.4 (2.4) | – | 10.0 (10.0) | 50.3 (48.3) | 0.004 (0.004) |
| ns_omlsa_synenh16k | syn_bench_enh_16k | uca8_r4.63cm | 32 | 2.8 (3.3) | 3.6 (3.5) | 1.2 (1.2) | 1.5 (1.4) | 0.645 (0.640) | 1.3 (1.1) | 1.9 (2.0) | 0.667 (0.712) | 2.5 (2.7) | 2.3 (2.4) | – | 10.0 (10.0) | 43.2 (47.3) | 0.004 (0.004) |
| ns_omlsa_synenh16k | syn_bench_enh_16k | ula6_d3.5cm | 32 | 2.8 (3.4) | 3.8 (3.5) | 1.2 (1.1) | 1.5 (1.4) | 0.654 (0.677) | 1.3 (1.1) | 2.0 (2.1) | 0.687 (0.682) | 2.5 (2.8) | 2.3 (2.3) | – | 10.0 (10.0) | 38.3 (36.0) | 0.003 (0.003) |

#### DOA

| run | manifest | g_array | n | doa_mae_deg | doa_median_deg | doa_acc10 | doa_acc20 | doa_recall | doa_precision | us_p99 | rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|
| doa_srp_phat_raw_synenh16k | syn_bench_enh_16k | uca4_r4.63cm | 32 | 43.7 (10.1) | 42.1 (6.4) | 0.644 (0.824) | 0.668 (0.894) | 0.668 (0.894) | 0.668 (0.894) | 40.0 (43.3) | 0.001 (0.001) |
| doa_srp_phat_raw_synenh16k | syn_bench_enh_16k | uca6_r4.63cm | 32 | 16.5 (9.6) | 5.7 (3.0) | 0.808 (0.918) | 0.847 (0.935) | 0.847 (0.935) | 0.847 (0.935) | 90.1 (94.3) | 0.002 (0.002) |
| doa_srp_phat_raw_synenh16k | syn_bench_enh_16k | uca8_r4.63cm | 32 | 23.5 (8.9) | 14.6 (2.5) | 0.742 (0.831) | 0.781 (0.921) | 0.781 (0.921) | 0.781 (0.921) | 168.7 (186.3) | 0.003 (0.003) |
| doa_srp_phat_raw_synenh16k | syn_bench_enh_16k | ula6_d3.5cm | 32 | 16.4 (8.5) | 12.6 (4.5) | 0.706 (0.892) | 0.839 (0.964) | 0.839 (0.964) | 0.839 (0.964) | 85.8 (77.5) | 0.002 (0.001) |
| doa_srp_phat_synenh16k | syn_bench_enh_16k | uca4_r4.63cm | 32 | 40.9 (7.6) | 41.3 (4.6) | 0.684 (0.938) | 0.698 (0.957) | 0.698 (0.957) | 0.698 (0.957) | 40.6 (43.8) | 0.001 (0.001) |
| doa_srp_phat_synenh16k | syn_bench_enh_16k | uca6_r4.63cm | 32 | 11.6 (6.3) | 5.2 (2.7) | 0.872 (0.951) | 0.909 (0.960) | 0.909 (0.960) | 0.909 (0.960) | 90.0 (94.2) | 0.002 (0.002) |
| doa_srp_phat_synenh16k | syn_bench_enh_16k | uca8_r4.63cm | 32 | 17.0 (7.6) | 11.1 (2.9) | 0.798 (0.930) | 0.839 (0.962) | 0.839 (0.962) | 0.839 (0.962) | 169.5 (186.1) | 0.003 (0.003) |
| doa_srp_phat_synenh16k | syn_bench_enh_16k | ula6_d3.5cm | 32 | 13.3 (7.2) | 9.3 (3.7) | 0.747 (0.954) | 0.896 (0.964) | 0.896 (0.964) | 0.896 (0.964) | 88.1 (87.3) | 0.002 (0.001) |

#### BF

| run | manifest | g_array | n | nr_db | sdi_db | snr_gain | si_sdr_i | pesq_wb | estoi | dnsmos_ovrl | dnsmos_ovrl_delta | dnsmos_sig | dnsmos_bak | wng_db | alg_latency_ms | us_p99 | rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf_das_oracle_synenh16k | syn_bench_enh_16k | uca4_r4.63cm | 32 | 1.3 (0.5) | -11.4 (-10.9) | 0.927 (0.161) | -0.164 (-0.677) | 1.3 (1.2) | 0.630 (0.613) | 1.6 (1.2) | 0.112 (0.032) | 2.1 (1.4) | 1.7 (1.2) | 6.0 (6.0) | 10.0 (10.0) | 22.9 (24.3) | 0.002 (0.002) |
| bf_das_oracle_synenh16k | syn_bench_enh_16k | uca6_r4.63cm | 32 | 0.834 (0.228) | -9.8 (-9.3) | 0.173 (-0.231) | -1.2 (-1.2) | 1.2 (1.2) | 0.644 (0.635) | 1.3 (1.2) | 0.063 (0.020) | 1.7 (1.3) | 1.4 (1.2) | 7.8 (7.8) | 10.0 (10.0) | 48.6 (35.3) | 0.004 (0.003) |
| bf_das_oracle_synenh16k | syn_bench_enh_16k | uca8_r4.63cm | 32 | 0.840 (0.310) | -9.9 (-9.8) | 0.209 (-0.010) | -1.2 (-1.0) | 1.3 (1.2) | 0.618 (0.644) | 1.4 (1.1) | 0.081 (0.028) | 1.7 (1.2) | 1.4 (1.2) | 9.0 (9.0) | 10.0 (10.0) | 40.8 (43.6) | 0.004 (0.004) |
| bf_das_oracle_synenh16k | syn_bench_enh_16k | ula6_d3.5cm | 32 | 0.888 (0.498) | -7.2 (-6.5) | 0.254 (-0.073) | -2.1 (-1.7) | 1.2 (1.2) | 0.611 (0.632) | 1.4 (1.2) | 0.117 (0.025) | 1.8 (1.3) | 1.5 (1.2) | 7.8 (7.8) | 10.0 (10.0) | 31.7 (33.1) | 0.003 (0.003) |
| bf_mvdr_estimated_synenh16k | syn_bench_enh_16k | uca4_r4.63cm | 32 | 2.5 (2.0) | -4.7 (-4.6) | -1.0 (-0.5) | -5.8 (-3.6) | 1.2 (1.1) | 0.567 (0.599) | 1.7 (1.5) | 0.203 (0.101) | 2.2 (2.2) | 1.8 (1.5) | 2.3 (3.0) | 10.0 (10.0) | 95.0 (102.6) | 0.006 (0.007) |
| bf_mvdr_estimated_synenh16k | syn_bench_enh_16k | uca6_r4.63cm | 32 | 2.9 (2.5) | -4.9 (-4.8) | 0.314 (-0.162) | -3.7 (-3.3) | 1.2 (1.2) | 0.636 (0.633) | 1.6 (1.4) | 0.340 (0.152) | 2.1 (1.8) | 1.7 (1.4) | 3.2 (3.5) | 10.0 (10.0) | 183.9 (197.7) | 0.010 (0.011) |
| bf_mvdr_estimated_synenh16k | syn_bench_enh_16k | uca8_r4.63cm | 32 | 4.0 (3.2) | -4.5 (-4.4) | 1.1 (0.7) | -4.0 (-3.5) | 1.3 (1.3) | 0.600 (0.630) | 1.7 (1.4) | 0.462 (0.087) | 2.2 (2.1) | 1.8 (1.5) | 2.6 (2.9) | 10.0 (10.0) | 306.4 (336.6) | 0.016 (0.018) |
| bf_mvdr_estimated_synenh16k | syn_bench_enh_16k | ula6_d3.5cm | 32 | 2.3 (1.9) | -5.2 (-5.4) | 0.786 (0.386) | -3.5 (-2.6) | 1.2 (1.2) | 0.598 (0.623) | 1.6 (1.2) | 0.278 (0.094) | 2.0 (1.5) | 1.6 (1.2) | 2.9 (3.2) | 10.0 (10.0) | 166.3 (152.2) | 0.009 (0.009) |
| bf_mvdr_oracle_oraclenoise_synenh16k | syn_bench_enh_16k | uca4_r4.63cm | 32 | 4.2 (2.3) | -7.4 (-6.5) | 2.9 (1.3) | -0.1 (-1.1) | 1.4 (1.3) | 0.691 (0.694) | 2.0 (2.1) | 0.506 (0.419) | 2.7 (3.0) | 2.1 (2.1) | 3.6 (4.0) | 10.0 (10.0) | 58.1 (62.4) | 0.005 (0.006) |
| bf_mvdr_oracle_oraclenoise_synenh16k | syn_bench_enh_16k | uca6_r4.63cm | 32 | 3.4 (2.8) | -6.1 (-5.9) | 1.6 (1.4) | -1.6 (-1.8) | 1.3 (1.2) | 0.684 (0.667) | 1.8 (1.6) | 0.514 (0.413) | 2.4 (2.3) | 1.9 (1.6) | 4.5 (4.8) | 10.0 (10.0) | 120.0 (108.7) | 0.009 (0.010) |
| bf_mvdr_oracle_oraclenoise_synenh16k | syn_bench_enh_16k | uca8_r4.63cm | 32 | 4.8 (4.1) | -6.1 (-6.1) | 3.0 (2.4) | -1.1 (-1.2) | 1.4 (1.4) | 0.676 (0.682) | 1.9 (1.9) | 0.616 (0.314) | 2.4 (2.6) | 2.0 (1.9) | 5.1 (5.4) | 10.0 (10.0) | 150.3 (164.5) | 0.014 (0.015) |
| bf_mvdr_oracle_oraclenoise_synenh16k | syn_bench_enh_16k | ula6_d3.5cm | 32 | 3.5 (2.2) | -5.9 (-5.3) | 2.3 (1.3) | -1.9 (-1.5) | 1.3 (1.2) | 0.645 (0.681) | 1.7 (1.4) | 0.453 (0.192) | 2.3 (1.9) | 1.8 (1.4) | 4.3 (4.7) | 10.0 (10.0) | 87.5 (82.4) | 0.008 (0.008) |
| bf_mvdr_oracle_synenh16k | syn_bench_enh_16k | uca4_r4.63cm | 32 | 3.8 (2.1) | -7.5 (-6.6) | 2.3 (1.0) | -0.4 (-1.2) | 1.3 (1.3) | 0.669 (0.660) | 2.0 (2.0) | 0.472 (0.428) | 2.7 (3.0) | 2.1 (2.1) | 2.7 (3.4) | 10.0 (10.0) | 54.7 (58.8) | 0.005 (0.005) |
| bf_mvdr_oracle_synenh16k | syn_bench_enh_16k | uca6_r4.63cm | 32 | 3.0 (2.6) | -6.1 (-6.1) | 1.0 (0.9) | -2.0 (-2.1) | 1.3 (1.2) | 0.664 (0.646) | 1.7 (1.4) | 0.392 (0.256) | 2.2 (2.1) | 1.7 (1.3) | 3.4 (3.8) | 10.0 (10.0) | 97.1 (99.3) | 0.009 (0.009) |
| bf_mvdr_oracle_synenh16k | syn_bench_enh_16k | uca8_r4.63cm | 32 | 4.3 (3.9) | -5.8 (-5.9) | 2.2 (1.7) | -1.9 (-1.6) | 1.3 (1.3) | 0.645 (0.647) | 1.7 (1.4) | 0.466 (0.220) | 2.2 (1.9) | 1.8 (1.4) | 2.9 (3.6) | 10.0 (10.0) | 153.3 (153.5) | 0.013 (0.015) |
| bf_mvdr_oracle_synenh16k | syn_bench_enh_16k | ula6_d3.5cm | 32 | 3.1 (2.0) | -5.8 (-5.5) | 1.6 (0.6) | -2.4 (-1.9) | 1.3 (1.2) | 0.624 (0.655) | 1.7 (1.4) | 0.369 (0.219) | 2.2 (1.9) | 1.7 (1.5) | 3.0 (3.3) | 10.0 (10.0) | 86.7 (92.3) | 0.008 (0.007) |
| bf_sd_oracle_synenh16k | syn_bench_enh_16k | uca4_r4.63cm | 32 | 3.9 (3.1) | -6.5 (-6.0) | 2.3 (2.0) | -0.9 (-1.2) | 1.3 (1.2) | 0.657 (0.639) | 2.0 (2.1) | 0.535 (0.496) | 2.8 (3.3) | 2.1 (2.1) | 4.3 (4.2) | 10.0 (10.0) | 24.8 (26.8) | 0.002 (0.002) |
| bf_sd_oracle_synenh16k | syn_bench_enh_16k | uca6_r4.63cm | 32 | 3.8 (3.7) | -5.6 (-5.2) | 1.8 (1.6) | -1.8 (-1.8) | 1.3 (1.2) | 0.664 (0.651) | 1.9 (2.0) | 0.647 (0.560) | 2.6 (2.9) | 2.1 (2.0) | 4.7 (4.7) | 10.0 (10.0) | 33.5 (36.2) | 0.003 (0.003) |
| bf_sd_oracle_synenh16k | syn_bench_enh_16k | uca8_r4.63cm | 32 | 4.8 (3.7) | -5.3 (-4.9) | 2.7 (2.3) | -1.8 (-2.3) | 1.3 (1.3) | 0.641 (0.664) | 1.9 (1.8) | 0.664 (0.497) | 2.6 (2.8) | 2.1 (1.9) | 4.4 (4.3) | 10.0 (10.0) | 42.3 (46.1) | 0.004 (0.004) |
| bf_sd_oracle_synenh16k | syn_bench_enh_16k | ula6_d3.5cm | 32 | 3.0 (2.3) | -6.1 (-5.2) | 1.5 (0.8) | -2.2 (-2.2) | 1.3 (1.2) | 0.626 (0.652) | 1.8 (1.5) | 0.485 (0.283) | 2.3 (2.1) | 1.9 (1.5) | 3.7 (3.6) | 10.0 (10.0) | 30.7 (29.4) | 0.003 (0.003) |
