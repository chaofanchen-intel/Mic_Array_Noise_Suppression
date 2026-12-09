# W3 traditional baselines — results (PTL 358H)

Status: **protocol results.** All 103 runs are scored under the lock of 2026-12-09
([W3_eval_protocol.md](W3_eval_protocol.md), `configs/protocol/lock.json`; no † in the tables). Default parameters, no
tuning. Cells are `mean (median)` over items; Δ values are paired differences from `mapoc compare` with the 95 %
bootstrap CI of the mean (clustered by scene / session / config where the protocol says so, §5).

Reproduce:

    python scripts/gen_w3_configs.py                      # 103 configs in configs/experiments/w3/
    python -m mapoc.cli run configs/experiments/w3/<cfg>.yaml --results results/w3
    python scripts/w3_report.py results/w3 [--by g_array]
    python -m mapoc.cli compare <run A> <run B> --metrics <...>

Third-party sources, licences and patches: [W3_external_sources.md](W3_external_sources.md).

## Baselines

| task | type | implementation |
|---|---|---|
| NS | `omlsa`, `lsa`, `wiener` | own C kernel `ns_imcra` (IMCRA noise PSD, Cohen 2003; OM-LSA / LSA / Wiener gain), per channel |
| NS | `speex_ns` | SpeexDSP 1.2.1 preprocess (denoise only) |
| NS | `webrtc_ns` | WebRTC APM NS, one APM per channel |
| DoA | `srp_phat`, `gcc_phat` | own C kernel `doa_gcc` |
| BF | `das`, `sd`, `mpdr`, `mvdr`, `mvdr_rtf`, `mvdr_souden` | own C kernel `bf_mvdr` (method notes in `cpp/kernels/bf_mvdr.h`); noise covariance from MCRA-style SPP, or `oraclenoise` |
| AEC (M→M) | `pbfdaf_vss` | own C kernel `aec_pbfdaf`, MDF-style VSS ported from SpeexDSP, per-mic statistics |
| AEC (M→M) | `speex_mdf` | SpeexDSP MC-MDF `speex_echo_state_init_mc(C=M, K=R)` + reset patch |
| AEC (M→M) | `webrtc_aec3` | WebRTC APM AEC3, `multi_channel_capture` (includes NLP, not linear-subtractive) |

BF steering is either `oracle` (true DoA) or `estimated` (SRP-PHAT). Datasets: SYN 16/48 kHz (4 arrays × 32 scenes),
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

- **OM-LSA is the best classical NS overall.** It beats speex_ns and webrtc_ns significantly on SI-SDRi and ESTOI on SYN and RealMAN.
  Against speex_ns: RealMAN SI-SDRi +1.5 dB [+0.8, +2.1]. Against webrtc_ns: +2.5 dB [+0.5, +4.5].
- **OM-LSA and Wiener are practically tied.** On SYN, OM-LSA is ahead by +0.02 dB SI-SDRi, +0.009 PESQ and +0.07 DNSMOS.
  On RealMAN, OM-LSA is +0.04 DNSMOS, but Wiener is ahead on ESTOI by 0.003. Both differences are significant but small.
- **DNS 5 shows only small differences.** All methods reach DNSMOS Δ ≈ 0.08–0.12. On headset clips OM-LSA and speex_ns are tied.
  On speakerphone clips OM-LSA, speex_ns and webrtc_ns are tied on OVRL, and OM-LSA is ahead of LSA and Wiener.
  WebRTC removes more background than OM-LSA (BAK +0.09) and damages more speech (SIG −0.06).
- **Meetings (DiPCo, AMI): OM-LSA is first or tied for first.** On DiPCo it is tied with webrtc_ns on OVRL and better than Wiener by +0.02.
  On AMI it is better than wiener, webrtc_ns and speex_ns by +0.04 to +0.12.

### DoA (SRP-PHAT; per-item MAE mean (median), acc@10° / acc@20°)

| set | MAE ° | acc@10 | acc@20 | SRP − GCC (acc@10, 95 % CI) |
|---|---|---|---|---|
| LOCATA benchmark2 (12 mics, 11 rec.) | 4.0 (4.1) | 0.93 | 0.99 | +0.10 [+0.05, +0.15] |
| LOCATA DICIT (7 mics, linear) | 4.9 (4.0) | 0.89 | 0.96 | +0.03 [−0.01, +0.07] n.s. (MAE −0.7° sig.) |
| RealMAN (7 mics) | 25.1 (9.6) | 0.70 | 0.72 | +0.10 [+0.06, +0.13] |
| SYN 16k (4 arrays) | 25.0 (9.2) | 0.73 | 0.78 | +0.10 [+0.07, +0.12] |
| STARSS23 speech (tetra 4 mics, multi-event) | 39.9 (27.9) | 0.45 | 0.58 | +0.05 [+0.02, +0.08] |

- **SRP-PHAT beats GCC-PHAT everywhere.** The only non-significant comparisons are acc@10 on DICIT and MAE on STARSS23.
- **The means are pulled up by outliers.** On SYN and RealMAN the median item is good, but at low SNR a loud point-like noise source takes the peak.
- **By array (SYN, MAE):**

  | array | uca4 | uca6 | uca8 | ula6 |
  |---|---|---|---|---|
  | MAE ° | 43.7 | 16.5 | 23.5 | 16.4 |

  The 4-mic ring is clearly worse.
- **STARSS23 is the hard case.** It has overlapping and moving events, other sound classes interfere, and the
  aperture is 4 mics on a 4.2 cm sphere. Single-peak SRP is not a multi-source tracker. This is not the official SELD score.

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

- **MVDR with SPP noise statistics is the best deployable adaptive BF.** Against MPDR it gives SNR gain +1.8 dB [+1.6, +1.9] (SYN)
  and +2.3 dB [+1.7, +2.7] (RealMAN), with lower distortion. MPDR cancels the target under steering mismatch.
- **Superdirective is the best data-independent BF on the small SYN arrays.** Against DAS: SNR gain +1.7 dB [+1.4, +2.0],
  DNSMOS +0.49. On RealMAN its SNR gain equals DAS. The SYN noise field is near-diffuse, which is SD's design assumption.
- **The noise statistics are the main bottleneck.** An oracle noise covariance adds +0.7 dB [+0.6, +0.8] (SYN) and
  +2.7 dB [+1.5, +4.3] (RealMAN) SNR gain to MVDR.
- **Estimated steering costs MVDR** −2.0 dB [−2.7, −1.3] SNR gain on SYN and −1.0 dB [−1.8, −0.4] on RealMAN.
  This is consistent with the DoA outliers above.
- **mvdr_souden is unusable as implemented** (finding 3).

**Real meetings, estimated steering.** DNSMOS OVRL Δ against the ref mic:

| | das | sd | mvdr | mvdr_rtf | mvdr_souden |
|---|---|---|---|---|---|
| DiPCo (7 mics, r = 3.5 cm, 1389 utt.) | −0.05 | −0.11 | −0.06 | **+0.10** | −0.21 |
| AMI (8 mics, r = 10 cm, 82 seg.) | +0.09 | **+0.37** | +0.32 | +0.17 | −0.09 |

- **On DiPCo only mvdr_rtf beats DAS:** +0.15 [+0.11, +0.19], with SIG and BAK both better. SD is worse than DAS
  (−0.06 [−0.10, −0.01]), and MVDR is tied with DAS.
- **On AMI, SD and MVDR are much better than DAS:** +0.29 [+0.23, +0.33] and +0.23 [+0.18, +0.29].
- **The aperture is the likely difference.** A 7 cm ring gives the diffuse-field design little to work with: SD WNG is
  3.7 dB on DiPCo against 7.1 dB on AMI. The 20 cm AMI ring is closer to a useful size.
- **AMI is one meeting, so read it as a spot check.** Its CI is iid and optimistic (protocol §5).
- **None of these sets has a clean target.** Look at SIG next to BAK: Souden raises BAK but loses about 0.35 SIG.

### AEC (M → M)

SYN, mandatory configuration uca6 M = 6 R = 1, 32 items:

| | ERLE far-ST dB | near SI-SDR dB (DT) | conv. s | 16 kHz p99 µs/blk | 48 kHz p99 µs/blk |
|---|---|---|---|---|---|
| pbfdaf_vss | 13.5 | 14.2 (13.8) | 2.6 | 437 | 1143 |
| speex_mdf | 15.5 | 9.5 (9.4) | proxy 1.7 | 106 | 354 |
| webrtc_aec3 | 28.8 | 2.3 (1.7) | proxy 0.24 | 239 | 269 |

- **speex_mdf against pbfdaf_vss:**
  - SYN: ERLE +2.0 dB [+1.5, +2.5], but near-end in double talk −4.4 dB [−6.5, −2.4].
  - SMARD: ERLE 11.2 against 8.9 dB, Δ +2.3 [+1.6, +3.2].
  - AEC Challenge 2022 far-end single talk (16 clips, `align: estimated`): 5.8 against 2.5 dB, Δ +3.2 [+0.1, +7.9].
- **webrtc_aec3** gives far more ERLE: +13.3 dB on SYN, +21.4 dB on SMARD (32.6 dB) and +12.2 dB on AECC (17.9 dB).
  The price is the near-end, −7.7 dB [−8.4, −6.9] in double talk. The suppressor (NLP) makes its ERLE not comparable
  with the linear-subtractive pbfdaf.
- **Only pbfdaf_vss is linear-subtractive.** So only it has true convergence and re-convergence times; the others get the mic/out proxy.

### Latency and compute

Algorithmic latency (measured shift, protocol §3):
- NS: one hop, 10 ms. webrtc_ns: 6 ms at 16 kHz, 7 ms at 48 kHz.
- BF: 10 ms. DoA: 0 ms.
- AEC: pbfdaf_vss and speex_mdf 0 ms; webrtc_aec3 8 ms at 16 kHz, 9 ms at 48 kHz.

Compute (single thread, `mapoc_run`):
- Worst case: pbfdaf_vss at 48 kHz, M = 6. p99 is 1.14 ms per 10 ms block (RTF 0.105).
- Next: mvdr_souden and mvdr_rtf at 48 kHz, p99 0.53–0.60 ms.
- Everything else is below RTF 0.035.
- Deadline misses: ≤ 0.0002 % of blocks in every run.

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
4. **pbfdaf_vss is weak on real echo** (SMARD −2.3 dB, AECC −3.2 dB ERLE against speex_mdf).
   - Likely missing pieces compared with SpeexDSP: the two-path foreground/background filter, DC notch / pre-emphasis,
     and proportional partition weighting.
   - It preserves the near-end best on SYN double talk (13.8 against 9.4 dB).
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
   DiPCo, AMI and STARSS23 are `commercial_ok` with attribution.

## Next steps suggested by these numbers

- **NS:** OM-LSA is the classical reference to beat. The DNS 5 gap between methods is small, so the neural NS
  comparison should use SYN / RealMAN intrusive metrics as the primary evidence.
- **BF:** use MVDR (SPP) for apertures of about 10 cm or more, and mvdr_rtf for the small ring. The noise-statistics
  estimator is worth more than the beamformer type (oracle noise is +0.7 to +2.7 dB). SD is the data-independent fallback.
- **DoA:** add outlier rejection and tracking (e.g. a peak-continuity gate) before using estimated steering. The uca4
  array is too small for robust single-peak SRP.
- **AEC:** speex_mdf is the linear reference. pbfdaf_vss needs the two-path filter before it is a candidate. AEC3-style
  suppression should be judged on near-end preservation, not ERLE.
- **Data:** real multi-mic echo recordings on the PTL 358H remain the main gap (protocol §7).

## Not done in this round

- AEC M sweep (uca4 / uca8 / ula6 exist in syn_bench_aec, but the configs use uca6 only) and R = 2.
- Parameter tuning on `syn_dev_*` (protocol §1.2). All numbers are default parameters.
- AECMOS and P.808 DNSMOS.

## Full tables

Generated by `python scripts/w3_report.py results/w3`.

### NS

| run | manifest | n | si_sdr_in | si_sdr_i | pesq_wb_in | pesq_wb | estoi | dnsmos_ovrl_in | dnsmos_ovrl | dnsmos_ovrl_delta | dnsmos_sig | dnsmos_bak | lsd_hb | alg_latency_ms | us_p99 | rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ns_lsa_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 1.8 (1.8) | 0.441 (0.400) | 2.4 (2.4) | 3.0 (3.1) | – | 10.0 (10.0) | 17.4 (18.6) | 0.001 (0.001) |
| ns_omlsa_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 2.0 (1.9) | 0.580 (0.592) | 2.5 (2.5) | 3.4 (3.4) | – | 10.0 (10.0) | 41.8 (43.4) | 0.004 (0.004) |
| ns_speex_ns_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 1.9 (1.9) | 0.461 (0.417) | 2.4 (2.5) | 3.2 (3.3) | – | 10.0 (10.0) | 34.3 (30.0) | 0.001 (0.001) |
| ns_webrtc_ns_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 1.9 (1.8) | 0.469 (0.468) | 2.4 (2.4) | 3.2 (3.3) | – | 6.0 (6.0) | 11.1 (11.4) | 0.001 (0.001) |
| ns_wiener_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | 1.4 (1.4) | 1.9 (1.8) | 0.544 (0.517) | 2.5 (2.5) | 3.3 (3.4) | – | 10.0 (10.0) | 17.8 (18.6) | 0.001 (0.001) |
| ns_lsa_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 1.8 (1.8) | 0.237 (0.236) | 2.4 (2.4) | 3.1 (3.1) | – | 10.0 (10.0) | 18.4 (19.7) | 0.001 (0.002) |
| ns_omlsa_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 1.8 (1.8) | 0.298 (0.296) | 2.4 (2.4) | 3.2 (3.3) | – | 10.0 (10.0) | 42.3 (44.1) | 0.004 (0.004) |
| ns_speex_ns_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 1.7 (1.7) | 0.177 (0.171) | 2.3 (2.3) | 3.2 (3.3) | – | 10.0 (10.0) | 43.8 (40.1) | 0.001 (0.001) |
| ns_webrtc_ns_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 1.8 (1.8) | 0.286 (0.286) | 2.4 (2.4) | 3.3 (3.4) | – | 6.0 (6.0) | 12.2 (12.4) | 0.001 (0.001) |
| ns_wiener_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | 1.5 (1.6) | 1.8 (1.8) | 0.280 (0.280) | 2.4 (2.4) | 3.2 (3.3) | – | 10.0 (10.0) | 18.7 (19.9) | 0.001 (0.002) |
| ns_lsa_dns5hs | dns5_dev_test_headset | 641 | – | – | – | – | – | 2.3 (2.3) | 2.4 (2.4) | 0.078 (0.042) | 3.2 (3.3) | 2.9 (2.9) | – | 10.0 (10.0) | 49.1 (50.8) | 0.004 (0.004) |
| ns_omlsa_dns5hs | dns5_dev_test_headset | 641 | – | – | – | – | – | 2.3 (2.3) | 2.4 (2.4) | 0.097 (0.047) | 3.2 (3.3) | 2.9 (3.0) | – | 10.0 (10.0) | 123.7 (135.0) | 0.011 (0.012) |
| ns_speex_ns_dns5hs | dns5_dev_test_headset | 641 | – | – | – | – | – | 2.3 (2.3) | 2.4 (2.4) | 0.096 (0.057) | 3.2 (3.3) | 2.9 (3.0) | – | 10.0 (10.0) | 99.9 (96.6) | 0.003 (0.003) |
| ns_webrtc_ns_dns5hs | dns5_dev_test_headset | 641 | – | – | – | – | – | 2.3 (2.3) | 2.4 (2.4) | 0.081 (0.053) | 3.1 (3.2) | 3.0 (3.1) | – | 7.0 (7.0) | 17.4 (18.1) | 0.001 (0.002) |
| ns_wiener_dns5hs | dns5_dev_test_headset | 641 | – | – | – | – | – | 2.3 (2.3) | 2.4 (2.4) | 0.075 (0.039) | 3.2 (3.3) | 2.9 (3.0) | – | 10.0 (10.0) | 50.1 (50.8) | 0.004 (0.004) |
| ns_lsa_dns5sp | dns5_dev_test_speakerphone | 600 | – | – | – | – | – | 2.2 (2.2) | 2.3 (2.3) | 0.115 (0.061) | 3.3 (3.4) | 2.6 (2.6) | – | 10.0 (10.0) | 53.9 (54.9) | 0.004 (0.004) |
| ns_omlsa_dns5sp | dns5_dev_test_speakerphone | 600 | – | – | – | – | – | 2.2 (2.2) | 2.4 (2.3) | 0.122 (0.062) | 3.2 (3.4) | 2.6 (2.6) | – | 10.0 (10.0) | 128.6 (136.2) | 0.011 (0.011) |
| ns_speex_ns_dns5sp | dns5_dev_test_speakerphone | 600 | – | – | – | – | – | 2.2 (2.2) | 2.3 (2.3) | 0.117 (0.078) | 3.2 (3.4) | 2.6 (2.6) | – | 10.0 (10.0) | 72.9 (64.8) | 0.003 (0.003) |
| ns_webrtc_ns_dns5sp | dns5_dev_test_speakerphone | 600 | – | – | – | – | – | 2.2 (2.2) | 2.4 (2.3) | 0.124 (0.089) | 3.2 (3.3) | 2.7 (2.7) | – | 7.0 (7.0) | 17.2 (18.3) | 0.001 (0.002) |
| ns_wiener_dns5sp | dns5_dev_test_speakerphone | 600 | – | – | – | – | – | 2.2 (2.2) | 2.3 (2.3) | 0.106 (0.059) | 3.2 (3.4) | 2.6 (2.6) | – | 10.0 (10.0) | 54.4 (54.6) | 0.004 (0.004) |
| ns_lsa_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 2.2 (1.9) | 1.1 (1.1) | 1.3 (1.2) | 0.552 (0.561) | 1.4 (1.4) | 1.8 (1.7) | 0.320 (0.310) | 2.3 (2.3) | 3.0 (3.1) | – | 10.0 (10.0) | 18.0 (18.6) | 0.001 (0.001) |
| ns_omlsa_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 2.4 (2.0) | 1.1 (1.1) | 1.3 (1.2) | 0.551 (0.559) | 1.4 (1.4) | 1.9 (1.8) | 0.448 (0.453) | 2.4 (2.4) | 3.3 (3.4) | – | 10.0 (10.0) | 41.8 (43.0) | 0.004 (0.004) |
| ns_speex_ns_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 0.925 (0.931) | 1.1 (1.1) | 1.2 (1.1) | 0.523 (0.536) | 1.4 (1.4) | 1.8 (1.7) | 0.315 (0.300) | 2.3 (2.3) | 3.1 (3.2) | – | 10.0 (10.0) | 33.0 (30.4) | 0.001 (0.001) |
| ns_webrtc_ns_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | -0.092 (-0.419) | 1.1 (1.1) | 1.2 (1.2) | 0.526 (0.545) | 1.4 (1.4) | 1.9 (1.8) | 0.426 (0.451) | 2.4 (2.4) | 3.3 (3.4) | – | 6.0 (6.0) | 13.6 (12.3) | 0.001 (0.001) |
| ns_wiener_realman16k | realman_test_sub6_16k | 350 | -6.8 (-6.1) | 2.4 (2.0) | 1.1 (1.1) | 1.3 (1.2) | 0.554 (0.564) | 1.4 (1.4) | 1.8 (1.8) | 0.408 (0.393) | 2.4 (2.4) | 3.2 (3.3) | – | 10.0 (10.0) | 21.7 (19.5) | 0.002 (0.002) |
| ns_lsa_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 3.8 (3.4) | 1.2 (1.1) | 1.4 (1.3) | 0.656 (0.656) | 1.3 (1.1) | 1.8 (1.8) | 0.506 (0.362) | 2.4 (2.6) | 2.1 (2.0) | – | 10.0 (10.0) | 18.4 (19.4) | 0.001 (0.001) |
| ns_omlsa_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 3.9 (3.5) | 1.2 (1.1) | 1.5 (1.4) | 0.656 (0.654) | 1.3 (1.1) | 2.0 (2.0) | 0.677 (0.688) | 2.6 (2.9) | 2.4 (2.4) | – | 10.0 (10.0) | 43.9 (46.4) | 0.004 (0.004) |
| ns_speex_ns_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 3.2 (2.9) | 1.2 (1.1) | 1.4 (1.3) | 0.648 (0.650) | 1.3 (1.1) | 1.9 (1.9) | 0.523 (0.391) | 2.4 (2.6) | 2.1 (2.0) | – | 10.0 (10.0) | 16.3 (11.6) | 0.001 (0.001) |
| ns_webrtc_ns_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 1.0 (0.9) | 1.2 (1.1) | 1.5 (1.4) | 0.631 (0.636) | 1.3 (1.1) | 2.0 (2.0) | 0.631 (0.548) | 2.5 (2.9) | 2.3 (2.3) | – | 6.0 (6.0) | 12.0 (12.1) | 0.001 (0.001) |
| ns_wiener_synenh16k | syn_bench_enh_16k | 128 | 2.7 (3.1) | 3.9 (3.6) | 1.2 (1.1) | 1.4 (1.4) | 0.656 (0.654) | 1.3 (1.1) | 1.9 (2.0) | 0.605 (0.599) | 2.5 (2.8) | 2.3 (2.3) | – | 10.0 (10.0) | 21.1 (19.9) | 0.002 (0.001) |
| ns_lsa_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 3.9 (3.4) | 1.2 (1.1) | 1.5 (1.4) | 0.661 (0.664) | 1.4 (1.1) | 1.9 (1.9) | 0.505 (0.457) | 2.4 (2.7) | 2.2 (2.0) | 0.013 (0.007) | 10.0 (10.0) | 64.7 (68.7) | 0.003 (0.004) |
| ns_omlsa_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 4.1 (3.5) | 1.2 (1.1) | 1.5 (1.4) | 0.660 (0.661) | 1.4 (1.1) | 2.1 (2.2) | 0.658 (0.639) | 2.6 (2.9) | 2.5 (2.6) | 0.013 (0.007) | 10.0 (10.0) | 139.3 (148.3) | 0.011 (0.011) |
| ns_speex_ns_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 3.3 (2.7) | 1.2 (1.1) | 1.4 (1.3) | 0.653 (0.657) | 1.4 (1.1) | 1.9 (1.8) | 0.462 (0.353) | 2.4 (2.6) | 2.1 (2.0) | 0.016 (0.012) | 10.0 (10.0) | 107.6 (115.4) | 0.003 (0.003) |
| ns_webrtc_ns_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 2.0 (1.5) | 1.2 (1.1) | 1.5 (1.4) | 0.636 (0.645) | 1.4 (1.1) | 1.9 (2.0) | 0.542 (0.502) | 2.5 (2.8) | 2.3 (2.4) | 2.0 (2.0) | 7.0 (7.0) | 17.5 (18.7) | 0.001 (0.002) |
| ns_wiener_synenh48k | syn_bench_enh_48k | 128 | 2.8 (3.0) | 4.1 (3.5) | 1.2 (1.1) | 1.5 (1.4) | 0.661 (0.666) | 1.4 (1.1) | 2.0 (2.0) | 0.584 (0.550) | 2.6 (2.9) | 2.3 (2.4) | 0.013 (0.007) | 10.0 (10.0) | 65.1 (69.6) | 0.003 (0.004) |

### DOA

| run | manifest | n | doa_mae_deg | doa_median_deg | doa_acc10 | doa_acc20 | doa_recall | doa_precision | us_p99 | rtf |
|---|---|---|---|---|---|---|---|---|---|---|
| doa_gcc_phat_locata_b2 | locata_dev_benchmark2 | 11 | 6.1 (4.8) | 3.6 (2.6) | 0.834 (0.946) | 0.948 (0.955) | 0.788 (0.867) | 0.944 (0.955) | 987.0 (883.1) | 0.014 (0.012) |
| doa_srp_phat_locata_b2 | locata_dev_benchmark2 | 11 | 4.0 (4.1) | 2.9 (2.2) | 0.932 (0.957) | 0.985 (0.990) | 0.818 (0.977) | 0.981 (0.983) | 1054.7 (895.9) | 0.014 (0.012) |
| doa_gcc_phat_locata_dicit | locata_dev_dicit | 11 | 5.6 (5.4) | 3.2 (2.9) | 0.858 (0.909) | 0.940 (0.950) | 0.780 (0.873) | 0.936 (0.950) | 364.7 (416.3) | 0.006 (0.007) |
| doa_srp_phat_locata_dicit | locata_dev_dicit | 11 | 4.9 (4.0) | 3.5 (2.9) | 0.885 (0.955) | 0.962 (0.981) | 0.796 (0.890) | 0.958 (0.979) | 669.4 (402.4) | 0.009 (0.006) |
| doa_gcc_phat_realman16k | realman_test_sub6_16k | 350 | 27.6 (12.3) | 21.4 (2.6) | 0.597 (0.738) | 0.659 (0.823) | 0.659 (0.823) | 0.659 (0.823) | 126.7 (127.8) | 0.002 (0.002) |
| doa_srp_phat_realman16k | realman_test_sub6_16k | 350 | 25.1 (9.6) | 19.5 (2.6) | 0.698 (0.898) | 0.721 (0.911) | 0.721 (0.911) | 0.721 (0.911) | 136.8 (128.5) | 0.002 (0.002) |
| doa_gcc_phat_starss23speech | starss23_mic_eval_speech | 73 | 40.9 (30.2) | 35.1 (18.0) | 0.401 (0.293) | 0.532 (0.570) | 0.481 (0.498) | 0.532 (0.570) | 61.2 (64.6) | 0.001 (0.001) |
| doa_srp_phat_starss23speech | starss23_mic_eval_speech | 73 | 39.9 (27.9) | 34.3 (13.0) | 0.452 (0.445) | 0.584 (0.647) | 0.526 (0.550) | 0.584 (0.647) | 59.8 (62.4) | 0.001 (0.001) |
| doa_gcc_phat_synenh16k | syn_bench_enh_16k | 128 | 28.0 (11.9) | 24.8 (4.1) | 0.630 (0.749) | 0.714 (0.880) | 0.714 (0.880) | 0.714 (0.880) | 100.5 (96.4) | 0.002 (0.002) |
| doa_srp_phat_synenh16k | syn_bench_enh_16k | 128 | 25.0 (9.2) | 18.7 (3.2) | 0.725 (0.886) | 0.784 (0.938) | 0.784 (0.938) | 0.784 (0.938) | 100.0 (94.8) | 0.002 (0.002) |

### BF

| run | manifest | n | nr_db | sdi_db | snr_gain | si_sdr_i | pesq_wb | estoi | dnsmos_ovrl | dnsmos_ovrl_delta | dnsmos_sig | dnsmos_bak | wng_db | alg_latency_ms | us_p99 | rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf_das_estimated_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.5 (1.5) | 0.085 (0.071) | 2.0 (2.1) | 2.3 (2.3) | 9.0 (9.0) | 10.0 (10.0) | 21.3 (16.0) | 0.002 (0.001) |
| bf_mvdr_estimated_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.7 (1.7) | 0.316 (0.333) | 2.3 (2.4) | 2.9 (3.0) | 5.2 (5.4) | 10.0 (10.0) | 108.1 (118.1) | 0.010 (0.011) |
| bf_mvdr_rtf_estimated_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.6 (1.6) | 0.169 (0.163) | 2.1 (2.2) | 2.6 (2.6) | -2.0 (-1.7) | 10.0 (10.0) | 257.0 (239.9) | 0.021 (0.023) |
| bf_mvdr_souden_estimated_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.3 (1.3) | -0.090 (-0.126) | 1.7 (1.7) | 2.6 (2.7) | -0.665 (-0.583) | 10.0 (10.0) | 309.3 (331.7) | 0.028 (0.031) |
| bf_sd_estimated_ami | ami_es2008a_array1_min2s | 82 | – | – | – | – | – | – | 1.8 (1.8) | 0.369 (0.412) | 2.4 (2.4) | 2.9 (3.0) | 7.1 (7.2) | 10.0 (10.0) | 17.5 (16.3) | 0.001 (0.001) |
| bf_das_estimated_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.5 (1.5) | -0.047 (-0.043) | 2.2 (2.2) | 2.5 (2.5) | 8.5 (8.5) | 10.0 (10.0) | 15.0 (15.9) | 0.001 (0.001) |
| bf_mvdr_estimated_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.5 (1.5) | -0.060 (-0.056) | 2.2 (2.2) | 2.6 (2.6) | 5.0 (4.9) | 10.0 (10.0) | 87.4 (96.2) | 0.008 (0.009) |
| bf_mvdr_rtf_estimated_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.6 (1.6) | 0.098 (0.090) | 2.3 (2.3) | 2.9 (3.0) | -3.2 (-3.2) | 10.0 (10.0) | 182.9 (196.2) | 0.017 (0.019) |
| bf_mvdr_souden_estimated_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.3 (1.3) | -0.214 (-0.202) | 1.8 (1.8) | 2.8 (2.9) | -1.8 (-1.8) | 10.0 (10.0) | 224.7 (246.5) | 0.021 (0.024) |
| bf_sd_estimated_dipco | dipco_eval_u03_min2s | 1389 | – | – | – | – | – | – | 1.4 (1.4) | -0.108 (-0.111) | 2.1 (2.2) | 2.4 (2.4) | 3.7 (3.7) | 10.0 (10.0) | 14.6 (15.7) | 0.001 (0.001) |
| bf_das_estimated_realman16k | realman_test_sub6_16k | 350 | 0.408 (0.075) | -15.0 (-15.0) | 0.316 (0.227) | 0.131 (0.216) | 1.2 (1.1) | 0.572 (0.601) | 1.5 (1.3) | 0.021 (0.013) | 2.0 (1.9) | 2.2 (2.2) | 8.5 (8.5) | 10.0 (10.0) | 37.2 (38.6) | 0.003 (0.004) |
| bf_das_oracle_realman16k | realman_test_sub6_16k | 350 | 0.481 (0.092) | -15.6 (-15.6) | 0.523 (0.308) | 0.715 (0.453) | 1.2 (1.1) | 0.610 (0.624) | 1.5 (1.4) | 0.039 (0.024) | 2.1 (1.9) | 2.3 (2.2) | 8.5 (8.5) | 10.0 (10.0) | 38.9 (41.9) | 0.003 (0.004) |
| bf_mpdr_oracle_realman16k | realman_test_sub6_16k | 350 | 8.7 (9.4) | -2.8 (-2.7) | 1.0 (1.1) | 0.682 (0.957) | 1.1 (1.1) | 0.548 (0.565) | 1.5 (1.5) | 0.066 (0.112) | 2.2 (2.2) | 2.8 (2.9) | 2.2 (2.2) | 10.0 (10.0) | 108.7 (116.3) | 0.010 (0.011) |
| bf_mvdr_estimated_realman16k | realman_test_sub6_16k | 350 | 7.8 (8.2) | -4.1 (-4.1) | 2.3 (2.5) | -0.3 (1.5) | 1.2 (1.1) | 0.571 (0.633) | 1.7 (1.6) | 0.228 (0.248) | 2.3 (2.3) | 2.9 (2.9) | 4.1 (4.0) | 10.0 (10.0) | 109.3 (117.9) | 0.010 (0.011) |
| bf_mvdr_oracle_oraclenoise_realman16k | realman_test_sub6_16k | 350 | 9.4 (9.7) | -4.5 (-4.6) | 6.0 (6.0) | 4.4 (4.2) | 1.3 (1.2) | 0.710 (0.741) | 1.8 (1.8) | 0.381 (0.384) | 2.5 (2.4) | 3.0 (3.1) | 5.8 (5.8) | 10.0 (10.0) | 125.2 (125.4) | 0.011 (0.012) |
| bf_mvdr_oracle_realman16k | realman_test_sub6_16k | 350 | 7.9 (8.5) | -4.7 (-4.4) | 3.3 (3.3) | 3.3 (3.1) | 1.2 (1.2) | 0.658 (0.683) | 1.7 (1.7) | 0.274 (0.296) | 2.4 (2.4) | 2.9 (3.0) | 4.1 (4.3) | 10.0 (10.0) | 110.6 (119.7) | 0.010 (0.011) |
| bf_mvdr_rtf_oracle_oraclenoise_realman16k | realman_test_sub6_16k | 350 | 8.1 (4.8) | -8.4 (-8.3) | 7.2 (4.1) | 3.7 (2.5) | 1.3 (1.2) | 0.683 (0.718) | 1.7 (1.6) | 0.289 (0.269) | 2.3 (2.3) | 2.7 (2.6) | 3.9 (4.2) | 10.0 (10.0) | 211.3 (227.7) | 0.020 (0.021) |
| bf_mvdr_rtf_oracle_realman16k | realman_test_sub6_16k | 350 | 5.5 (3.3) | -8.5 (-8.5) | 4.4 (2.5) | 1.9 (1.4) | 1.2 (1.1) | 0.607 (0.621) | 1.7 (1.6) | 0.272 (0.257) | 2.3 (2.2) | 2.8 (2.8) | 0.106 (0.218) | 10.0 (10.0) | 202.2 (215.1) | 0.019 (0.020) |
| bf_mvdr_souden_oracle_realman16k | realman_test_sub6_16k | 350 | -7.2 (-4.7) | 1.8 (-1.4) | -2.4 (-0.7) | -8.9 (-5.5) | 1.1 (1.1) | 0.567 (0.589) | 1.4 (1.3) | -0.043 (-0.041) | 1.8 (1.7) | 2.5 (2.5) | 0.669 (0.771) | 10.0 (10.0) | 249.0 (264.8) | 0.023 (0.026) |
| bf_sd_estimated_realman16k | realman_test_sub6_16k | 350 | 1.0 (1.1) | -3.0 (-3.3) | -0.295 (-0.327) | -2.5 (0.2) | 1.2 (1.1) | 0.616 (0.694) | 1.6 (1.6) | 0.202 (0.189) | 2.3 (2.2) | 2.6 (2.6) | 5.6 (5.5) | 10.0 (10.0) | 36.8 (38.7) | 0.003 (0.004) |
| bf_sd_oracle_realman16k | realman_test_sub6_16k | 350 | 1.1 (1.2) | -3.5 (-3.8) | 0.488 (0.117) | 1.6 (1.6) | 1.2 (1.2) | 0.704 (0.738) | 1.7 (1.7) | 0.290 (0.260) | 2.4 (2.3) | 2.7 (2.7) | 5.6 (5.5) | 10.0 (10.0) | 57.8 (41.5) | 0.004 (0.004) |
| bf_das_estimated_synenh16k | syn_bench_enh_16k | 128 | 0.725 (0.311) | -8.2 (-8.0) | -0.143 (-0.240) | -2.4 (-1.6) | 1.2 (1.2) | 0.595 (0.599) | 1.4 (1.1) | 0.053 (0.012) | 1.7 (1.3) | 1.4 (1.2) | 7.7 (7.8) | 10.0 (10.0) | 33.0 (33.9) | 0.003 (0.003) |
| bf_das_oracle_synenh16k | syn_bench_enh_16k | 128 | 0.969 (0.310) | -9.6 (-9.0) | 0.391 (-0.057) | -1.2 (-1.2) | 1.3 (1.2) | 0.626 (0.627) | 1.4 (1.2) | 0.093 (0.025) | 1.8 (1.3) | 1.5 (1.2) | 7.7 (7.8) | 10.0 (10.0) | 36.0 (33.7) | 0.003 (0.003) |
| bf_mpdr_oracle_synenh16k | syn_bench_enh_16k | 128 | 3.4 (2.5) | -4.9 (-4.7) | 0.009 (-0.627) | -3.7 (-3.9) | 1.2 (1.2) | 0.605 (0.604) | 1.5 (1.2) | 0.196 (0.041) | 2.0 (1.4) | 1.6 (1.2) | 2.1 (2.3) | 10.0 (10.0) | 95.2 (96.9) | 0.008 (0.009) |
| bf_mvdr_estimated_synenh16k | syn_bench_enh_16k | 128 | 2.8 (2.2) | -4.8 (-5.1) | -0.198 (-0.096) | -5.0 (-3.2) | 1.2 (1.2) | 0.577 (0.602) | 1.6 (1.2) | 0.250 (0.046) | 2.0 (1.7) | 1.7 (1.3) | 2.7 (3.1) | 10.0 (10.0) | 97.3 (94.5) | 0.009 (0.009) |
| bf_mvdr_oracle_oraclenoise_synenh16k | syn_bench_enh_16k | 128 | 4.0 (2.9) | -6.4 (-5.9) | 2.5 (1.7) | -1.2 (-1.4) | 1.3 (1.3) | 0.674 (0.677) | 1.9 (1.8) | 0.522 (0.334) | 2.4 (2.7) | 2.0 (1.8) | 4.4 (4.5) | 10.0 (10.0) | 104.0 (103.0) | 0.009 (0.009) |
| bf_mvdr_oracle_synenh16k | syn_bench_enh_16k | 128 | 3.6 (2.5) | -6.3 (-6.1) | 1.8 (0.9) | -1.7 (-1.8) | 1.3 (1.3) | 0.650 (0.652) | 1.8 (1.6) | 0.425 (0.256) | 2.3 (2.2) | 1.8 (1.6) | 3.0 (3.5) | 10.0 (10.0) | 98.0 (94.4) | 0.009 (0.008) |
| bf_mvdr_rtf_oracle_oraclenoise_synenh16k | syn_bench_enh_16k | 128 | 9.0 (8.0) | -8.3 (-7.5) | 8.0 (6.9) | 2.2 (1.9) | 1.5 (1.4) | 0.686 (0.696) | 1.9 (2.0) | 0.600 (0.470) | 2.6 (3.0) | 2.1 (2.0) | 2.5 (2.9) | 10.0 (10.0) | 180.4 (180.5) | 0.017 (0.016) |
| bf_mvdr_rtf_oracle_synenh16k | syn_bench_enh_16k | 128 | 2.0 (1.2) | -7.8 (-7.4) | 0.915 (0.283) | -1.4 (-1.4) | 1.2 (1.2) | 0.617 (0.625) | 1.6 (1.2) | 0.231 (0.043) | 2.0 (1.3) | 1.7 (1.2) | -4.1 (-3.7) | 10.0 (10.0) | 174.6 (175.9) | 0.016 (0.016) |
| bf_mvdr_souden_oracle_synenh16k | syn_bench_enh_16k | 128 | -7.7 (-4.4) | -2.9 (-6.0) | -7.3 (-5.5) | -11.0 (-7.2) | 1.2 (1.1) | 0.625 (0.624) | 1.5 (1.2) | 0.168 (0.033) | 1.8 (1.4) | 1.8 (1.4) | -0.976 (-0.432) | 10.0 (10.0) | 197.1 (194.8) | 0.018 (0.016) |
| bf_sd_estimated_synenh16k | syn_bench_enh_16k | 128 | 3.1 (2.7) | -4.6 (-4.7) | -0.112 (0.294) | -5.6 (-2.8) | 1.3 (1.2) | 0.576 (0.610) | 1.7 (1.3) | 0.373 (0.135) | 2.2 (1.9) | 1.8 (1.4) | 4.3 (4.2) | 10.0 (10.0) | 33.1 (34.3) | 0.003 (0.003) |
| bf_sd_oracle_synenh16k | syn_bench_enh_16k | 128 | 3.9 (3.3) | -5.9 (-5.3) | 2.1 (1.8) | -1.7 (-1.9) | 1.3 (1.2) | 0.647 (0.651) | 1.9 (2.0) | 0.583 (0.405) | 2.6 (2.9) | 2.0 (1.9) | 4.3 (4.2) | 10.0 (10.0) | 32.8 (34.3) | 0.003 (0.003) |
| bf_das_estimated_synenh48k | syn_bench_enh_48k | 128 | 0.745 (0.302) | -8.5 (-8.6) | -0.092 (-0.237) | -2.2 (-1.6) | 1.2 (1.1) | 0.598 (0.614) | 1.5 (1.1) | 0.064 (0.012) | 1.8 (1.3) | 1.5 (1.2) | 7.7 (7.8) | 10.0 (10.0) | 110.0 (112.6) | 0.010 (0.010) |
| bf_das_oracle_synenh48k | syn_bench_enh_48k | 128 | 0.969 (0.333) | -9.9 (-9.8) | 0.407 (-0.003) | -1.1 (-1.0) | 1.3 (1.2) | 0.631 (0.635) | 1.5 (1.2) | 0.100 (0.021) | 1.9 (1.4) | 1.6 (1.2) | 7.7 (7.8) | 10.0 (10.0) | 112.8 (116.9) | 0.010 (0.010) |
| bf_mpdr_oracle_synenh48k | syn_bench_enh_48k | 128 | 3.4 (2.8) | -5.1 (-4.7) | 0.059 (-0.498) | -3.5 (-3.9) | 1.2 (1.2) | 0.611 (0.613) | 1.6 (1.2) | 0.192 (0.054) | 2.1 (1.5) | 1.7 (1.3) | 4.1 (4.3) | 10.0 (10.0) | 281.9 (287.3) | 0.026 (0.027) |
| bf_mvdr_estimated_synenh48k | syn_bench_enh_48k | 128 | 2.8 (2.5) | -4.7 (-4.9) | -0.312 (0.104) | -5.3 (-3.2) | 1.3 (1.2) | 0.580 (0.602) | 1.7 (1.2) | 0.251 (0.073) | 2.1 (1.6) | 1.8 (1.3) | 4.3 (4.9) | 10.0 (10.0) | 290.6 (290.8) | 0.027 (0.026) |
| bf_mvdr_oracle_oraclenoise_synenh48k | syn_bench_enh_48k | 128 | 4.0 (3.2) | -6.6 (-5.9) | 2.5 (1.9) | -1.1 (-1.6) | 1.4 (1.3) | 0.677 (0.682) | 1.9 (2.0) | 0.548 (0.471) | 2.6 (2.9) | 2.1 (2.0) | 5.4 (5.7) | 10.0 (10.0) | 311.5 (314.2) | 0.029 (0.027) |
| bf_mvdr_oracle_synenh48k | syn_bench_enh_48k | 128 | 3.5 (2.9) | -6.4 (-6.0) | 1.8 (1.2) | -1.6 (-1.9) | 1.3 (1.2) | 0.655 (0.654) | 1.8 (1.7) | 0.439 (0.338) | 2.4 (2.6) | 2.0 (1.8) | 4.3 (4.9) | 10.0 (10.0) | 288.2 (291.4) | 0.027 (0.024) |
| bf_mvdr_rtf_oracle_oraclenoise_synenh48k | syn_bench_enh_48k | 128 | 9.4 (8.7) | -8.5 (-7.9) | 8.5 (7.6) | 2.5 (1.8) | 1.5 (1.4) | 0.690 (0.694) | 2.0 (2.1) | 0.610 (0.510) | 2.7 (3.1) | 2.2 (2.3) | 1.1 (0.7) | 10.0 (10.0) | 564.4 (549.8) | 0.051 (0.049) |
| bf_mvdr_rtf_oracle_synenh48k | syn_bench_enh_48k | 128 | 2.1 (1.0) | -7.9 (-7.4) | 1.1 (0.1) | -1.3 (-1.4) | 1.3 (1.2) | 0.623 (0.622) | 1.6 (1.2) | 0.193 (0.030) | 2.0 (1.4) | 1.7 (1.3) | -3.2 (-2.1) | 10.0 (10.0) | 528.9 (505.3) | 0.048 (0.047) |
| bf_mvdr_souden_oracle_synenh48k | syn_bench_enh_48k | 128 | -8.4 (-4.2) | -1.4 (-5.5) | -6.5 (-4.9) | -12.1 (-8.2) | 1.1 (1.1) | 0.627 (0.632) | 1.5 (1.1) | 0.088 (0.022) | 1.8 (1.3) | 1.8 (1.3) | -0.496 (-0.316) | 10.0 (10.0) | 600.9 (607.3) | 0.055 (0.053) |
| bf_sd_estimated_synenh48k | syn_bench_enh_48k | 128 | 3.2 (3.0) | -4.7 (-4.7) | -0.146 (0.545) | -5.7 (-2.7) | 1.3 (1.2) | 0.580 (0.615) | 1.8 (1.4) | 0.365 (0.153) | 2.3 (1.9) | 1.9 (1.4) | 6.5 (6.6) | 10.0 (10.0) | 110.2 (114.8) | 0.010 (0.011) |
| bf_sd_oracle_synenh48k | syn_bench_enh_48k | 128 | 4.1 (3.7) | -6.1 (-5.8) | 2.3 (2.0) | -1.4 (-1.9) | 1.3 (1.2) | 0.657 (0.659) | 2.0 (2.0) | 0.574 (0.460) | 2.6 (3.1) | 2.1 (2.1) | 6.5 (6.6) | 10.0 (10.0) | 110.4 (114.5) | 0.010 (0.011) |

### AEC

| run | manifest | n | erle_mean | near_si_sdr_mean | near_si_sdr_dt | erle_double_talk | conv_time_s | conv_time_proxy_s | reconv_time_s | dnsmos_ovrl_in | dnsmos_ovrl | alg_latency_ms | us_p99 | rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aec_pbfdaf_vss_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 2.5 (3.7) | – | – | – | – | 1.8 (1.1) | – | 2.3 (2.4) | 1.9 (1.9) | 0.000 (0.000) | 61.0 (63.8) | 0.006 (0.006) |
| aec_speex_mdf_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 5.8 (6.6) | – | – | – | – | 2.0 (0.2) | – | 2.3 (2.4) | 1.9 (1.7) | 0.000 (0.000) | 20.9 (21.6) | 0.002 (0.002) |
| aec_webrtc_aec3_aecc22_16k_aligned | aecc_test_icassp2022_16k | 32 | 17.9 (15.2) | – | – | – | – | 2.3 (1.4) | – | 2.3 (2.4) | 1.9 (1.8) | 8.0 (8.0) | 155.4 (67.0) | 0.007 (0.005) |
| aec_pbfdaf_vss_smard16k | smard_uca_sub6_16k | 24 | 8.9 (8.7) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.8 (1.6) | 0.000 (0.000) | 337.9 (364.6) | 0.031 (0.033) |
| aec_speex_mdf_smard16k | smard_uca_sub6_16k | 24 | 11.2 (11.2) | – | – | – | – | 1.7 (1.6) | – | 2.6 (2.7) | 2.0 (2.0) | 0.000 (0.000) | 111.3 (118.1) | 0.010 (0.010) |
| aec_webrtc_aec3_smard16k | smard_uca_sub6_16k | 24 | 32.6 (29.7) | – | – | – | – | 0.442 (0.350) | – | 2.6 (2.7) | 2.2 (2.2) | 8.0 (8.0) | 148.6 (160.1) | 0.011 (0.012) |
| aec_pbfdaf_vss_smard48k | smard_uca_sub6_48k | 24 | 8.9 (8.7) | – | – | – | – | 0.000 (0.000) | – | 2.6 (2.7) | 1.8 (1.7) | 0.000 (0.000) | 1180.8 (1263.1) | 0.106 (0.113) |
| aec_speex_mdf_smard48k | smard_uca_sub6_48k | 24 | 10.7 (11.0) | – | – | – | – | 2.0 (2.2) | – | 2.6 (2.7) | 2.1 (2.1) | 0.000 (0.000) | 368.8 (398.2) | 0.033 (0.035) |
| aec_webrtc_aec3_smard48k | smard_uca_sub6_48k | 24 | 32.4 (30.1) | – | – | – | – | 0.279 (0.100) | – | 2.6 (2.7) | 2.2 (2.2) | 9.0 (9.0) | 188.4 (208.0) | 0.014 (0.016) |
| aec_pbfdaf_vss_synaec16k | syn_bench_aec_16k | 32 | 13.5 (14.0) | 14.2 (14.3) | 13.8 (14.2) | 13.8 (14.7) | 2.6 (2.7) | 1.8 (1.6) | 1.3 (1.4) | 2.8 (2.9) | 1.7 (1.6) | 0.000 (0.000) | 437.4 (366.6) | 0.031 (0.030) |
| aec_speex_mdf_synaec16k | syn_bench_aec_16k | 32 | 15.5 (15.6) | 9.5 (10.4) | 9.4 (10.4) | – | – | 1.7 (1.3) | – | 2.8 (2.9) | 1.7 (1.5) | 0.000 (0.000) | 105.6 (104.5) | 0.009 (0.009) |
| aec_webrtc_aec3_synaec16k | syn_bench_aec_16k | 32 | 28.8 (28.5) | 2.3 (2.6) | 1.7 (2.5) | – | – | 0.244 (0.150) | – | 2.8 (2.9) | 1.8 (1.9) | 8.0 (8.0) | 238.5 (171.2) | 0.013 (0.013) |
| aec_pbfdaf_vss_synaec48k | syn_bench_aec_48k | 32 | 15.1 (14.9) | 14.6 (13.6) | 14.2 (12.7) | 14.0 (15.6) | 2.6 (2.7) | 2.0 (1.8) | 1.4 (1.2) | 2.8 (2.9) | 1.6 (1.4) | 0.000 (0.000) | 1142.9 (1271.8) | 0.105 (0.103) |
| aec_speex_mdf_synaec48k | syn_bench_aec_48k | 32 | 16.2 (16.0) | 8.1 (8.8) | 8.1 (8.9) | – | – | 2.1 (2.2) | – | 2.8 (2.9) | 1.8 (1.8) | 0.000 (0.000) | 354.2 (357.6) | 0.032 (0.031) |
| aec_webrtc_aec3_synaec48k | syn_bench_aec_48k | 32 | 29.4 (28.7) | 3.0 (3.7) | 2.5 (3.2) | – | – | 0.263 (0.200) | – | 2.8 (2.9) | 1.8 (1.8) | 9.0 (9.0) | 268.7 (216.4) | 0.016 (0.015) |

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
| doa_srp_phat_synenh16k | syn_bench_enh_16k | uca4_r4.63cm | 32 | 43.7 (10.1) | 42.1 (6.4) | 0.644 (0.824) | 0.668 (0.894) | 0.668 (0.894) | 0.668 (0.894) | 39.6 (43.0) | 0.001 (0.001) |
| doa_srp_phat_synenh16k | syn_bench_enh_16k | uca6_r4.63cm | 32 | 16.5 (9.6) | 5.7 (3.0) | 0.808 (0.918) | 0.847 (0.935) | 0.847 (0.935) | 0.847 (0.935) | 105.3 (99.4) | 0.002 (0.002) |
| doa_srp_phat_synenh16k | syn_bench_enh_16k | uca8_r4.63cm | 32 | 23.5 (8.9) | 14.6 (2.5) | 0.742 (0.831) | 0.781 (0.921) | 0.781 (0.921) | 0.781 (0.921) | 170.0 (185.7) | 0.003 (0.003) |
| doa_srp_phat_synenh16k | syn_bench_enh_16k | ula6_d3.5cm | 32 | 16.4 (8.5) | 12.6 (4.5) | 0.706 (0.892) | 0.839 (0.964) | 0.839 (0.964) | 0.839 (0.964) | 85.3 (76.8) | 0.002 (0.001) |

#### BF

| run | manifest | g_array | n | nr_db | sdi_db | snr_gain | si_sdr_i | pesq_wb | estoi | dnsmos_ovrl | dnsmos_ovrl_delta | dnsmos_sig | dnsmos_bak | wng_db | alg_latency_ms | us_p99 | rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf_das_oracle_synenh16k | syn_bench_enh_16k | uca4_r4.63cm | 32 | 1.3 (0.5) | -11.4 (-10.9) | 0.927 (0.161) | -0.164 (-0.677) | 1.3 (1.2) | 0.630 (0.613) | 1.6 (1.2) | 0.112 (0.032) | 2.1 (1.4) | 1.7 (1.2) | 6.0 (6.0) | 10.0 (10.0) | 22.9 (24.3) | 0.002 (0.002) |
| bf_das_oracle_synenh16k | syn_bench_enh_16k | uca6_r4.63cm | 32 | 0.834 (0.228) | -9.8 (-9.3) | 0.173 (-0.231) | -1.2 (-1.2) | 1.2 (1.2) | 0.644 (0.635) | 1.3 (1.2) | 0.063 (0.020) | 1.7 (1.3) | 1.4 (1.2) | 7.8 (7.8) | 10.0 (10.0) | 48.6 (35.3) | 0.004 (0.003) |
| bf_das_oracle_synenh16k | syn_bench_enh_16k | uca8_r4.63cm | 32 | 0.840 (0.310) | -9.9 (-9.8) | 0.209 (-0.010) | -1.2 (-1.0) | 1.3 (1.2) | 0.618 (0.644) | 1.4 (1.1) | 0.081 (0.028) | 1.7 (1.2) | 1.4 (1.2) | 9.0 (9.0) | 10.0 (10.0) | 40.8 (43.6) | 0.004 (0.004) |
| bf_das_oracle_synenh16k | syn_bench_enh_16k | ula6_d3.5cm | 32 | 0.888 (0.498) | -7.2 (-6.5) | 0.254 (-0.073) | -2.1 (-1.7) | 1.2 (1.2) | 0.611 (0.632) | 1.4 (1.2) | 0.117 (0.025) | 1.8 (1.3) | 1.5 (1.2) | 7.8 (7.8) | 10.0 (10.0) | 31.7 (33.1) | 0.003 (0.003) |
| bf_mvdr_estimated_synenh16k | syn_bench_enh_16k | uca4_r4.63cm | 32 | 2.4 (2.0) | -4.7 (-4.6) | -1.4 (-0.8) | -6.2 (-3.5) | 1.2 (1.1) | 0.556 (0.603) | 1.6 (1.2) | 0.152 (0.021) | 2.1 (1.6) | 1.7 (1.4) | 2.3 (3.0) | 10.0 (10.0) | 55.0 (58.7) | 0.005 (0.006) |
| bf_mvdr_estimated_synenh16k | syn_bench_enh_16k | uca6_r4.63cm | 32 | 2.9 (2.4) | -5.3 (-5.5) | 0.154 (-0.017) | -4.0 (-2.9) | 1.2 (1.2) | 0.628 (0.628) | 1.6 (1.6) | 0.378 (0.174) | 2.2 (2.1) | 1.7 (1.6) | 3.2 (3.5) | 10.0 (10.0) | 92.4 (98.0) | 0.009 (0.009) |
| bf_mvdr_estimated_synenh16k | syn_bench_enh_16k | uca8_r4.63cm | 32 | 3.9 (3.2) | -4.4 (-4.4) | 0.456 (0.496) | -4.9 (-3.4) | 1.3 (1.2) | 0.569 (0.594) | 1.6 (1.2) | 0.306 (0.041) | 2.0 (1.5) | 1.7 (1.3) | 2.5 (2.8) | 10.0 (10.0) | 159.3 (154.5) | 0.013 (0.014) |
| bf_mvdr_estimated_synenh16k | syn_bench_enh_16k | ula6_d3.5cm | 32 | 2.1 (1.8) | -4.9 (-5.3) | 0.010 (-0.026) | -4.9 (-3.4) | 1.2 (1.2) | 0.555 (0.550) | 1.4 (1.2) | 0.163 (0.022) | 1.8 (1.3) | 1.5 (1.2) | 2.9 (3.2) | 10.0 (10.0) | 82.6 (77.2) | 0.008 (0.007) |
| bf_mvdr_oracle_synenh16k | syn_bench_enh_16k | uca4_r4.63cm | 32 | 3.8 (2.1) | -7.5 (-6.6) | 2.3 (1.0) | -0.4 (-1.2) | 1.3 (1.3) | 0.669 (0.660) | 2.0 (2.0) | 0.472 (0.428) | 2.7 (3.0) | 2.1 (2.1) | 2.7 (3.4) | 10.0 (10.0) | 54.7 (58.8) | 0.005 (0.005) |
| bf_mvdr_oracle_synenh16k | syn_bench_enh_16k | uca6_r4.63cm | 32 | 3.0 (2.6) | -6.1 (-6.1) | 1.0 (0.9) | -2.0 (-2.1) | 1.3 (1.2) | 0.664 (0.646) | 1.7 (1.4) | 0.392 (0.256) | 2.2 (2.1) | 1.7 (1.3) | 3.4 (3.8) | 10.0 (10.0) | 97.1 (99.3) | 0.009 (0.009) |
| bf_mvdr_oracle_synenh16k | syn_bench_enh_16k | uca8_r4.63cm | 32 | 4.3 (3.9) | -5.8 (-5.9) | 2.2 (1.7) | -1.9 (-1.6) | 1.3 (1.3) | 0.645 (0.647) | 1.7 (1.4) | 0.466 (0.220) | 2.2 (1.9) | 1.8 (1.4) | 2.9 (3.6) | 10.0 (10.0) | 153.3 (153.5) | 0.013 (0.015) |
| bf_mvdr_oracle_synenh16k | syn_bench_enh_16k | ula6_d3.5cm | 32 | 3.1 (2.0) | -5.8 (-5.5) | 1.6 (0.6) | -2.4 (-1.9) | 1.3 (1.2) | 0.624 (0.655) | 1.7 (1.4) | 0.369 (0.219) | 2.2 (1.9) | 1.7 (1.5) | 3.0 (3.3) | 10.0 (10.0) | 86.7 (92.3) | 0.008 (0.007) |
| bf_sd_oracle_synenh16k | syn_bench_enh_16k | uca4_r4.63cm | 32 | 3.9 (3.1) | -6.5 (-6.0) | 2.3 (2.0) | -0.9 (-1.2) | 1.3 (1.2) | 0.657 (0.639) | 2.0 (2.1) | 0.535 (0.496) | 2.8 (3.3) | 2.1 (2.1) | 4.3 (4.2) | 10.0 (10.0) | 24.8 (26.8) | 0.002 (0.002) |
| bf_sd_oracle_synenh16k | syn_bench_enh_16k | uca6_r4.63cm | 32 | 3.8 (3.7) | -5.6 (-5.2) | 1.8 (1.6) | -1.8 (-1.8) | 1.3 (1.2) | 0.664 (0.651) | 1.9 (2.0) | 0.647 (0.560) | 2.6 (2.9) | 2.1 (2.0) | 4.7 (4.7) | 10.0 (10.0) | 33.5 (36.2) | 0.003 (0.003) |
| bf_sd_oracle_synenh16k | syn_bench_enh_16k | uca8_r4.63cm | 32 | 4.8 (3.7) | -5.3 (-4.9) | 2.7 (2.3) | -1.8 (-2.3) | 1.3 (1.3) | 0.641 (0.664) | 1.9 (1.8) | 0.664 (0.497) | 2.6 (2.8) | 2.1 (1.9) | 4.4 (4.3) | 10.0 (10.0) | 42.3 (46.1) | 0.004 (0.004) |
| bf_sd_oracle_synenh16k | syn_bench_enh_16k | ula6_d3.5cm | 32 | 3.0 (2.3) | -6.1 (-5.2) | 1.5 (0.8) | -2.2 (-2.2) | 1.3 (1.2) | 0.626 (0.652) | 1.8 (1.5) | 0.485 (0.283) | 2.3 (2.1) | 1.9 (1.5) | 3.7 (3.6) | 10.0 (10.0) | 30.7 (29.4) | 0.003 (0.003) |
