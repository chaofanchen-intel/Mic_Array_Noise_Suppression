# PTL 358H real-array recording protocol

Purpose: one recording session on the real 358H device that (1) checks every conclusion so far drawn from synthetic
data (NS, DoA, BF, AEC 1×1 and M→M, the full chain), and (2) measures what synthetic data cannot: the
render → capture delay, clock drift, loudspeaker distortion and the end-to-end latency of the capture path.

The method is **component recording + digital mixing**: echo, near-end talker, noise and interferer are recorded
one at a time on the fixed device, with fixed gains, and summed afterwards
(`python/mapoc/datasets/device_rec.py`). The mixtures keep the real acoustics, loudspeaker and loopback path, and
still have exact per-component truth, so the same metrics as on synthetic data apply (ERLE, near-end SI-SDR, BF SNR
gain, DoA error). A smaller set of live recordings (everything at once) checks that the mixing does not hide
anything.

## 1. Information needed before recording (hardware / interface owner)

| # | Question | Why it matters |
|---|---|---|
| 1 | Number of microphones, coordinates (mm, CAD) and orientation relative to the screen / chassis | BF / DoA steering; fill `configs/arrays/ptl358h_TEMPLATE.yaml` → `ptl358h.yaml` |
| 2 | Channel order of the capture device (which channel is which mic) | Wrong order silently breaks BF / DoA |
| 3 | Is an echo reference (loopback of what the loudspeakers play) available, and as which channels / device? Post-mixer, post-EQ? | AEC needs the signal actually sent to the loudspeakers |
| 4 | **Do the loopback and the microphones share one clock?** (same codec / SOF pipeline, or a separate device such as USB / Bluetooth audio) | Clock drift is the largest risk found in the stress tests (§6): 50 ppm costs the linear AEC 6 dB ERLE and the post-filter 10 dB; nothing in the chain compensates drift today |
| 5 | Fixed delay between the loopback and the echo at the mics, if the DSP documents it | Can then be used as a calibrated delay (`ref_align fixed`) instead of estimating it |
| 6 | Native sample rate(s) and bit depth of capture and loopback | 16 / 48 kHz decision; resampling in between adds delay |
| 7 | Can the capture-path processing (AGC, NS, AEC, beamforming, DRC in DSP firmware) be switched off? | Mixing assumes plain linear capture; AGC breaks component mixing and the ERLE metric |
| 8 | Number and position of loudspeakers; volume steps and the gain at each step | Multi-channel render (R = 2) and the echo level range |

## 2. Room and set-up

- A quiet room (noise floor as low as available; note it, and the RT60 if known). Doors and windows closed; HVAC
  noise is recorded separately as a noise component, not left running under every take.
- The device on a table in its normal use position (lid angle noted); **nothing moves between the component
  recordings of one session** (device, external loudspeakers, furniture). If something must move, start a new session.
- Near-end talker and interferer: a small full-range loudspeaker (or mouth simulator) at mouth height, pointing at
  the device. Positions are given as azimuth (0° = device front, +90° = device left), elevation and distance from
  the array centre; measure them (tape + protractor is enough, ±5°).
- Suggested positions: near end at 0°, +45°, −60° and 180° at 1 m, and 0° at 0.5 m and 2 m; interferer at +120° and
  −120°, 1.5 m.
- Levels: near-end speech about 60–65 dB(A) at 1 m (normal voice); loudspeaker volume at three steps (quiet,
  typical, loud). Write down every setting.

## 3. Recording settings (fixed for the whole session)

- All capture-path processing off (AGC / NS / AEC / BF); fixed analog and digital gains; record the raw mic channels
  plus the loopback channels in one multichannel WAV (preferred), or the loopback as a second, sample-synchronous
  WAV `<name>_ref.wav`.
- Native rate (48 kHz if available), 24- or 32-bit. No resampling in the recording tool.
- No clipping: peaks below −1 dBFS on every channel (the adapter refuses components with |x| ≥ 0.99). Check the
  loudest take (loud volume step) first.
- 2 s of silence at the start and end of every file.

## 4. What to record

Material: far-end speech from `data/lists/librispeech_test-clean_far_bench_rel.txt`, near-end / interferer speech
from `…_near_bench_rel.txt` and `…_interf_bench_rel.txt` (the same pools as the synthetic sets, so the speech is
comparable), concatenated into long files. Noise files from `data/lists/musan_noise_background_bench.txt` or real
sources.

| Kind | Take | Duration | Count |
|---|---|---|---|
| calibration | silence (noise floor) | 60 s | 1 |
| calibration | device loudspeaker plays a 1 s white-noise burst every 5 s (delay and drift: the delay is measured at the start and the end) | 10 min | 1 |
| calibration | log sweep 50 Hz – 20 kHz from the device loudspeaker, each volume step | 3 × 20 s | 3 |
| echo | device plays far-end speech, nobody talks; mics + loopback | 3 min | per volume step (3) |
| echo | as above with music (optional) | 2 min | 1 |
| near | external loudspeaker plays near-end speech at one position | 2 min | per position (6) |
| interferer | external loudspeaker plays other speech at one position | 2 min | per position (2) |
| noise | ambient room / HVAC | 2 min | 1 |
| noise | babble, keyboard, fan played from a loudspeaker away from the talker positions | 2 min | per type (2–3) |
| live | far-end only (= echo take with the room as it is) | 1 min | per volume step |
| live | double talk: person talks while the device plays far-end speech | 1 min | 3 positions |
| live | double talk + interferer person | 1 min | 2 |
| live | talker walks around the device while talking (moving source) | 1 min | 2 |

About 1 h of recording in total. Each take as one WAV, named `<kind>_<id>.wav` (for example `echo_vol2.wav`,
`near_az045_d100.wav`), plus a line in `session.yaml` (below).

## 5. Session YAML and processing

```yaml
name: ptl358h_rec_s1
array: ptl358h                       # configs/arrays/ptl358h.yaml (filled from §1)
license_class: commercial_ok         # own recordings
runner_fs: [16000, 48000]
capture: {mic_channels: [0, 1, 2, 3], ref_channels: [4, 5], ref_mic: 0, render_ref_source: sof_loopback}
components:
  - {id: echo_vol2, kind: echo, file: rec/echo_vol2.wav, volume: 2}
  - {id: near_az045_d100, kind: near, file: rec/near_az045_d100.wav, az_deg: 45, el_deg: 10, dist_m: 1.0}
  - {id: noise_hvac, kind: noise, file: rec/noise_hvac.wav, noise_type: hvac}
  - {id: interf_az120, kind: interf, file: rec/interf_az120.wav, az_deg: 120, el_deg: 0, dist_m: 1.5}
mix:
  n_items: 96
  seed: 1
  duration_s: 10
  scenarios: [far_st, far_st_then_dt, double_talk, near_only]
  ser_db: [-10, -5, 0, 5]
  snr_db: [10, 20, 30]
  sir_db: [null, 0, 5]
raw:
  - {id: live_dt_az045, file: rec/live_dt_az045.wav, scenario: double_talk, az_deg: 45}
```

The full format is documented at the top of `python/mapoc/datasets/device_rec.py`. Then:

```bash
source .venv/bin/activate && cd python
python -m mapoc.datasets.device_rec /path/to/session/session.yaml          # -> data/manifests/ptl358h_rec_s1_{mix,raw}_{16,48}k.jsonl
python ../scripts/eval_device_recordings.py --manifest ptl358h_rec_s1_mix_16k --run  # key benchmark algorithms, tuned parameters unchanged
python ../scripts/eval_device_recordings.py --manifest ptl358h_rec_s1_raw_16k --tasks aec,doa --run
```

`eval_device_recordings.py` clones the tuned benchmark configs (AEC, full chain, NS, BF, DoA; classical, commercial AI and the ‡
research references) onto the new manifest; AEC and chain runs use the causal streaming render alignment.

## 6. Why the delay and the clock matter (stress-test results, synthetic)

The device-effect stress set `configs/synth/syn_bench_aecx.yaml` (72 items, 1×1, 16 kHz) adds what a real device
puts between the reference and the echo. Mean ERLE over the clip (dB):

| Profile | linear AEC, no alignment | linear AEC, offline alignment | linear AEC, streaming alignment | + post-filter pf (streaming) | WebRTC AEC3 | + DTLN-aec ‡ (streaming) |
|---|---|---|---|---|---|---|
| linear (control) | 14.9 | 14.9 | 14.9 | 21.0 | 28.1 | 27.9 |
| distortion −30 dB | 14.1 | 14.1 | 14.1 | 19.4 | 27.3 | 27.9 |
| distortion −20 dB | 15.8 | 15.8 | 15.8 | 20.5 | 30.4 | 26.9 |
| 250 ms bulk delay | −0.1 | 14.0 | 7.7 | 9.0 | 24.0 | 11.8 |
| 50 ppm clock drift | 9.1 | 9.1 | 9.1 | 11.3 | 28.0 | 27.2 |
| all (−25 dB, 120 ms, 20 ppm) | 0.1 | 12.2 | 6.8 | 17.2 | 26.5 | 20.3 |

- Loudspeaker distortion up to −20 dB is not what limits the linear AEC today (it stays near 15 dB).
- A bulk delay longer than the linear filter disables the linear AEC unless the render is aligned. The streaming
  alignment locks in about 1.2 s and then matches the offline alignment (ERLE over the second half of the clip:
  17.4 / 16.9 / 18.5 / 25.1 against 17.5 / 17.2 / 18.0 / 26.0 dB). The full-clip loss is the start-up lock and the
  AEC re-convergence after it; on a device the delay should be kept across sessions (`ref_align fixed`, from the
  calibration take) and the streaming estimator used to detect changes.
- Clock drift is not compensated by anything in the classical chain. If item 4 of §1 shows separate clocks, a drift
  compensator (asynchronous resampling of the reference driven by a drift estimate) is needed before the classical
  AEC results can transfer. WebRTC AEC3 and the neural RES are robust to it (but AEC3 destroys the near end:
  near-end SI-SDR 1–3 dB).

## 7. Checks on arrival (before any algorithm run)

1. Channel order: tap each mic in turn (or play a click from known directions) and check the arrival order.
2. Clipping and levels: `device_rec` refuses clipped components; also look at the noise floor of the silence take.
3. Loopback: the loopback channel must carry the far-end signal and nothing else (no mic leakage).
4. Delay and drift: from the 10 min noise-burst take, the delay at the start and at the end
   (`gcc_phat_delay` in `python/mapoc/datasets/_common.py`); a difference over 10 min means drift
   (1 sample at 48 kHz over 10 min ≈ 0.035 ppm resolution).
5. Geometry: run DoA (SRP-PHAT) on the near-end takes; the estimated azimuth must match the measured position.
