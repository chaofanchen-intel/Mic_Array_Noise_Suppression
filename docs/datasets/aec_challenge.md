# AEC Challenge real test sets → AEC-A manifests (single mic, R = 1)

Adapter: `python/mapoc/datasets/aec_challenge.py`. License class: **unknown**. The GitHub repo's MIT license covers
the code only; audio rights follow upstream sources and are not confirmed. Results must carry the "许可未确认" label.

## Manifests (built 2026-12-08)

| manifest | subset dir | native fs → runner fs | items | clip length | protocol |
|---|---|---|---|---|---|
| `aecc_test_icassp2022_48k` | test_set_icassp2022 | 48k → 48k | 32 | 23–39 s | test |
| `aecc_test_icassp2022_16k` | test_set_icassp2022 | 48k → 16k (soxr_vhq) | 32 (same clips) | | test |
| `aecc_test_interspeech2021_16k` | test_set_interspeech2021 | 16k | 32 | 20–41 s | — |
| `aecc_test_icassp2021_16k` | test_set (clean/ + noisy/) | 16k | 32 | 9–20 s | — |
| `aecc_blind_icassp2023_48k` | blind_test_set_icassp2023 (48 kHz; `enrl` enrollment files ignored) | 48k | 32 | 23–39 s | — |

Only the ICASSP 2022 test set is a protocol dataset (`docs/Evaluation_Protocol.md` §1). The other three subsets are not
kept on disk; the adapter rebuilds them on request (`--subset`).

Selection is deterministic (seed 2026): 8 clips for each variant (far-end single talk, far-end ST with movement, double
talk, double talk with movement). `--n` changes the count. Near-end single-talk clips are not included. Items
have M = 1, R = 1, `mic_xyz_m = null`, `render_ref_source = dataset_loopback`, and `sync = approximate`.

## Header / integrity checks
* All subsets were scanned with `soundfile.info`. Every file is mono PCM_16. test_set, interspeech2021 (+blind)
  are 16 kHz. **icassp2022 test/blind and icassp2023 blind are 48 kHz.** ICASSP 2021 `clean/` uses the suffix
  `_mic_c.wav` and `noisy/` uses `_mic.wav`. Both are treated as the mic (`conditions.noise_condition`).
* The adapter checks every selected raw file's header (fs, 1 ch, PCM_16) and compares its SHA-256 with
  `data/downloads/aec-test.status.jsonl` (`conditions.raw_sha256`). All selected files are verified.
* mic and lpb lengths differ in many clips. lpb can be up to 0.36 s shorter
  (`conditions.lpb_minus_mic_len_samples`). The loopback is start-aligned to the mic, then zero-padded or cut to the mic length.
* Bandwidth: at 48 kHz, the energy above 8 kHz ranges from −0.7 to −61 dB relative to the total
  (`conditions.mic_energy_above_8k_db`, `lpb_energy_above_8k_db`). Some devices or far-end signals are effectively wideband only.

## Truth / activity
* Far-end single talk: `activity.far_st = [[0, N]]` (whole clip, as in the challenge), so ERLE is valid.
* Double talk: `far_st = near_st = double_talk = []` and `unlabelled = [[0, N]]`. There is no near-end truth, so ERLE
  is N/A and AECMOS is needed (not available). `conditions.erle_valid` / `has_near_truth` flag this.
  A metric that is N/A on an item is recorded in `summary.json` (`not_applicable`; for required metrics also
  `required_not_applicable`) and the run continues. The benchmark configs therefore make `erle_per_mic` optional on AECC.

## Bulk delay (mic vs loopback; GCC-PHAT at 16 kHz, recorded in `conditions.est_bulk_delay_ms`, not applied)
Median delays are 35–80 ms. The range is −42 ms (mic leads loopback, so causal cancellation is impossible) to +355 ms
(test_icassp2022), 231 ms (interspeech2021), 645 ms (icassp2021 test_set) and 291 ms (blind 2023). A 200 ms
filter cannot cover the clips above ~180 ms. This is a property of the real data (Windows capture, possible device DSP).
`est_bulk_delay_conf` is the peak-to-median ratio; values below ~30 are unreliable.

## Sanity check (smoke PBFDAF, filter 200 ms, far-end ST, first 4 items; smoke numbers, not results)
Plain smoke PBFDAF ERLE: icassp2022 16k 5.4 / 3.2 / 4.1 / −589 dB (48k: 5.4 / 3.1 / 3.6 / −655), interspeech2021
−26 / −20 / 1.4 / −31, icassp2021 −9 / −3.6 / −49 / 7.8, blind2023 7.5 / 11.9 / 5.0 / −30.
For comparison, a whole-file per-bin least-squares fit of lpb→mic (an oracle upper bound for a fixed linear filter) gives
positive ERLE on all checked far-end clips (icassp2022: 0.1–10.8 dB; icassp2021: 0.1–21 dB). The value is ~0 dB only where the
delay is > 300 ms. The references are therefore correct. The negative values come from the smoke PBFDAF diverging
(it also diverges on some SYN items, where the reference is correct by construction). See docs/datasets/smard.md.

## Rebuild
```
.venv/bin/python -m mapoc.datasets.aec_challenge            # all five manifests (~20 s); the protocol needs test_icassp2022 only
.venv/bin/python -m mapoc.datasets.aec_challenge --subset test_icassp2022 --fs 16000 --n 8
```
Outputs: `data/derived/<manifest>/<item>/{mic,render_ref}.wav, activity.json`, `data/manifests/<manifest>.jsonl`.
