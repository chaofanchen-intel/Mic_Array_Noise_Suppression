# proto/ — Python prototypes (not baselines)

Minimal NumPy implementations kept for three purposes only:
- the smoke chain (`configs/experiments/smoke/`): exercises manifest -> run -> metric end to end;
- `doa.DoaProto` (SRP-PHAT): estimated steering for the C++ beamformers (`run.py`) and the DoA truth self-checks
  of the RealMAN / LOCATA adapters;
- `aec.PbfdafAec`: reference for the C++ PBFDAF parity test (`tests/python/test_cpp_parity.py`).

Their scores are **not** algorithm results. The evaluated baselines are the C++ modules in `cpp/` (see
`docs/Benchmark_Results.md`). `PbfdafAec` has no step-size control or double-talk detector and is unstable
with speech reference + noise; do not tune it.
