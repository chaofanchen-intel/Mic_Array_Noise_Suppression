# proto/ — SMOKE-ONLY placeholder algorithms

These minimal NS / DoA / BF / AEC implementations exist only to exercise the
manifest -> run -> metric chain end to end. Their scores are **not** algorithm results and
must not appear in any benchmark conclusion.

Real baselines will be chosen by the algorithm survey (design/Algorithm_Survey_Prompt.md ->
design/Algorithm_Survey_Report.md, design/algorithm_candidates.yaml) and integrated preferably
from mature open-source implementations (pyroomacoustics, SpeexDSP, WebRTC APM, ODAS, ...).

Known limitation: `aec.py` (PbfdafAec) has no step-size control or double-talk detector and is
unstable with speech reference + noise (design review R-11). Do not tune it further.
