#!/usr/bin/env bash
# Real-time soak of the full chain on this machine (configs/experiments/realtime_soak/*.yaml).
#   pacing:  MAPOC_PACE=realtime -> mapoc_run releases each block at its real arrival time (sound-card cadence)
#   core:    taskset to one P-core (2) or one E-core (8)            (lscpu: cpu_core = 0-3, cpu_atom = 4-15 on 358H)
#   load:    idle | other = one busy loop on every other core (package power / thermal pressure, shared caches)
# plus one back-to-back (unpaced) idle P-core run per chain as the reference for the benchmark timings.
# Results: results/realtime_soak/<stamp>_<chain>__<core>_<load>_<pace>/ ; summary: python scripts/realtime_soak_summary.py
#   options (environment, passed through to mapoc_run): MAPOC_RT_PRIO=<1..99> asks for SCHED_FIFO in paced runs (needs
#   an rtprio limit / CAP_SYS_NICE; refusal is recorded per item as rt_error); MAPOC_NPU_TURBO=0 turns NPU turbo off.
# Run on an otherwise idle machine (no other experiments): the point is the timing.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
source "$REPO/.venv/bin/activate"
CHAINS="${CHAINS:-pf_nons pf_dfn3rs_cpu pf_dfn3rs_npu dtln_cpu dtln_npu}"
NCPU=$(nproc)
OUT="$REPO/results/realtime_soak"
TMP=$(mktemp -d)
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$TMP"' EXIT

run() {   # chain core load pace
  local chain=$1 core=$2 load=$3 pace=$4 cfg="$TMP/${1}__${2}_${3}_${4}.yaml"
  sed "s/^name: ${chain}\$/name: ${chain}__${core}_${load}_${pace}/" "$REPO/configs/experiments/realtime_soak/${chain}.yaml" > "$cfg"
  local cpu; [ "$core" = P ] && cpu=2 || cpu=8
  local pids=()
  if [ "$load" = other ]; then
    for c in $(seq 0 $((NCPU - 1))); do
      [ "$c" = "$cpu" ] && continue
      taskset -c "$c" bash -c 'while :; do :; done' & pids+=($!)
    done
    sleep 3   # let clocks / power settle under load
  fi
  echo "[realtime_soak] $chain core=$core(cpu$cpu) load=$load pace=$pace"
  ( cd "$REPO/python" && if [ "$pace" = rt ]; then export MAPOC_PACE=realtime; else unset MAPOC_PACE; fi
    taskset -c "$cpu" python -m mapoc.cli run "$cfg" --results "$OUT" --workers 1 2>&1 | grep -E "^\[mapoc\] .*results" || true )
  for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
}

for ch in $CHAINS; do
  run "$ch" P idle b2b
  for core in P E; do
    for load in idle other; do
      run "$ch" "$core" "$load" rt
    done
  done
done
python "$REPO/scripts/realtime_soak_summary.py"
