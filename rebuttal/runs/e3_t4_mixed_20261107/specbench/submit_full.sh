#!/bin/bash
# E3 Spec-Bench (T4): submit the full stage in dependency lanes from /home/yashas.kotre/spec_decode/rebuttal/e3_specbench on the Turing login node.
# Usage: bash submit_full.sh [LANES]   (LANES = 1..4, default 2); reads schedules/full_lanes<LANES>.txt
# AFTER=<jobid> makes the first job of every lane wait for that job (afterany). Check `squeue -u yashas.kotre`
# first: at most 4 GPUs in total for all rebuttal work (E3's own stages included).
set -euo pipefail
cd "$(dirname "$0")"
LANES="${1:-2}"
SCHED="schedules/full_lanes${LANES}.txt"
[ -f "$SCHED" ] || { echo "no schedule $SCHED (LANES must be 1..4)" >&2; exit 1; }
BUNDLE=/home/yashas.kotre/spec_decode/rebuttal/code_bundle.tar
[ -f "$BUNDLE" ] || { echo "missing $BUNDLE" >&2; exit 1; }
tar -xOf "$BUNDLE" rebuttal/runs/e3_t4_mixed_20261107/specbench/execution_policy.json | grep -q '"evaluation_authorized": true' || { echo "evaluation_authorized is not true in the bundled rebuttal/runs/e3_t4_mixed_20261107/specbench/execution_policy.json" >&2; exit 1; }
tar -xOf "$BUNDLE" rebuttal/runs/e3_t4_mixed_20261107/specbench/execution_policy.json | grep -q '"mixed_arm_authorized": true' || { echo "mixed_arm_authorized is not true in the bundled policy" >&2; exit 1; }
n=$(tar -tf "$BUNDLE" | grep -c "^rebuttal/runs/e3_t4_mixed_20261107/specbench/validation/eval_.*_release.json$" || true); [ "$n" -ge 48 ] || { echo "bundle holds $n staged releases, expected >= 48" >&2; exit 1; }
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3_specbench
OUT=submitted_full_lanes${LANES}.txt; : >> "$OUT"
declare -A prev
for ((i=0; i<LANES; i++)); do prev[$i]="${AFTER:-}"; done
while read -r lane tag; do
  [ -z "$lane" ] && continue
  dep=""; [ -n "${prev[$lane]}" ] && dep="--dependency=afterany:${prev[$lane]}"
  id=$(sbatch --parsable $dep "jobs/${tag}.sbatch"); prev[$lane]=$id
  echo "$tag $id lane$lane" | tee -a "$OUT"
done < "$SCHED"
