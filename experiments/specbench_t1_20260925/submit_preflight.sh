#!/bin/bash
# Submit the preflight stage in dependency lanes (run on the Turing login node). Launches only when run.
# Usage: bash submit_preflight.sh [LANES]   (LANES = 1..4, default 2); reads schedules/preflight_lanes<LANES>.txt
# Optional: AFTER=<jobid> makes the first job of every lane wait for that job.
set -euo pipefail
cd "$(dirname "$0")"
LANES="${1:-2}"
SCHED="schedules/preflight_lanes${LANES}.txt"
[ -f "$SCHED" ] || { echo "no schedule $SCHED (LANES must be 1..4)" >&2; exit 1; }
[ -f /home/yashas.kotre/spec_decode/specbench_t1_20260925.tar ] || { echo "missing /home/yashas.kotre/spec_decode/specbench_t1_20260925.tar" >&2; exit 1; }
if [ -f specbench_t1_20260925.tar.sha256 ]; then (cd /home/yashas.kotre/spec_decode && sha256sum -c "$OLDPWD/specbench_t1_20260925.tar.sha256"); fi
mkdir -p /home/yashas.kotre/spec_decode/specbench_logs
OUT=submitted_preflight_lanes${LANES}.txt; : > "$OUT"
declare -A prev
for ((i=0; i<LANES; i++)); do prev[$i]="${AFTER:-}"; done
while read -r lane tag; do
  [ -z "$lane" ] && continue
  dep=""; [ -n "${prev[$lane]}" ] && dep="--dependency=afterany:${prev[$lane]}"
  id=$(sbatch --parsable $dep "jobs/${tag}.sbatch"); prev[$lane]=$id
  echo "$tag $id lane$lane" | tee -a "$OUT"
done < "$SCHED"
