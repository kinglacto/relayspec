#!/bin/bash
# E4: submit the stage stage from /home/yashas.kotre/spec_decode/rebuttal/e4/jobs on the Turing login node. Launches only this stage.
# Preconditions (README 8): the previous gate passed, the stage flag is true in the bundled execution_policy.json,
# the bundle was rebuilt and uploaded after the last release. Check `squeue -u yashas.kotre` first (<= 4 GPUs in total).
# Optional: SKIP_RELAYSPEC=1 (case A1: drop A2-only RelaySpec preflights).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e4
OUT=submitted_stage.txt; : > "$OUT"
prev=""  # lane 0
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep stage/stage.sbatch); echo "stage $prev" | tee -a "$OUT"
