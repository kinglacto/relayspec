#!/bin/bash
#SBATCH --job-name=p2-final-T1-gate
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=30
#SBATCH --mem=195G
#SBATCH --time=45
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home/yashas.kotre/opsd/.venv/bin/python
R=experiments/dflash_phase2_final_20260915
$PY "$R/export.py" --pair T1
pids=()
for arm in ar native mapped; do
 srun --exclusive --ntasks=1 --cpus-per-task=10 --mem=65G --gres=gpu:1 timeout 40m "$PY" "$R/serving.py" --pair T1 --method "$arm" --preflight > "$R/artifacts/T1/${arm}-gate.log" 2>&1 &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[ "$failed" = 0 ]
$PY "$R/audit.py" --pair T1 --preflight
