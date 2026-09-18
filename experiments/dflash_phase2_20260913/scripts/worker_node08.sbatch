#!/bin/bash
#SBATCH --job-name=phase2-node08
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=720
set -euo pipefail
: "${SPEC_DECODE_ROOT:?}"
cd "$SPEC_DECODE_ROOT"
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
unset PYTHONPATH
python3 experiments/dflash_phase2_20260913/worker.py --queue "${PHASE2_SHARED_QUEUE:?}" --gpus 4
