#!/bin/bash
#SBATCH --job-name=expand-collection_8b_codealpaca_generate_preflight
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20
#SBATCH --signal=B:USR1@120
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home/yashas.kotre/opsd/.venv/bin/python
# The Python execution guard also refuses to run while the user pause is in force.
exec timeout --signal=TERM 1140 "$PY" experiments/paper_expansion_20260919/collect_missing.py --scope 8b_codealpaca --stage generate --preflight
