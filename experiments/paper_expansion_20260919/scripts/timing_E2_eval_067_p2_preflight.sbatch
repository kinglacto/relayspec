#!/bin/bash
#SBATCH --job-name=expand-timing_E2_eval_067_p2_preflight
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=30
#SBATCH --signal=B:USR1@120
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home/yashas.kotre/opsd/.venv/bin/python
# The Python execution guard also refuses to run while the user pause is in force.
exec timeout --signal=TERM 1740 "$PY" experiments/paper_expansion_20260919/evaluate.py --method mapped --temperature 1 --timing-pass 2 --size 8b --domain codealpaca --checkpoint experiments/paper_expansion_20260919/fits/8b_codealpaca_subset44_maps_full/export/model.safetensors --preflight
