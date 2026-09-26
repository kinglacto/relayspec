#!/bin/bash
#SBATCH --job-name=expand-E4_eval_104_trace_preflight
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
exec timeout --signal=TERM 1740 "$PY" experiments/paper_expansion_20260919/evaluate.py --method mapped --temperature 0 --pair T4 --task math --checkpoint experiments/dflash_phase2_remaining_20260915/artifacts/T4/fit/export/overrides.safetensors --profile-bridge --trace-only --trace-prompts 8 --preflight
