#!/bin/bash
#SBATCH --job-name=expand-4b_nanocoder_subset43_fusion_delta_preflight
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=20
#SBATCH --signal=B:USR1@120
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/home/yashas.kotre/opsd/.venv/bin/python
# The Python execution guard also refuses to run while the user pause is in force.
exec timeout --signal=TERM 1140 "$PY" -m torch.distributed.run --standalone --nproc_per_node=2 experiments/paper_expansion_20260919/fit_lora.py --manifest experiments/paper_expansion_20260919/manifests/4b_nanocoder_subset43.json --size 4b --kind fusion_delta --preflight
