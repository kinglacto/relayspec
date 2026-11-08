#!/bin/bash
#SBATCH --job-name=l1-a3dev_nanocoder_subset43_fusion_delta_lr3e-4_p0
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=15
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_l1/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_l1/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l1_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/l1_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split dev --domain nanocoder --method mapped --temperature 0 --timing-pass 0 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_nanocoder_subset43_fusion_delta_lr3e-4/export/model.safetensors --workers 2 --worker 0 --campaign a3
