#!/bin/bash
#SBATCH --job-name=l1-a4test_kicad_subset43_fusion_delta_lr3e-3_p2
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=50
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_l1/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_l1/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l1_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/l1_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/home/yashas.kotre/.venv/bin/python -B -c 'import sys; sys.path.insert(0, "rebuttal/runs/l1_lora_sweep_20261107"); import common_l1; common_l1.guard("a4_test_authorized")'
exec timeout --signal=TERM 2940 /home/yashas.kotre/.venv/bin/python rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain kicad --method mapped --temperature 0 --timing-pass 2 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_kicad_subset43_fusion_delta_lr3e-3/export/model.safetensors --campaign a3
