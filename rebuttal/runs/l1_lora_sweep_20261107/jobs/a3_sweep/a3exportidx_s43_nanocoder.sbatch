#!/bin/bash
#SBATCH --job-name=l1-a3exportidx_s43_nanocoder
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=60
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_l1/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_l1/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l1_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/l1_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec timeout --signal=TERM 3540 /home/yashas.kotre/.venv/bin/python rebuttal/runs/l1_lora_sweep_20261107/export_index.py --subset 43 --runs 4b_nanocoder_subset43_maps_full_lr3e-3,4b_nanocoder_subset43_fusion_delta_lr3e-3,4b_nanocoder_subset43_body_r16_lr3e-3,4b_nanocoder_subset43_body_r64_lr3e-3,4b_nanocoder_subset43_body_r128_lr3e-3,4b_nanocoder_subset43_body_r256_lr3e-3
