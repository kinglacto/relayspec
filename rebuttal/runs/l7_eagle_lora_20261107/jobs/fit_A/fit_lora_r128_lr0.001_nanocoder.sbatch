#!/bin/bash
#SBATCH --job-name=l7-fit_lora_r128_lr0.001_nanocoder
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=25
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_l7/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_l7/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l7_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/l1_stage_receipt.json
export L7_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/l7_code_bundle.tar | cut -c1-64)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/l7_eagle_lora_20261107/node_check.py --role train --domain nanocoder
exec timeout --signal=TERM 1410 experiments/dflash_ready_20260913/.venv-eagle/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/l7_eagle_lora_20261107/l7_train.py --arm lora_r128_lr0.001 --domain nanocoder
