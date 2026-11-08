#!/bin/bash
#SBATCH --job-name=l7-fitgate_nanocoder
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=45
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
timeout --signal=TERM 2610 experiments/dflash_ready_20260913/.venv-eagle/bin/python rebuttal/runs/l7_eagle_lora_20261107/l7_train.py --arm maps --domain nanocoder --gate
timeout --signal=TERM 2610 experiments/dflash_ready_20260913/.venv-eagle/bin/python rebuttal/runs/l7_eagle_lora_20261107/l7_evaluate.py --arm maps --domain nanocoder --preflight
timeout --signal=TERM 2610 experiments/dflash_ready_20260913/.venv-eagle/bin/python rebuttal/runs/l7_eagle_lora_20261107/l7_train.py --arm lora_r128 --domain nanocoder --gate
exec timeout --signal=TERM 2610 experiments/dflash_ready_20260913/.venv-eagle/bin/python rebuttal/runs/l7_eagle_lora_20261107/l7_evaluate.py --arm lora_r128 --domain nanocoder --preflight
