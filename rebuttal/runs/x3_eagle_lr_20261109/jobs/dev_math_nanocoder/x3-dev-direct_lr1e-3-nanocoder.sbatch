#!/bin/bash
#SBATCH --job-name=x3-dev-direct_lr1e-3-nanocoder
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=25
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/x3/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/x3/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/x3/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/x3_eagle_lr_20261109/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/l1_stage_receipt.json
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/l7_eagle_lora_20261107/node_check.py --role eval
timeout --signal=TERM 1410 experiments/dflash_ready_20260913/.venv-eagle/bin/python rebuttal/runs/x3_eagle_lr_20261109/x3_rebuild.py --arm direct_lr1e-3 --domain nanocoder
exec timeout --signal=TERM 1410 experiments/dflash_ready_20260913/.venv-eagle/bin/python rebuttal/runs/x3_eagle_lr_20261109/x3_eval.py --arm direct_lr1e-3 --domain nanocoder
