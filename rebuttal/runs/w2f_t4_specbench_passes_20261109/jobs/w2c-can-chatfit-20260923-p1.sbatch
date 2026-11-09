#!/bin/bash
#SBATCH --job-name=w2c-can-chatfit-20260923-p1
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=40
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/w2c/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/w2c/%x-%j.err
set -euo pipefail
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/w2c
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/w2c/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM 2340 /home/yashas.kotre/.venv/bin/python rebuttal/runs/w2c_t4_chat_cells_20261109/w2c_eval.py --pair T4 --task chat --method mapped --checkpoint /home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_chat_20260923_fivew/export/overrides.safetensors --temperature 0 --timing-pass 1
