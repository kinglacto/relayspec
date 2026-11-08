#!/bin/bash
#SBATCH --job-name=e2a-T4_code_mapped_20260923-pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=30
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM 1740 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval.py --cohort code --pair T4 --task code --method mapped --temperature 0 --timing-pass 0 --checkpoint /home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_codealpaca_20260923_fivew/export/overrides.safetensors --preflight
