#!/bin/bash
#SBATCH --job-name=matched-codealpaca-s20260923-eval_pass2
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=60
#SBATCH --output=/home/yashas.kotre/spec_decode/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
test -s /tmp/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/fits/T1_subsetmatched_codealpaca_20260923_fivew/export/overrides.safetensors
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec /home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_matched_domain_20260922/evaluate_matched.py --domain codealpaca --method mapped --checkpoint-seed 20260923 --timing-pass 2
