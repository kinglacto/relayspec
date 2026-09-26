#!/bin/bash
#SBATCH --job-name=cf-t1-codealpaca-fullckpt-pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=120
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_closed_form_20260924/logs/%x-%j.out
#SBATCH --error=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_closed_form_20260924/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.closed_form_extract.lock tar -xzf /home/yashas.kotre/spec_decode/dflash_matched_domain_closed_form_20260924.tar.gz -C /tmp/yashas.kotre/spec_decode
mkdir -p experiments/dflash_matched_domain_closed_form_20260924/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec /home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_matched_domain_closed_form_20260924/evaluate.py --pair T1 --domain codealpaca --timing-pass 0 --preflight --checkpoint experiments/dflash_matched_domain_closed_form_20260924/fits/T1_matched_codealpaca_weighted_feature_ls/export/overrides.safetensors
