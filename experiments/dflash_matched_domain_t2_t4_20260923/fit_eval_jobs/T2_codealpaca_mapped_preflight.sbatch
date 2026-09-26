#!/bin/bash
#SBATCH --job-name=md-t2-codealpaca-mapped-pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=45
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_t2_t4_20260923/logs/%x-%j.out
#SBATCH --error=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_t2_t4_20260923/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.fit_eval_extract.lock tar -xzf /home/yashas.kotre/spec_decode/dflash_matched_domain_t2_t4_fit_eval_20260923.tar.gz -C /tmp/yashas.kotre/spec_decode
mkdir -p experiments/dflash_matched_domain_t2_t4_20260923/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec /home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py --pair T2 --domain codealpaca --method mapped --timing-pass 0 --preflight
