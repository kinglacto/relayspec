#!/bin/bash
#SBATCH --job-name=md-t4-codealpaca-generate-preflight
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=30
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_t2_t4_20260923/logs/%x-%j.out
#SBATCH --error=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_t2_t4_20260923/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
mkdir -p experiments/dflash_matched_domain_t2_t4_20260923/logs
tar -xzf /home/yashas.kotre/spec_decode/dflash_matched_domain_t2_t4_20260923.tar.gz -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM 1740 /home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py --pair T4 --domain codealpaca --stage generate --preflight
