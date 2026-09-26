#!/bin/bash
#SBATCH --job-name=md-t4-codealpaca-align-7
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=240
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_t2_t4_20260923/logs/%x-%j.out
#SBATCH --error=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_t2_t4_20260923/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_matched_domain_t2_t4_20260923/build_t4_alignment_cache.py --domain codealpaca --workers 2 --shard-count 8 --shard-index 7
