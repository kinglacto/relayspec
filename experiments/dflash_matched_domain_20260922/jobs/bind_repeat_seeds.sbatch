#!/bin/bash
#SBATCH --job-name=matched-bind-seeds
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=60
#SBATCH --output=/home/yashas.kotre/spec_decode/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/logs/%x-%j.err
set -euo pipefail
ROOT=/tmp/yashas.kotre/spec_decode
cd "$ROOT"
mkdir -p experiments/dflash_matched_domain_20260922/logs
tar -xzf /home/yashas.kotre/spec_decode/dflash_matched_domain_20260922.tar.gz -C "$ROOT"
PY=/home/yashas.kotre/opsd/.venv/bin/python
for seed in 20260923 20260924; do
  "$PY" experiments/dflash_matched_domain_20260922/bind_and_validate.py \
    --source experiments/dflash_matched_domain_20260922/data/source_manifests \
    --output "experiments/dflash_matched_domain_20260922/data/seeds/$seed" \
    --qwen-tokenizer model_staging/dflash_qwen3_4b/target \
    --llama-tokenizer model_staging/phase2_llama/llama8-source \
    --selection-seed "$seed"
done
