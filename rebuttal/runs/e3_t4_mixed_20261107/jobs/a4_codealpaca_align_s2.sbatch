#!/bin/bash
#SBATCH --job-name=e3-a4-codealpaca-align-s2
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=240
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/e3/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/e3/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /home/yashas.kotre/.venv/bin/python rebuttal/runs/e3_t4_mixed_20261107/e3_align.py --domain codealpaca --stage full --workers 2 --shard-index 2 --shard-count 8
