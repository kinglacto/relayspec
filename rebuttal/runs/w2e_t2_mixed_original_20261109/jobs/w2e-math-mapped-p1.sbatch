#!/bin/bash
#SBATCH --job-name=w2e-math-mapped-p1
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=45
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/w2e/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/w2e/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/w2e/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM 2640 /home/yashas.kotre/.venv/bin/python rebuttal/runs/w2e_t2_mixed_original_20261109/w2e_eval.py --pair T2 --task math --method mapped --checkpoint rebuttal/runs/e3b_t2_mixed_20261107/fits/T2_subsetmixed_20261107_fivew/export/overrides.safetensors --temperature 0 --timing-pass 1
