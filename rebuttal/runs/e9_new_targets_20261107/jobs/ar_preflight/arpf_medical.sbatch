#!/bin/bash
#SBATCH --job-name=e9ar-arpf_medical
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/e9_stage_receipt.json
sha256sum --strict -c - <<'SUMS'
0e0ec01d6abc91bd3ee36b5d1e2c5e9adb9347ce781fe7d4caf4cd12e8b56966  rebuttal/runs/e9_new_targets_20261107/e9_ar_eval.py
0b4700044150526d451407eeb4430ceb267984ec2585b031d96a3e5683016436  rebuttal/runs/e9_new_targets_20261107/execution_policy.json
SUMS
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec timeout --signal=TERM 1140 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e9_new_targets_20261107/e9_ar_eval.py --domain medical --method ar --temperature 0 --timing-pass 0 --preflight
