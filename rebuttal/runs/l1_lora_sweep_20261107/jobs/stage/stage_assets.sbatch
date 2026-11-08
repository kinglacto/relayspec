#!/bin/bash
#SBATCH --job-name=l1-stage_assets
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=120
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_l1/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_l1/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l1_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1
exec timeout --signal=TERM 7140 /home/yashas.kotre/.venv/bin/python rebuttal/runs/l1_lora_sweep_20261107/stage_assets.py --root /tmp/yashas.kotre/spec_decode
