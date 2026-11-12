#!/bin/bash
#SBATCH --job-name=l6c-c_audit_xavier_map_r128_lr1e-3
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=60
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l6_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l6c_overlay_c2.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export L6_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/l6_code_bundle.tar | cut -c1-64)
echo "L6C_OVERLAY /home/yashas.kotre/spec_decode/rebuttal/l6c_overlay_c2.tar $(sha256sum /home/yashas.kotre/spec_decode/rebuttal/l6c_overlay_c2.tar | cut -c1-64)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/l6_crossmodel_lora_20261107/node_check.py --role l6b_export
exec timeout --signal=TERM 3510 /home/yashas.kotre/.venv/bin/python rebuttal/runs/l6_crossmodel_lora_20261107/l6c_export_audit.py --arm xavier_map_r128_lr1e-3
