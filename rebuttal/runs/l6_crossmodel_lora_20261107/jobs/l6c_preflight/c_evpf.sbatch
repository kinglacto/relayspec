#!/bin/bash
#SBATCH --job-name=l6c-c_evpf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=30
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l6_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l6c_overlay_c1.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export L6_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/l6_code_bundle.tar | cut -c1-64)
echo "L6C_OVERLAY /home/yashas.kotre/spec_decode/rebuttal/l6c_overlay_c1.tar $(sha256sum /home/yashas.kotre/spec_decode/rebuttal/l6c_overlay_c1.tar | cut -c1-64)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/l6_crossmodel_lora_20261107/node_check.py --role eval --checkpoint rebuttal/runs/l6_crossmodel_lora_20261107/validation_fits/T1_l6c_xavier_map_body_r128_n8192_a32_e3_lr0.0001/export/model.safetensors
timeout --signal=TERM 1710 /home/yashas.kotre/.venv/bin/python rebuttal/runs/l6_crossmodel_lora_20261107/l6c_eval.py --arm xavier_map_r128_lr1e-4 --task math --timing-pass 0 --preflight
timeout --signal=TERM 1710 /home/yashas.kotre/.venv/bin/python rebuttal/runs/l6_crossmodel_lora_20261107/l6c_eval.py --arm xavier_map_r128_lr1e-4 --task gsm --timing-pass 0 --preflight
timeout --signal=TERM 1710 /home/yashas.kotre/.venv/bin/python rebuttal/runs/l6_crossmodel_lora_20261107/l6c_eval.py --arm xavier_map_r128_lr1e-4 --task code --timing-pass 0 --preflight
exec timeout --signal=TERM 1710 /home/yashas.kotre/.venv/bin/python rebuttal/runs/l6_crossmodel_lora_20261107/l6c_eval.py --arm xavier_map_r128_lr1e-4 --task chat --timing-pass 0 --preflight
