#!/bin/bash
#SBATCH --job-name=e9-evpf_medical_mapped
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=30
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_e9/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_e9/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e9_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/e9_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec timeout --signal=TERM 1740 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e9_new_targets_20261107/e9_eval.py --domain medical --method mapped --temperature 0 --timing-pass 0 --checkpoint rebuttal/runs/e9_new_targets_20261107/preflight/4b_medical_subset43_maps_full/export/model.safetensors --preflight
