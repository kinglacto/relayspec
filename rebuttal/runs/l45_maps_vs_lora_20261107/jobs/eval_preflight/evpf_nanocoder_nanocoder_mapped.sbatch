#!/bin/bash
#SBATCH --job-name=l45-evpf_nanocoder_nanocoder_mapped
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=15
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_l45/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_l45/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l45_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/l1_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/l45_maps_vs_lora_20261107/node_check.py --role eval --checkpoint rebuttal/runs/l1_lora_sweep_20261107/preflight/4b_nanocoder_subset43_maps_full_lr1e-3/export/model.safetensors
exec timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python rebuttal/runs/l45_maps_vs_lora_20261107/l45_eval.py --domain nanocoder --workload nanocoder --method mapped --temperature 0 --timing-pass 0 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/preflight/4b_nanocoder_subset43_maps_full_lr1e-3/export/model.safetensors --preflight
