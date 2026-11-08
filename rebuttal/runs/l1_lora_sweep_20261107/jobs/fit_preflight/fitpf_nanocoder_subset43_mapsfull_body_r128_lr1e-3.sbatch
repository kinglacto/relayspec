#!/bin/bash
#SBATCH --job-name=l1-fitpf_nanocoder_subset43_mapsfull_body_r128_lr1e-3
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=20
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_l1/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_l1/%x-%j.err
#SBATCH --signal=B:USR1@120
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l1_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/l1_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec timeout --signal=TERM 1140 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/l1_lora_sweep_20261107/l1_fit.py --lr 1e-3 --manifest rebuttal/runs/l1_lora_sweep_20261107/manifests/4b_nanocoder_subset43.json --size 4b --kind mapsfull_body_r128 --preflight
