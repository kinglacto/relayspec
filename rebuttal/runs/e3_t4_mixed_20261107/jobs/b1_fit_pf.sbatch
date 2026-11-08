#!/bin/bash
#SBATCH --job-name=e3-b1-fit-pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=30
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/e3/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/e3/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
/home/yashas.kotre/.venv/bin/python rebuttal/runs/e3_t4_mixed_20261107/build_manifest.py
exec /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/e3_t4_mixed_20261107/e3_fit.py --manifest rebuttal/runs/e3_t4_mixed_20261107/manifests/T4_mixed_20261107.json --preflight
