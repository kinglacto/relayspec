#!/bin/bash
#SBATCH --job-name=mx-fit-preflight
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=30
#SBATCH --output=/home/yashas.kotre/spec_decode/mixed_fit_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/mixed_fit_logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.mixed-fit-t1-extract.lock tar -xf /home/yashas.kotre/spec_decode/mixed_fit_t1_20260925.tar -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
/home/yashas.kotre/opsd/.venv/bin/python experiments/mixed_fit_t1_20260925/build_manifest.py
exec /home/yashas.kotre/opsd/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/mixed_fit_t1_20260925/fit_mixed.py --manifest experiments/mixed_fit_t1_20260925/manifests/T1_mixed_20260925.json --preflight
