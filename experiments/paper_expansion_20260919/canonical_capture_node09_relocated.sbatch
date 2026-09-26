#!/bin/bash
#SBATCH --job-name=relay-expansion-preflight
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:15:00
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/validation/slurm-%j.out
#SBATCH --error=/tmp/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/validation/slurm-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
tar -xzf /home/yashas.kotre/spec_decode/canonical_capture_ab2e3c3c1b5e.tar.gz -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec /home/yashas.kotre/opsd/.venv/bin/python experiments/paper_expansion_20260919/preflight_canonical_capture.py node08
