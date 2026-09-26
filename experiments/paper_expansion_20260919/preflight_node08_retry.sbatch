#!/bin/bash
#SBATCH --job-name=relay-expansion-preflight
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/validation/slurm-%j.out
#SBATCH --error=/tmp/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/validation/slurm-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec /home/yashas.kotre/opsd/.venv/bin/python experiments/paper_expansion_20260919/preflight_campaign.py --only 4b_math_subset43_maps_full,4b_math_subset43_fusion_delta,4b_math_subset43_body_r128,4b_math_subset43_joint_auf,T1_subset43_fivew,T1_subset44_fivew --solves
