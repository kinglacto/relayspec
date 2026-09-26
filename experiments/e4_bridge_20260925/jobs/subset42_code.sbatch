#!/bin/bash
#SBATCH --job-name=e4-subset42_code
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=60
#SBATCH --output=/home/yashas.kotre/spec_decode/e4_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/e4_logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
tar -xf /home/yashas.kotre/spec_decode/e4_bridge_releases_20260925.tar -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec timeout --signal=TERM 3540 /home/yashas.kotre/opsd/.venv/bin/python experiments/paper_expansion_20260919/evaluate.py --method mapped --temperature 0 --timing-pass 0 --pair T4 --task code --checkpoint experiments/dflash_phase2_remaining_20260915/artifacts/T4/fit/export/overrides.safetensors --profile-bridge
