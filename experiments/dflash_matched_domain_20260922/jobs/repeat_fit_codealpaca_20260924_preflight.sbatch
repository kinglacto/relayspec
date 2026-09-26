#!/bin/bash
#SBATCH --job-name=matched-codealpaca-s20260924-fit_preflight
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=30
#SBATCH --output=/home/yashas.kotre/spec_decode/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
tar -xzf /home/yashas.kotre/spec_decode/dflash_matched_domain_20260922.tar.gz -C /tmp/yashas.kotre/spec_decode
mkdir -p /tmp/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/validation
cp /home/yashas.kotre/spec_decode/repeat_fit_releases/T1_subsetmatched_codealpaca_20260924_fivew_release.json   /tmp/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/validation/
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
/home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_matched_domain_20260922/build_repeat_fit_manifests.py --domain codealpaca --selection-seed 20260924
exec /home/yashas.kotre/opsd/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2   experiments/paper_expansion_20260919/fit_cross.py   --manifest experiments/dflash_matched_domain_20260922/manifests/T1_matched_codealpaca_20260924.json --preflight
