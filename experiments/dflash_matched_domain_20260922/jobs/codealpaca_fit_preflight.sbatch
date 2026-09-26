#!/bin/bash
#SBATCH --job-name=matched-codealpaca-fit-preflight
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=30
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_20260922/logs/%x-%j.out
#SBATCH --error=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_20260922/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
tar -xzf /home/yashas.kotre/spec_decode/dflash_matched_domain_20260922.tar.gz -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
/home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_matched_domain_20260922/build_fit_manifest.py --domain codealpaca
exec /home/yashas.kotre/opsd/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2   experiments/paper_expansion_20260919/fit_cross.py   --manifest experiments/dflash_matched_domain_20260922/manifests/T1_matched_codealpaca.json --preflight
