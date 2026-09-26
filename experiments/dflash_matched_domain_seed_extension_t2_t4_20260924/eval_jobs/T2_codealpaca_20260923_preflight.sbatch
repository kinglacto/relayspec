#!/bin/bash
#SBATCH --job-name=sx-t2-codealpaca-20260923-pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=60
#SBATCH --output=/home/yashas.kotre/spec_decode/job_logs/seed_extension/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/job_logs/seed_extension/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.seed-extension-extract.lock tar -xzf /home/yashas.kotre/spec_decode/dflash_matched_domain_seed_extension_t2_t4_20260924.tar.gz -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec /home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/evaluate_matched.py --pair T2 --domain codealpaca --method mapped --selection-seed 20260923 --timing-pass 0 --preflight
