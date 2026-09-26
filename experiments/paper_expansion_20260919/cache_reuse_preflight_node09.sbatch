#!/bin/bash
#SBATCH --job-name=relay-cache-audit
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/validation/cpu-%j.out
#SBATCH --error=/tmp/yashas.kotre/spec_decode/experiments/paper_expansion_20260919/validation/cpu-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
exec /home/yashas.kotre/opsd/.venv/bin/python experiments/paper_expansion_20260919/audit_cache_reuse.py --preflight
