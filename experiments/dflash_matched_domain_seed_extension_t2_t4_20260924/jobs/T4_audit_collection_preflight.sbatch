#!/bin/bash
#SBATCH --job-name=sx-t4-audit-pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09

#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=15
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/logs/%x-%j.out
#SBATCH --error=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.seed-extension-extract.lock tar -xzf /home/yashas.kotre/spec_decode/dflash_matched_domain_seed_extension_t2_t4_20260924.tar.gz -C /tmp/yashas.kotre/spec_decode
mkdir -p experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec /home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/audit_collection_preflight.py --pair T4
