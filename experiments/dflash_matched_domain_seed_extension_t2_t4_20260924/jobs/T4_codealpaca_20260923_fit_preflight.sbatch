#!/bin/bash
#SBATCH --job-name=sx-t4-codealpaca-20260923-fit-pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=30
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/logs/%x-%j.out
#SBATCH --error=/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.seed-extension-extract.lock tar -xzf /home/yashas.kotre/spec_decode/dflash_matched_domain_seed_extension_t2_t4_20260924.tar.gz -C /tmp/yashas.kotre/spec_decode
mkdir -p experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
/home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/build_manifests.py --pair T4 --domain codealpaca --selection-seed 20260923
exec /home/yashas.kotre/opsd/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fit_matched.py --manifest experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/manifests/T4_matched_codealpaca_20260923.json --preflight
