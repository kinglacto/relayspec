#!/bin/bash
#SBATCH --job-name=t1d-T2_codealpaca_ca20260923-pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=30
#SBATCH --output=/home/yashas.kotre/spec_decode/t1d_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/t1d_logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.t1d-extract.lock tar -xf /home/yashas.kotre/spec_decode/temp1_domain_pairing_20260925.tar -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM 1740 /home/yashas.kotre/opsd/.venv/bin/python experiments/temp1_domain_pairing_20260925/temp1_eval.py --cohort codealpaca --pair T2 --method mapped --temperature 1 --timing-pass 0 --checkpoint experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T2_subsetmatched_codealpaca_20260923_fivew/export/overrides.safetensors --preflight
