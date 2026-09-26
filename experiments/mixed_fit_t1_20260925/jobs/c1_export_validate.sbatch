#!/bin/bash
#SBATCH --job-name=mx-export-validate
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=60
#SBATCH --output=/home/yashas.kotre/spec_decode/mixed_fit_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/mixed_fit_logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.mixed-fit-t1-extract.lock tar -xf /home/yashas.kotre/spec_decode/mixed_fit_t1_20260925.tar -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
/home/yashas.kotre/opsd/.venv/bin/python experiments/mixed_fit_t1_20260925/export_validate.py
/home/yashas.kotre/opsd/.venv/bin/python experiments/mixed_fit_t1_20260925/eval_smoke.py --pair T1 --task math --method mapped --checkpoint experiments/mixed_fit_t1_20260925/fits/T1_subsetmixed_20260925_fivew/export/overrides.safetensors --preflight --timing-smoke
/home/yashas.kotre/opsd/.venv/bin/python experiments/mixed_fit_t1_20260925/eval_smoke.py --pair T1 --task math --method ar --preflight --timing-smoke
/home/yashas.kotre/opsd/.venv/bin/python experiments/mixed_fit_t1_20260925/eval_smoke.py --pair T1 --task chat --method mapped --checkpoint experiments/mixed_fit_t1_20260925/fits/T1_subsetmixed_20260925_fivew/export/overrides.safetensors --preflight --timing-smoke
/home/yashas.kotre/opsd/.venv/bin/python experiments/mixed_fit_t1_20260925/eval_smoke.py --pair T1 --task chat --method ar --preflight --timing-smoke
