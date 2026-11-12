#!/bin/bash
#SBATCH --job-name=x6b-e_perstream_s44_node08_code
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=45
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/x6/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/x6/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x6
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/x6b/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/x6_eq5_mechanics_20261110/required_files_x6b.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export X6_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/x6b/code_bundle.tar | cut -c1-64)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
nvidia-smi --query-gpu=name,memory.used --format=csv || true
echo "8477dc4e028ea58b7cbb3017cdce0fcc33fd3f2735094e367db508db99d031b9  /tmp/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110/runs/T1_mse25_n16384_e3_lr0.001_eq5perstream_x6s44/export/overrides.safetensors" | sha256sum -c -
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6s_eval.py --ckpt perstream_s44 --task code
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/x6b/x6s_evals_node08 && cp -rn rebuttal/runs/x6_eq5_mechanics_20261110/x6s_eval/evaluations/. /home/yashas.kotre/spec_decode/rebuttal/x6b/x6s_evals_node08/ && echo COPIED_BACK
