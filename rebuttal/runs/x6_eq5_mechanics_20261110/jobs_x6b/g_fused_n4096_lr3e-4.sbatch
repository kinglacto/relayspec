#!/bin/bash
#SBATCH --job-name=x6b-g_fused_n4096_lr3e-4
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=40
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
if [ ! -f /tmp/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110/runs/T1_mse25_n4096_e3_lr0.0003_eq5fused_x6b/export/overrides.safetensors ]; then mkdir -p $(dirname /tmp/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110/runs/T1_mse25_n4096_e3_lr0.0003_eq5fused_x6b/export/overrides.safetensors); ssh -o BatchMode=yes node08 cat /tmp/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110/runs/T1_mse25_n4096_e3_lr0.0003_eq5fused_x6b/export/overrides.safetensors > /tmp/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110/runs/T1_mse25_n4096_e3_lr0.0003_eq5fused_x6b/export/overrides.safetensors.relay; echo "b3a136972a6f569b087e64d153dbe58379f0379376a491ec47dd1b0a456e359b  /tmp/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110/runs/T1_mse25_n4096_e3_lr0.0003_eq5fused_x6b/export/overrides.safetensors.relay" | sha256sum -c - && mv -n /tmp/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110/runs/T1_mse25_n4096_e3_lr0.0003_eq5fused_x6b/export/overrides.safetensors.relay /tmp/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110/runs/T1_mse25_n4096_e3_lr0.0003_eq5fused_x6b/export/overrides.safetensors; fi
echo "b3a136972a6f569b087e64d153dbe58379f0379376a491ec47dd1b0a456e359b  /tmp/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110/runs/T1_mse25_n4096_e3_lr0.0003_eq5fused_x6b/export/overrides.safetensors" | sha256sum -c -
timeout --signal=TERM 1500 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6s_eval.py --ckpt fused_n4096_lr3e-4 --task gsm
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/x6b/x6s_evals_node09 && cp -rn rebuttal/runs/x6_eq5_mechanics_20261110/x6s_eval/evaluations/. /home/yashas.kotre/spec_decode/rebuttal/x6b/x6s_evals_node09/ && echo COPIED_BACK
