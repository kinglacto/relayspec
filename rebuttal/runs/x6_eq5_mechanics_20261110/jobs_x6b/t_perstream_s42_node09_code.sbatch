#!/bin/bash
#SBATCH --job-name=x6b-t_perstream_s42_node09_code
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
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
if [ ! -f /tmp/yashas.kotre/spec_decode/rebuttal/runs/t1_objectives_20261107/runs/T1_mse25_n16384_e3_lr0.001_eq5perstream/export/overrides.safetensors ]; then mkdir -p $(dirname /tmp/yashas.kotre/spec_decode/rebuttal/runs/t1_objectives_20261107/runs/T1_mse25_n16384_e3_lr0.001_eq5perstream/export/overrides.safetensors); ssh -o BatchMode=yes node08 cat /tmp/yashas.kotre/spec_decode/rebuttal/runs/t1_objectives_20261107/runs/T1_mse25_n16384_e3_lr0.001_eq5perstream/export/overrides.safetensors > /tmp/yashas.kotre/spec_decode/rebuttal/runs/t1_objectives_20261107/runs/T1_mse25_n16384_e3_lr0.001_eq5perstream/export/overrides.safetensors.relay.$SLURM_JOB_ID; echo "fd13bfccb9fc7932560039cf50892a066cded5bc429383594139f69eaf84b58e  /tmp/yashas.kotre/spec_decode/rebuttal/runs/t1_objectives_20261107/runs/T1_mse25_n16384_e3_lr0.001_eq5perstream/export/overrides.safetensors.relay.$SLURM_JOB_ID" | sha256sum -c - && mv -n /tmp/yashas.kotre/spec_decode/rebuttal/runs/t1_objectives_20261107/runs/T1_mse25_n16384_e3_lr0.001_eq5perstream/export/overrides.safetensors.relay.$SLURM_JOB_ID /tmp/yashas.kotre/spec_decode/rebuttal/runs/t1_objectives_20261107/runs/T1_mse25_n16384_e3_lr0.001_eq5perstream/export/overrides.safetensors; fi
echo "fd13bfccb9fc7932560039cf50892a066cded5bc429383594139f69eaf84b58e  /tmp/yashas.kotre/spec_decode/rebuttal/runs/t1_objectives_20261107/runs/T1_mse25_n16384_e3_lr0.001_eq5perstream/export/overrides.safetensors" | sha256sum -c -
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6t_eval.py --ckpt perstream_s42 --task code
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/x6b/x6t_evals_node09 && cp -rn rebuttal/runs/x6_eq5_mechanics_20261110/x6t_eval/evaluations/. /home/yashas.kotre/spec_decode/rebuttal/x6b/x6t_evals_node09/ && echo COPIED_BACK
