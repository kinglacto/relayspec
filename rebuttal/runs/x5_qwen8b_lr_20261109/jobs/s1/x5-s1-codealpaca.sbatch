#!/bin/bash
#SBATCH --job-name=x5-s1-codealpaca
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=300
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/x5/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/x5/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/x5/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/x5_qwen8b_lr_20261109/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/x5_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=index,name,memory.used --format=csv || true
timeout --signal=TERM 10140 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x5_qwen8b_lr_20261109/x5_s1.py --scope 8b_codealpaca --stage generate
timeout --signal=TERM 6540 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x5_qwen8b_lr_20261109/x5_s1.py --scope 8b_codealpaca --stage capture
timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x5_qwen8b_lr_20261109/x5_bind.py --scope 8b_codealpaca
echo S1_DONE
