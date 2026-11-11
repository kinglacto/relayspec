#!/bin/bash
#SBATCH --job-name=x6-d_fused_n4096
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=105
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/x6/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/x6/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/x6
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/x6/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/x6_eq5_mechanics_20261110/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export X6_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/x6/code_bundle.tar | cut -c1-64)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
timeout --signal=TERM 1500 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6_eval.py --ckpt fused_n4096 --task math
timeout --signal=TERM 1500 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6_eval.py --ckpt fused_n4096 --task gsm
timeout --signal=TERM 1500 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6_eval.py --ckpt fused_n4096 --task code
timeout --signal=TERM 1500 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6_eval.py --ckpt fused_n4096 --task chat
