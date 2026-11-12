#!/bin/bash
#SBATCH --job-name=x6b-p2_eval_preflight
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=90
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
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6b_eval.py --ckpt e6_both_ref --task math --preflight || echo EVAL_FAILED math
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6b_eval.py --ckpt e6_both_ref --task gsm --preflight || echo EVAL_FAILED gsm
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6b_eval.py --ckpt e6_both_ref --task code --preflight || echo EVAL_FAILED code
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6b_eval.py --ckpt e6_both_ref --task chat --preflight || echo EVAL_FAILED chat
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6b_eval.py --native --task math --preflight || echo EVAL_FAILED math
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6b_eval.py --native --task gsm --preflight || echo EVAL_FAILED gsm
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6b_eval.py --native --task code --preflight || echo EVAL_FAILED code
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/x6_eq5_mechanics_20261110/x6b_eval.py --native --task chat --preflight || echo EVAL_FAILED chat
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/x6b/preflight_eval && cp -rn rebuttal/runs/x6_eq5_mechanics_20261110/x6b_eval/preflight_eval/. /home/yashas.kotre/spec_decode/rebuttal/x6b/preflight_eval/ && echo COPIED_BACK
