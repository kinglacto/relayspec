#!/bin/bash
#SBATCH --job-name=t1o-c1-pf-e10-mse25-lr1e-4
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=45
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/t1o/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/t1o/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/t1o
df -h /tmp/yashas.kotre/spec_decode | tail -1
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/t1o/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/t1_objectives_20261107/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export T1O_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/t1o/code_bundle.tar | cut -c1-64)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
timeout --signal=TERM 660 /home/yashas.kotre/.venv/bin/python rebuttal/runs/t1_objectives_20261107/t1o_eval.py --arm e10_mse25_lr1e-4 --task math --timing-pass 0 --preflight
timeout --signal=TERM 660 /home/yashas.kotre/.venv/bin/python rebuttal/runs/t1_objectives_20261107/t1o_eval.py --arm e10_mse25_lr1e-4 --task gsm --timing-pass 0 --preflight
timeout --signal=TERM 660 /home/yashas.kotre/.venv/bin/python rebuttal/runs/t1_objectives_20261107/t1o_eval.py --arm e10_mse25_lr1e-4 --task code --timing-pass 0 --preflight
timeout --signal=TERM 660 /home/yashas.kotre/.venv/bin/python rebuttal/runs/t1_objectives_20261107/t1o_eval.py --arm e10_mse25_lr1e-4 --task chat --timing-pass 0 --preflight
