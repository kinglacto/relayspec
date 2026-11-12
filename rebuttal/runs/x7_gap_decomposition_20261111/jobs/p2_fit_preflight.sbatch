#!/bin/bash
#SBATCH --job-name=x7-p2_fit_preflight
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=18
#SBATCH --mem=128G
#SBATCH --time=45
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/x7/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/x7/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/x7/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/x7_gap_decomposition_20261111/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export X7_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/x7/code_bundle.tar | cut -c1-64)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
nvidia-smi --query-gpu=name,memory.used --format=csv
for a in e5_hybrid_l0.1 e5_hybrid_l1 e10_mse25_lr1e-3; do /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/x7_gap_decomposition_20261111/fit_x7.py --arm $a --preflight; done
/home/yashas.kotre/.venv/bin/python rebuttal/runs/x7_gap_decomposition_20261111/x7_gaps.py --part B --arms e5_hybrid_l0.1,e5_hybrid_l1,e10_mse25_lr1e-3 --preflight
