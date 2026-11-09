#!/bin/bash
#SBATCH --job-name=w2d-b1-math-fit-pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=20
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/w2d/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/w2d/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/w2d
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/w2d/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
ok=""; for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/w2d_t2_single_fits_20261109/required_files.sha256; then ok=1; break; fi; sleep 20; done; [ -n "$ok" ]
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
echo "W2D bundle $(sha256sum /home/yashas.kotre/spec_decode/rebuttal/w2d/code_bundle.tar | cut -d" " -f1) node $(hostname) free $(df -BG --output=avail /tmp/yashas.kotre/spec_decode | tail -1) start $(date -Is)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
/home/yashas.kotre/.venv/bin/python rebuttal/runs/w2d_t2_single_fits_20261109/build_manifest_w2d.py --domain math
/home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/w2d_t2_single_fits_20261109/w2d_fit.py --manifest rebuttal/runs/w2d_t2_single_fits_20261109/manifests/T2_math_w2d_20261109.json --preflight
echo "W2D_JOB_END $(date -Is)"
