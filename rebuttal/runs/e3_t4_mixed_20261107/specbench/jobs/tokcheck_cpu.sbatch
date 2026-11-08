#!/bin/bash
#SBATCH --job-name=e3sb-tokcheck-cpu
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=20
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/e3_specbench/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/e3_specbench/%x-%j.err
set -euo pipefail
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3_specbench /tmp/yashas.kotre/spec_decode
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
echo "e3-specbench $SLURM_JOB_ID host $(hostname) bundle $(sha256sum /home/yashas.kotre/spec_decode/rebuttal/code_bundle.tar | cut -c1-64)"
for i in 1 2 3 4 5; do   # tokenization check under the shared extraction lock, with retries
  if flock -s /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock timeout --signal=TERM 900 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e3_t4_mixed_20261107/specbench/check_tokenization.py; then break; fi
  [ "$i" = 5 ] && { echo "E3-SB: tokenization check failed" >&2; exit 4; }; sleep $((10 * i))
done
