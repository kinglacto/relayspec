#!/bin/bash
#SBATCH --job-name=l1b-exportidx_s1_s43_nanocoder
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=60
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_l1b/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_l1b/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l1b_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/l1_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for i in 1 2 3 4 5; do   # prerequisite/hash check under the extraction lock; lock released between attempts
  if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/l1b_lowrank_maps_20261107/l1b_node_check.py --role export; then break; fi
  [ "$i" = 5 ] && { echo "L1b: node check failed"; exit 4; }; sleep $((5 * i))
done
exec timeout --signal=TERM 3540 /home/yashas.kotre/.venv/bin/python rebuttal/runs/l1b_lowrank_maps_20261107/l1b_export_index.py --stage s1 --subset 43 --domain nanocoder
