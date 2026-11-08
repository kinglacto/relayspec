#!/bin/bash
#SBATCH --job-name=e7-fit_preflight_T5
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=30
#SBATCH --signal=USR1@120
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_e7/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_e7/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e7_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
export E7_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/e7_code_bundle.tar | cut -c1-64)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/node_check.py --role fit --pair T5
/home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/snapshot_watch.py --pair T5 --preflight > /home/yashas.kotre/spec_decode/rebuttal/logs_e7/fit_preflight_T5-watch-$SLURM_JOB_ID.log 2>&1 &
WATCH=$!
timeout --signal=TERM 1650 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/build_manifest.py --pair T5
timeout --signal=TERM 1650 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/e7_source_choice_20261107/e7_fit.py --manifest rebuttal/runs/e7_source_choice_20261107/manifests/T5_e7_20261107.json --preflight
wait $WATCH
