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
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/e7/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/e7/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
echo "87872e708552f8b375fe9d9ade50b1face52583472b4f86bb708090013239acd  /home/yashas.kotre/spec_decode/rebuttal/e7/e7_base_v01.tar" | sha256sum --quiet -c -
echo "f648dca4fd09e2f4f82ed39c1b0fd7809889fb70389421048cee7b4024d66dd1  /home/yashas.kotre/spec_decode/rebuttal/e7/e7_state_v10.tar" | sha256sum --quiet -c -
for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock bash -c "tar -xf /home/yashas.kotre/spec_decode/rebuttal/e7/e7_base_v01.tar -C /tmp/yashas.kotre/spec_decode && tar -xf /home/yashas.kotre/spec_decode/rebuttal/e7/e7_state_v10.tar -C /tmp/yashas.kotre/spec_decode && sha256sum --quiet -c rebuttal/runs/e7_source_choice_20261107/required_files.sha256"; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
export E7_BUNDLE_SHA256=87872e708552f8b375fe9d9ade50b1face52583472b4f86bb708090013239acd+f648dca4fd09e2f4f82ed39c1b0fd7809889fb70389421048cee7b4024d66dd1 E7_BUNDLE_VERSION=v10
echo "E7 bundle $E7_BUNDLE_VERSION $E7_BUNDLE_SHA256 host $(hostname) job ${SLURM_JOB_ID}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader || true
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/node_check.py --role fit --pair T5
/home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/snapshot_watch.py --pair T5 --preflight > /home/yashas.kotre/spec_decode/rebuttal/logs/e7/fit_preflight_T5-watch-$SLURM_JOB_ID.log 2>&1 &
WATCH=$!
timeout --signal=TERM 1650 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/build_manifest.py --pair T5
timeout --signal=TERM 1650 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/e7_source_choice_20261107/e7_fit.py --manifest rebuttal/runs/e7_source_choice_20261107/manifests/T5_e7_20261107.json --preflight
wait $WATCH
