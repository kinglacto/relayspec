#!/bin/bash
#SBATCH --job-name=e7-cap_T3_s00
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=125
#SBATCH --signal=TERM@60
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/e7/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/e7/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
echo "87872e708552f8b375fe9d9ade50b1face52583472b4f86bb708090013239acd  /home/yashas.kotre/spec_decode/rebuttal/e7/e7_base_v01.tar" | sha256sum --quiet -c -
echo "56d54880cda18a5c6a4cf57eeef633e7259e61711e261c0f6824fa2ecc3242f1  /home/yashas.kotre/spec_decode/rebuttal/e7/e7_state_v05.tar" | sha256sum --quiet -c -
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e7/e7_base_v01.tar -C /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e7/e7_state_v05.tar -C /tmp/yashas.kotre/spec_decode
for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/e7_source_choice_20261107/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
export E7_BUNDLE_SHA256=87872e708552f8b375fe9d9ade50b1face52583472b4f86bb708090013239acd+56d54880cda18a5c6a4cf57eeef633e7259e61711e261c0f6824fa2ecc3242f1 E7_BUNDLE_VERSION=v05
echo "E7 bundle $E7_BUNDLE_VERSION $E7_BUNDLE_SHA256 host $(hostname) job ${SLURM_JOB_ID}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader || true
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/node_check.py --role capture --pair T3
timeout --signal=TERM 7350 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/e7_collect.py --stage capture --pair T3 --shard-index 0 --shard-count 2
