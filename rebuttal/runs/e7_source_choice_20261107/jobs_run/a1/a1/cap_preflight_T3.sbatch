#!/bin/bash
#SBATCH --job-name=e7-cap_preflight_T3
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=30
#SBATCH --signal=TERM@60
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/e7/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/e7/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
echo "87872e708552f8b375fe9d9ade50b1face52583472b4f86bb708090013239acd  /home/yashas.kotre/spec_decode/rebuttal/e7/e7_base_v01.tar" | sha256sum --quiet -c -
echo "eb6d112cea4e5e895e56f532a45e9935ca353a7af2ebf8ff42b9784ea4d1595b  /home/yashas.kotre/spec_decode/rebuttal/e7/e7_state_v03.tar" | sha256sum --quiet -c -
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e7/e7_base_v01.tar -C /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e7/e7_state_v03.tar -C /tmp/yashas.kotre/spec_decode
for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/e7_source_choice_20261107/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
export E7_BUNDLE_SHA256=87872e708552f8b375fe9d9ade50b1face52583472b4f86bb708090013239acd+eb6d112cea4e5e895e56f532a45e9935ca353a7af2ebf8ff42b9784ea4d1595b E7_BUNDLE_VERSION=v03
echo "E7 bundle $E7_BUNDLE_VERSION $E7_BUNDLE_SHA256 host $(hostname) job ${SLURM_JOB_ID}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader || true
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/node_check.py --role capture --pair T3
timeout --signal=TERM 1650 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/e7_collect.py --stage capture --pair T3 --preflight
