#!/bin/bash
#SBATCH --job-name=e7-align_s11
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=2
#SBATCH --mem=15G
#SBATCH --time=150
#SBATCH --signal=TERM@60
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/e7/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/e7/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
echo "87872e708552f8b375fe9d9ade50b1face52583472b4f86bb708090013239acd  /home/yashas.kotre/spec_decode/rebuttal/e7/e7_base_v01.tar" | sha256sum --quiet -c -
echo "b64b8096f890c9e55e51b040e0edd971441b6d891743873a6bc6401e009b6776  /home/yashas.kotre/spec_decode/rebuttal/e7/e7_state_v06.tar" | sha256sum --quiet -c -
for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock bash -c "tar -xf /home/yashas.kotre/spec_decode/rebuttal/e7/e7_base_v01.tar -C /tmp/yashas.kotre/spec_decode && tar -xf /home/yashas.kotre/spec_decode/rebuttal/e7/e7_state_v06.tar -C /tmp/yashas.kotre/spec_decode && sha256sum --quiet -c rebuttal/runs/e7_source_choice_20261107/required_files.sha256"; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
export E7_BUNDLE_SHA256=87872e708552f8b375fe9d9ade50b1face52583472b4f86bb708090013239acd+b64b8096f890c9e55e51b040e0edd971441b6d891743873a6bc6401e009b6776 E7_BUNDLE_VERSION=v06
echo "E7 bundle $E7_BUNDLE_VERSION $E7_BUNDLE_SHA256 host $(hostname) job ${SLURM_JOB_ID}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/node_check.py --role align --pair T5
timeout --signal=TERM 8850 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/e7_align.py --stage full --shard-index 11 --shard-count 24 --workers 2
