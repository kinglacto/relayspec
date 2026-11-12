#!/bin/bash
#SBATCH --job-name=e7-evpf_T5_code_p0
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20
#SBATCH --signal=TERM@60
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/e7/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/e7/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
echo "87872e708552f8b375fe9d9ade50b1face52583472b4f86bb708090013239acd  /home/yashas.kotre/spec_decode/rebuttal/e7/e7_base_v01.tar" | sha256sum --quiet -c -
echo "f2a985acccea142a803101d0467ee9e29721f46e6a3fbd1e21005c6c92134b7b  /home/yashas.kotre/spec_decode/rebuttal/e7/e7_state_v14.tar" | sha256sum --quiet -c -
for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock bash -c "tar -xf /home/yashas.kotre/spec_decode/rebuttal/e7/e7_base_v01.tar -C /tmp/yashas.kotre/spec_decode && tar -xf /home/yashas.kotre/spec_decode/rebuttal/e7/e7_state_v14.tar -C /tmp/yashas.kotre/spec_decode && sha256sum --quiet -c rebuttal/runs/e7_source_choice_20261107/required_files.sha256"; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
export E7_BUNDLE_SHA256=87872e708552f8b375fe9d9ade50b1face52583472b4f86bb708090013239acd+f2a985acccea142a803101d0467ee9e29721f46e6a3fbd1e21005c6c92134b7b E7_BUNDLE_VERSION=v14
echo "E7 bundle $E7_BUNDLE_VERSION $E7_BUNDLE_SHA256 host $(hostname) job ${SLURM_JOB_ID}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader || true
relay() { f=$1; s=$2; if [ ! -f "$f" ]; then mkdir -p "$(dirname "$f")"; ssh -o BatchMode=yes node08 cat "/tmp/yashas.kotre/spec_decode/$f" > "$f.relay.$SLURM_JOB_ID"; echo "$s  $f.relay.$SLURM_JOB_ID" | sha256sum -c - && mv -n "$f.relay.$SLURM_JOB_ID" "$f"; fi; echo "$s  $f" | sha256sum -c -; }
relay rebuttal/runs/e7_source_choice_20261107/fits/T3_subsete7_20261107_fivew/export/overrides.safetensors c3e700519c2152e0c9397d63270fc355715d689ff54dc7d495d8b4be23a1a067
relay rebuttal/runs/e7_source_choice_20261107/fits/T5_subsete7_20261107_fivew/export/overrides.safetensors 8b5fb814850d2f64a73ab9b3903ea77047709f41b08d5eaa23054cff6eb494c0
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/node_check.py --role eval --pair T5
timeout --signal=TERM 1050 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/e7_eval.py --pair T5 --task code --method mapped --checkpoint rebuttal/runs/e7_source_choice_20261107/fits/T5_subsete7_20261107_fivew/export/overrides.safetensors --temperature 0 --timing-pass 0 --preflight
