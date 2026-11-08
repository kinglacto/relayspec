#!/bin/bash
#SBATCH --job-name=e7-evpf_T3_chat_p0
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20
#SBATCH --signal=TERM@60
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_e7/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_e7/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e7_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
export E7_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/e7_code_bundle.tar | cut -c1-64)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/node_check.py --role eval --pair T3
timeout --signal=TERM 1050 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e7_source_choice_20261107/e7_eval.py --pair T3 --task chat --method mapped --checkpoint rebuttal/runs/e7_source_choice_20261107/fits/T3_subsete7_20261107_fivew/export/overrides.safetensors --temperature 0 --timing-pass 0 --preflight
