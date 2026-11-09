#!/bin/bash
#SBATCH --job-name=w2f-mapped_chat_s20260923-p2
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=140
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/w2f/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/w2f/%x-%j.err
set -euo pipefail
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/w2f
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/w2f/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
flock -s /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/e3_t4_mixed_20261107/specbench/node_check.py --arm mapped_chat_s20260923 --stage full
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/w2f_t4_specbench_passes_20261109/w2f_eval.py --shard 0 --pair T4 --task chat --method mapped --temperature 0 --timing-pass 2 --checkpoint /home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_chat_20260923_fivew/export/overrides.safetensors
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/w2f_t4_specbench_passes_20261109/w2f_eval.py --shard 1 --pair T4 --task chat --method mapped --temperature 0 --timing-pass 2 --checkpoint /home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_chat_20260923_fivew/export/overrides.safetensors
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/w2f_t4_specbench_passes_20261109/w2f_eval.py --shard 2 --pair T4 --task chat --method mapped --temperature 0 --timing-pass 2 --checkpoint /home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_chat_20260923_fivew/export/overrides.safetensors
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/w2f_t4_specbench_passes_20261109/w2f_eval.py --shard 3 --pair T4 --task chat --method mapped --temperature 0 --timing-pass 2 --checkpoint /home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_chat_20260923_fivew/export/overrides.safetensors
