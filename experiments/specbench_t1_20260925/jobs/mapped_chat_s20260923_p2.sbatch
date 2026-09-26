#!/bin/bash
#SBATCH --job-name=sb-mapped_chat_s20260923-p2
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=170
#SBATCH --output=/home/yashas.kotre/spec_decode/specbench_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/specbench_logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.sb-extract.lock tar -xf /home/yashas.kotre/spec_decode/specbench_t1_20260925.tar -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
test -s experiments/paper_expansion_20260919/fits/T1_subsetmatched_chat_20260923_fivew/export/overrides.safetensors
timeout --signal=TERM 2400 /home/yashas.kotre/opsd/.venv/bin/python experiments/specbench_t1_20260925/specbench_eval.py --shard 0 --pair T1 --task chat --method mapped --temperature 0 --timing-pass 2 --checkpoint experiments/paper_expansion_20260919/fits/T1_subsetmatched_chat_20260923_fivew/export/overrides.safetensors
timeout --signal=TERM 2400 /home/yashas.kotre/opsd/.venv/bin/python experiments/specbench_t1_20260925/specbench_eval.py --shard 1 --pair T1 --task chat --method mapped --temperature 0 --timing-pass 2 --checkpoint experiments/paper_expansion_20260919/fits/T1_subsetmatched_chat_20260923_fivew/export/overrides.safetensors
timeout --signal=TERM 2400 /home/yashas.kotre/opsd/.venv/bin/python experiments/specbench_t1_20260925/specbench_eval.py --shard 2 --pair T1 --task chat --method mapped --temperature 0 --timing-pass 2 --checkpoint experiments/paper_expansion_20260919/fits/T1_subsetmatched_chat_20260923_fivew/export/overrides.safetensors
timeout --signal=TERM 2400 /home/yashas.kotre/opsd/.venv/bin/python experiments/specbench_t1_20260925/specbench_eval.py --shard 3 --pair T1 --task chat --method mapped --temperature 0 --timing-pass 2 --checkpoint experiments/paper_expansion_20260919/fits/T1_subsetmatched_chat_20260923_fivew/export/overrides.safetensors
