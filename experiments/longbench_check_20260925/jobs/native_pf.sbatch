#!/bin/bash
#SBATCH --job-name=lb-native-pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=30
#SBATCH --output=/home/yashas.kotre/spec_decode/longbench_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/longbench_logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.lb-extract.lock tar -xf /home/yashas.kotre/spec_decode/longbench_check_20260925.tar -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM 1740 /home/yashas.kotre/opsd/.venv/bin/python experiments/longbench_check_20260925/longbench_eval.py --method native --preflight
