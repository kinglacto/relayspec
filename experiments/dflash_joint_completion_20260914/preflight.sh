#!/bin/bash
#SBATCH --job-name=joint-paper-gates
#SBATCH --partition=u22
#SBATCH --nodelist=node09
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --time=01:00:00
#SBATCH --chdir=/tmp/yashas.kotre/spec_decode
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/dflash_joint_completion_20260914/slurm-%j.log
set -euo pipefail
export OMP_NUM_THREADS=4
export HF_HOME=$PWD/.cache/huggingface
export XDG_CACHE_HOME=$PWD/.cache
export TRITON_CACHE_DIR=$PWD/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=$PWD/.cache/torchinductor
export VLLM_CONFIG_ROOT=$PWD/.cache/vllm-config
R=experiments/dflash_joint_completion_20260914
PY=/home/yashas.kotre/opsd/.venv/bin/python
$PY "$R/prepare.py"
for method in ar native mapped; do
 srun --exclusive --exact --ntasks=1 --gres=gpu:1 --cpus-per-task=6 --mem=55G "$PY" "$R/serving.py" --method "$method" --preflight > "$R/gate-$method.log" 2>&1 &
done
srun --exclusive --exact --ntasks=1 --gres=gpu:1 --cpus-per-task=6 --mem=55G bash "$R/mechanism_gate.sh" > "$R/gate-mechanism.log" 2>&1 &
wait
