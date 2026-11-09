#!/bin/bash
#SBATCH --job-name=x3-relay-b2
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=20
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/x3/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/x3/%x-%j.err
set -euo pipefail
N=/tmp/yashas.kotre/spec_decode
cd $N
flock $N/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/x3/code_bundle.tar -C $N
export OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1
/home/yashas.kotre/.venv/bin/python rebuttal/runs/x3_eagle_lr_20261109/x3_relay.py --domains math,nanocoder
