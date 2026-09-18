#!/usr/bin/env bash
#SBATCH --job-name=t1-mse-auf-extra
#SBATCH --partition=u22
#SBATCH --nodelist=node08
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=65G
#SBATCH --time=07:00:00
#SBATCH --chdir=/tmp/yashas.kotre/spec_decode
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/dflash_mse_auf_20260914/orchestration/slurm-%j.log
set -euo pipefail
# Bounded allocation; coordinator launches exact exclusive one-GPU steps.
timeout 25100 sleep 25100
