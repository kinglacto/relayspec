#!/usr/bin/env bash
#SBATCH --job-name=t1-mse-auf-eval
#SBATCH --partition=u22
#SBATCH --nodelist=node09
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=260G
#SBATCH --time=10:00:00
#SBATCH --chdir=/tmp/yashas.kotre/spec_decode
#SBATCH --output=/tmp/yashas.kotre/spec_decode/experiments/dflash_mse_auf_20260914/orchestration/slurm-%j.log
set -euo pipefail
# Bounded allocation; coordinator launches exact exclusive one-GPU steps.
timeout 35900 sleep 35900
