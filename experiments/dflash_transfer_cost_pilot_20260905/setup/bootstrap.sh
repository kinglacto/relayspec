#!/bin/bash
#SBATCH --job-name=sd-cost-setup
#SBATCH --partition=u22
#SBATCH --nodelist=node12
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/tmp/yashas.kotre/spec_decode/bootstrap-cost-%j.out
set -eu
umask 077
cd /tmp/yashas.kotre/spec_decode
mkdir -p experiments/dflash_transfer_cost_pilot_20260905/{common,setup,validation,features,variants,evaluation}
printf '{"phase":"setup","bootstrap_job":"%s"}\n' "$SLURM_JOB_ID" > experiments/dflash_transfer_cost_pilot_20260905/state.json
timeout 7100 sleep 7000
