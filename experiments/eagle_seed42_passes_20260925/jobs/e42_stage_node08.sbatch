#!/bin/bash
#SBATCH --job-name=e42_stage_node08
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=15
#SBATCH --output=/home/yashas.kotre/spec_decode/eagle_seed42_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/eagle_seed42_logs/%x-%j.err
# Copy the seed-42 math/nanocoder exports and release receipts (staged in home from node07) to node08; verify sha256.
set -euo pipefail
S=/tmp/yashas.kotre/spec_decode/experiments/eagle_seed42_passes_20260925/seed42_stage
H=/home/yashas.kotre/spec_decode/eagle_seed42_stage
mkdir -p $S/runs $S/validation
for d in math nanocoder; do
  [ -e $S/runs/$d/export/model.safetensors ] || { mkdir -p $S/runs/$d/export; cp $H/runs/$d/export/model.safetensors $H/runs/$d/export/config.json $S/runs/$d/export/; }
  [ -e $S/validation/$d.json ] || cp $H/validation/$d.json $S/validation/
done
cd $S && sha256sum -c $H/sha256.txt
