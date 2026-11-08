#!/bin/bash
#SBATCH --job-name=l45-archive-preflight-v1
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=5
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_l45/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_l45/%x-%j.err
# README Amendment A2: keep the pre-A2 fit preflights (renamed, not deleted) so the 15 preflights rerun on the amended code.
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/rebuttal/runs/l45_maps_vs_lora_20261107
test -d preflight && test ! -e preflight_v1_preA2
mv preflight preflight_v1_preA2
ls preflight_v1_preA2 | wc -l
