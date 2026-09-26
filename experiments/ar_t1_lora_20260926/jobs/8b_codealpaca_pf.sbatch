#!/bin/bash
#SBATCH --job-name=art1-8b_codealpaca-pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=30
#SBATCH --output=/home/yashas.kotre/spec_decode/art1_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/art1_logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
# Unpack into a staging folder, then atomically rename changed files into place, so a job that is
# starting up never reads a half-extracted file (the 2026-09-26 00:28 t1d-T2 failure).
flock /tmp/yashas.kotre/spec_decode/.art1-extract.lock bash -c '
  S=$(mktemp -d /tmp/yashas.kotre/art1-stage.XXXXXX); tar -xf /home/yashas.kotre/spec_decode/ar_t1_lora_20260926.tar -C "$S"
  (cd "$S" && find . -type f) | while read -r f; do
    cmp -s "$S/$f" "$f" || { mkdir -p "$(dirname "$f")"; cp "$S/$f" "$f.part.$$" && mv -f "$f.part.$$" "$f"; }
  done'
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM 1740 /home/yashas.kotre/opsd/.venv/bin/python experiments/ar_t1_lora_20260926/ar_eval.py --size 8b --domain codealpaca --method ar --temperature 1 --timing-pass 0 --preflight
