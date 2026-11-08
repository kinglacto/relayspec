#!/bin/bash
# Submit stage s1 (Turing login node). Renders only; review README gates first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l1
OUT=submitted_s1.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep s1/gen_math.sbatch); ID[gen_math]=$prev; echo "gen_math $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep s1/gen_nanocoder.sbatch); ID[gen_nanocoder]=$prev; echo "gen_nanocoder $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep s1/cap_kicad.sbatch); ID[cap_kicad]=$prev; echo "cap_kicad $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[gen_math]} s1/cap_math.sbatch); ID[cap_math]=$id; echo "cap_math $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[gen_nanocoder]} s1/cap_nanocoder.sbatch); ID[cap_nanocoder]=$id; echo "cap_nanocoder $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[cap_math]} s1/bind_math.sbatch); ID[bind_math]=$id; echo "bind_math $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[cap_kicad]} s1/bind_kicad.sbatch); ID[bind_kicad]=$id; echo "bind_kicad $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[cap_nanocoder]} s1/bind_nanocoder.sbatch); ID[bind_nanocoder]=$id; echo "bind_nanocoder $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[bind_math]}:${ID[bind_kicad]}:${ID[bind_nanocoder]} s1/pca.sbatch); ID[pca]=$id; echo "pca $id" | tee -a "$OUT"
