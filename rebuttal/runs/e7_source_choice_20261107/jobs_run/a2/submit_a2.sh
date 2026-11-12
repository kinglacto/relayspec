#!/bin/bash
# Submit E7 a2 from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e7
OUT=submitted_a2.txt; if [ -e "$OUT" ]; then echo "$OUT exists: already submitted"; exit 1; fi; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a2/gen_s00.sbatch); ID[gen_s00]=$prev; echo "gen_s00 $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a2/gen_s01.sbatch); ID[gen_s01]=$prev; echo "gen_s01 $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a2/gen_s02.sbatch); ID[gen_s02]=$prev; echo "gen_s02 $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a2/gen_s03.sbatch); ID[gen_s03]=$prev; echo "gen_s03 $prev" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[gen_s00]}:${ID[gen_s01]}:${ID[gen_s02]}:${ID[gen_s03]} a2/gen_finalize.sbatch); ID[gen_finalize]=$id; echo "gen_finalize $id" | tee -a "$OUT"
id=$(sbatch --parsable --dependency=afterok:${ID[gen_finalize]} a2/paper_t3_overlap.sbatch); ID[paper_t3_overlap]=$id; echo "paper_t3_overlap $id" | tee -a "$OUT"
