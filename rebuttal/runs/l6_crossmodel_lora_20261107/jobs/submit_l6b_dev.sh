#!/bin/bash
# Submit L6 stage l6b_dev from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l6
OUT=submitted_l6b_dev.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_r128_lr1e-3_chat.sbatch); ID[b_dev_rectid_r128_lr1e-3_chat]=$prev; echo "b_dev_rectid_r128_lr1e-3_chat $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_map_r128_lr1e-3_chat.sbatch); ID[b_dev_rectid_map_r128_lr1e-3_chat]=$prev; echo "b_dev_rectid_map_r128_lr1e-3_chat $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_r128_lr1e-3_gsm.sbatch); ID[b_dev_rectid_r128_lr1e-3_gsm]=$prev; echo "b_dev_rectid_r128_lr1e-3_gsm $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_r128_lr1e-4_chat.sbatch); ID[b_dev_rectid_r128_lr1e-4_chat]=$prev; echo "b_dev_rectid_r128_lr1e-4_chat $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_map_r128_lr1e-4_chat.sbatch); ID[b_dev_rectid_map_r128_lr1e-4_chat]=$prev; echo "b_dev_rectid_map_r128_lr1e-4_chat $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_r128_lr1e-4_gsm.sbatch); ID[b_dev_rectid_r128_lr1e-4_gsm]=$prev; echo "b_dev_rectid_r128_lr1e-4_gsm $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_r128_lr1e-3_code.sbatch); ID[b_dev_rectid_r128_lr1e-3_code]=$prev; echo "b_dev_rectid_r128_lr1e-3_code $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_r128_lr1e-3_math.sbatch); ID[b_dev_rectid_r128_lr1e-3_math]=$prev; echo "b_dev_rectid_r128_lr1e-3_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_map_r128_lr1e-3_code.sbatch); ID[b_dev_rectid_map_r128_lr1e-3_code]=$prev; echo "b_dev_rectid_map_r128_lr1e-3_code $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_map_r128_lr1e-3_math.sbatch); ID[b_dev_rectid_map_r128_lr1e-3_math]=$prev; echo "b_dev_rectid_map_r128_lr1e-3_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_map_r128_lr1e-3_gsm.sbatch); ID[b_dev_rectid_map_r128_lr1e-3_gsm]=$prev; echo "b_dev_rectid_map_r128_lr1e-3_gsm $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_r128_lr1e-4_code.sbatch); ID[b_dev_rectid_r128_lr1e-4_code]=$prev; echo "b_dev_rectid_r128_lr1e-4_code $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_r128_lr1e-4_math.sbatch); ID[b_dev_rectid_r128_lr1e-4_math]=$prev; echo "b_dev_rectid_r128_lr1e-4_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_map_r128_lr1e-4_code.sbatch); ID[b_dev_rectid_map_r128_lr1e-4_code]=$prev; echo "b_dev_rectid_map_r128_lr1e-4_code $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_map_r128_lr1e-4_math.sbatch); ID[b_dev_rectid_map_r128_lr1e-4_math]=$prev; echo "b_dev_rectid_map_r128_lr1e-4_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep l6b_dev/b_dev_rectid_map_r128_lr1e-4_gsm.sbatch); ID[b_dev_rectid_map_r128_lr1e-4_gsm]=$prev; echo "b_dev_rectid_map_r128_lr1e-4_gsm $prev" | tee -a "$OUT"
