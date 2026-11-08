#!/bin/bash
# Submit L6 stage dev from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages' GPU jobs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l6
OUT=submitted_dev.txt; : > "$OUT"
declare -A ID
prev=""  # lane 0 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep dev/dev_lsq_r128_lr1e-3_chat.sbatch); ID[dev_lsq_r128_lr1e-3_chat]=$prev; echo "dev_lsq_r128_lr1e-3_chat $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep dev/dev_lsq_r128_lr1e-3_code.sbatch); ID[dev_lsq_r128_lr1e-3_code]=$prev; echo "dev_lsq_r128_lr1e-3_code $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep dev/dev_lsq_r128_lr1e-3_math.sbatch); ID[dev_lsq_r128_lr1e-3_math]=$prev; echo "dev_lsq_r128_lr1e-3_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep dev/dev_lsq_r128_lr1e-3_gsm.sbatch); ID[dev_lsq_r128_lr1e-3_gsm]=$prev; echo "dev_lsq_r128_lr1e-3_gsm $prev" | tee -a "$OUT"
prev=""  # lane 1 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep dev/dev_lsq_r128_lr1e-4_chat.sbatch); ID[dev_lsq_r128_lr1e-4_chat]=$prev; echo "dev_lsq_r128_lr1e-4_chat $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep dev/dev_lsq_r128_lr1e-4_code.sbatch); ID[dev_lsq_r128_lr1e-4_code]=$prev; echo "dev_lsq_r128_lr1e-4_code $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep dev/dev_lsq_r128_lr1e-4_math.sbatch); ID[dev_lsq_r128_lr1e-4_math]=$prev; echo "dev_lsq_r128_lr1e-4_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep dev/dev_lsq_r128_lr1e-4_gsm.sbatch); ID[dev_lsq_r128_lr1e-4_gsm]=$prev; echo "dev_lsq_r128_lr1e-4_gsm $prev" | tee -a "$OUT"
prev=""  # lane 2 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep dev/dev_xavier_r128_lr1e-3_chat.sbatch); ID[dev_xavier_r128_lr1e-3_chat]=$prev; echo "dev_xavier_r128_lr1e-3_chat $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep dev/dev_xavier_r128_lr1e-3_code.sbatch); ID[dev_xavier_r128_lr1e-3_code]=$prev; echo "dev_xavier_r128_lr1e-3_code $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep dev/dev_xavier_r128_lr1e-3_math.sbatch); ID[dev_xavier_r128_lr1e-3_math]=$prev; echo "dev_xavier_r128_lr1e-3_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep dev/dev_xavier_r128_lr1e-3_gsm.sbatch); ID[dev_xavier_r128_lr1e-3_gsm]=$prev; echo "dev_xavier_r128_lr1e-3_gsm $prev" | tee -a "$OUT"
prev=""  # lane 3 (1-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep dev/dev_xavier_r128_lr1e-4_chat.sbatch); ID[dev_xavier_r128_lr1e-4_chat]=$prev; echo "dev_xavier_r128_lr1e-4_chat $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep dev/dev_xavier_r128_lr1e-4_code.sbatch); ID[dev_xavier_r128_lr1e-4_code]=$prev; echo "dev_xavier_r128_lr1e-4_code $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep dev/dev_xavier_r128_lr1e-4_math.sbatch); ID[dev_xavier_r128_lr1e-4_math]=$prev; echo "dev_xavier_r128_lr1e-4_math $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep dev/dev_xavier_r128_lr1e-4_gsm.sbatch); ID[dev_xavier_r128_lr1e-4_gsm]=$prev; echo "dev_xavier_r128_lr1e-4_gsm $prev" | tee -a "$OUT"
