#!/bin/bash
# Submit E7 a4 from the Turing login node. Renders only; check the README gate first.
# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e7
OUT=submitted_a4.txt; if [ -e "$OUT" ]; then echo "$OUT exists: already submitted"; exit 1; fi; : > "$OUT"
declare -A ID
prev=""  # lane 0 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s00.sbatch); ID[align_s00]=$prev; echo "align_s00 $prev" | tee -a "$OUT"
prev=""  # lane 1 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s01.sbatch); ID[align_s01]=$prev; echo "align_s01 $prev" | tee -a "$OUT"
prev=""  # lane 2 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s02.sbatch); ID[align_s02]=$prev; echo "align_s02 $prev" | tee -a "$OUT"
prev=""  # lane 3 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s03.sbatch); ID[align_s03]=$prev; echo "align_s03 $prev" | tee -a "$OUT"
prev=""  # lane 4 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s04.sbatch); ID[align_s04]=$prev; echo "align_s04 $prev" | tee -a "$OUT"
prev=""  # lane 5 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s05.sbatch); ID[align_s05]=$prev; echo "align_s05 $prev" | tee -a "$OUT"
prev=""  # lane 6 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s06.sbatch); ID[align_s06]=$prev; echo "align_s06 $prev" | tee -a "$OUT"
prev=""  # lane 7 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s07.sbatch); ID[align_s07]=$prev; echo "align_s07 $prev" | tee -a "$OUT"
prev=""  # lane 8 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s08.sbatch); ID[align_s08]=$prev; echo "align_s08 $prev" | tee -a "$OUT"
prev=""  # lane 9 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s09.sbatch); ID[align_s09]=$prev; echo "align_s09 $prev" | tee -a "$OUT"
prev=""  # lane 10 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s10.sbatch); ID[align_s10]=$prev; echo "align_s10 $prev" | tee -a "$OUT"
prev=""  # lane 11 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s11.sbatch); ID[align_s11]=$prev; echo "align_s11 $prev" | tee -a "$OUT"
prev=""  # lane 12 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s12.sbatch); ID[align_s12]=$prev; echo "align_s12 $prev" | tee -a "$OUT"
prev=""  # lane 13 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s13.sbatch); ID[align_s13]=$prev; echo "align_s13 $prev" | tee -a "$OUT"
prev=""  # lane 14 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s14.sbatch); ID[align_s14]=$prev; echo "align_s14 $prev" | tee -a "$OUT"
prev=""  # lane 15 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s15.sbatch); ID[align_s15]=$prev; echo "align_s15 $prev" | tee -a "$OUT"
prev=""  # lane 16 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s16.sbatch); ID[align_s16]=$prev; echo "align_s16 $prev" | tee -a "$OUT"
prev=""  # lane 17 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s17.sbatch); ID[align_s17]=$prev; echo "align_s17 $prev" | tee -a "$OUT"
prev=""  # lane 18 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s18.sbatch); ID[align_s18]=$prev; echo "align_s18 $prev" | tee -a "$OUT"
prev=""  # lane 19 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s19.sbatch); ID[align_s19]=$prev; echo "align_s19 $prev" | tee -a "$OUT"
prev=""  # lane 20 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s20.sbatch); ID[align_s20]=$prev; echo "align_s20 $prev" | tee -a "$OUT"
prev=""  # lane 21 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s21.sbatch); ID[align_s21]=$prev; echo "align_s21 $prev" | tee -a "$OUT"
prev=""  # lane 22 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s22.sbatch); ID[align_s22]=$prev; echo "align_s22 $prev" | tee -a "$OUT"
prev=""  # lane 23 (0-GPU jobs)
dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"
prev=$(sbatch --parsable $dep a4/align_s23.sbatch); ID[align_s23]=$prev; echo "align_s23 $prev" | tee -a "$OUT"
