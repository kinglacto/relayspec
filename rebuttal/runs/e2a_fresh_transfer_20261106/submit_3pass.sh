#!/bin/bash
# E2a A2: submit the 12 jobs in dependency lanes (Turing login node). At most --lanes GPUs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_e2a3
OUT=submitted_3pass.txt; : >> "$OUT"
prev=""  # lane 0
dep=""
prev=$(sbatch --parsable $dep jobs_3pass/T1_code_p1.sbatch); echo "T1_code_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs_3pass/T4_math_p1.sbatch); echo "T4_math_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs_3pass/T4_code_p1.sbatch); echo "T4_code_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs_3pass/T4_codealpaca_p1.sbatch); echo "T4_codealpaca_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs_3pass/T1_codealpaca_p1.sbatch); echo "T1_codealpaca_p1 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs_3pass/T4_gsm_p1.sbatch); echo "T4_gsm_p1 $prev" | tee -a "$OUT"
prev=""  # lane 1
dep=""
prev=$(sbatch --parsable $dep jobs_3pass/T1_code_p2.sbatch); echo "T1_code_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs_3pass/T4_math_p2.sbatch); echo "T4_math_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs_3pass/T4_code_p2.sbatch); echo "T4_code_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs_3pass/T4_codealpaca_p2.sbatch); echo "T4_codealpaca_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs_3pass/T1_codealpaca_p2.sbatch); echo "T1_codealpaca_p2 $prev" | tee -a "$OUT"
dep="--dependency=afterany:$prev"
prev=$(sbatch --parsable $dep jobs_3pass/T4_gsm_p2.sbatch); echo "T4_gsm_p2 $prev" | tee -a "$OUT"
