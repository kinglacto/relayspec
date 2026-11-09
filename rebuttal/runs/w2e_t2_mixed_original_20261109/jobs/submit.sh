#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/w2e
: > submitted.txt
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-math-native-p0.sbatch); echo "w2e-math-native-p0 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-gsm-native-p0.sbatch); echo "w2e-gsm-native-p0 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-ca-native-p0.sbatch); echo "w2e-ca-native-p0 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-math-native-p1.sbatch); echo "w2e-math-native-p1 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-gsm-native-p1.sbatch); echo "w2e-gsm-native-p1 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-ca-native-p1.sbatch); echo "w2e-ca-native-p1 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-math-native-p2.sbatch); echo "w2e-math-native-p2 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-gsm-native-p2.sbatch); echo "w2e-gsm-native-p2 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-ca-native-p2.sbatch); echo "w2e-ca-native-p2 $prev" | tee -a submitted.txt
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-math-mapped-p0.sbatch); echo "w2e-math-mapped-p0 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-gsm-mapped-p0.sbatch); echo "w2e-gsm-mapped-p0 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-ca-mapped-p0.sbatch); echo "w2e-ca-mapped-p0 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-math-mapped-p1.sbatch); echo "w2e-math-mapped-p1 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-gsm-mapped-p1.sbatch); echo "w2e-gsm-mapped-p1 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-ca-mapped-p1.sbatch); echo "w2e-ca-mapped-p1 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-math-mapped-p2.sbatch); echo "w2e-math-mapped-p2 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-gsm-mapped-p2.sbatch); echo "w2e-gsm-mapped-p2 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2e-ca-mapped-p2.sbatch); echo "w2e-ca-mapped-p2 $prev" | tee -a submitted.txt
