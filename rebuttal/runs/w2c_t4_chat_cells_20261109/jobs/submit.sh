#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/w2c
: > submitted.txt
prev=""
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2c-can-chatfit-20260922.sbatch); echo "w2c-can-chatfit-20260922 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2c-mat-native.sbatch); echo "w2c-mat-native $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2c-mat-numina43.sbatch); echo "w2c-mat-numina43 $prev" | tee -a submitted.txt
prev="62044"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2c-can-chatfit-20260923.sbatch); echo "w2c-can-chatfit-20260923 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2c-can-native.sbatch); echo "w2c-can-native $prev" | tee -a submitted.txt
prev="62044"
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2c-can-chatfit-20260924.sbatch); echo "w2c-can-chatfit-20260924 $prev" | tee -a submitted.txt
dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep w2c-mat-numina44.sbatch); echo "w2c-mat-numina44 $prev" | tee -a submitted.txt
