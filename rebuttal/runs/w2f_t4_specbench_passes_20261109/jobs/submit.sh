#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: > submitted.txt
prev=""; first="afterany:62053"
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-can-chatfit-20260922-p1.sbatch); echo "w2c-can-chatfit-20260922-p1 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-can-chatfit-20260924-p1.sbatch); echo "w2c-can-chatfit-20260924-p1 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-mat-numina43-p1.sbatch); echo "w2c-mat-numina43-p1 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-mat-native-p1.sbatch); echo "w2c-mat-native-p1 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-can-chatfit-20260923-p2.sbatch); echo "w2c-can-chatfit-20260923-p2 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-mat-numina44-p2.sbatch); echo "w2c-mat-numina44-p2 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2f-mapped_chat_s20260922-p1.sbatch); echo "w2f-mapped_chat_s20260922-p1 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2f-mapped_numina_subset44-p2.sbatch); echo "w2f-mapped_numina_subset44-p2 $prev" | tee -a submitted.txt
prev=""; first="afterany:62053"
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-can-chatfit-20260923-p1.sbatch); echo "w2c-can-chatfit-20260923-p1 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-can-native-p1.sbatch); echo "w2c-can-native-p1 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-mat-numina44-p1.sbatch); echo "w2c-mat-numina44-p1 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-can-chatfit-20260922-p2.sbatch); echo "w2c-can-chatfit-20260922-p2 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-can-chatfit-20260924-p2.sbatch); echo "w2c-can-chatfit-20260924-p2 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-mat-native-p2.sbatch); echo "w2c-mat-native-p2 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2f-mapped_chat_s20260923-p1.sbatch); echo "w2f-mapped_chat_s20260923-p1 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2f-mapped_chat_s20260922-p2.sbatch); echo "w2f-mapped_chat_s20260922-p2 $prev" | tee -a submitted.txt
prev=""; first="afterany:62218:62209"
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-can-native-p2.sbatch); echo "w2c-can-native-p2 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2f-mapped_numina_subset43-p1.sbatch); echo "w2f-mapped_numina_subset43-p1 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2f-mapped_chat_s20260924-p1.sbatch); echo "w2f-mapped_chat_s20260924-p1 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2f-mapped_chat_s20260923-p2.sbatch); echo "w2f-mapped_chat_s20260923-p2 $prev" | tee -a submitted.txt
prev=""; first="afterany:62218:62209"
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2c-mat-numina43-p2.sbatch); echo "w2c-mat-numina43-p2 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2f-mapped_numina_subset44-p1.sbatch); echo "w2f-mapped_numina_subset44-p1 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2f-mapped_numina_subset43-p2.sbatch); echo "w2f-mapped_numina_subset43-p2 $prev" | tee -a submitted.txt
if [ -n "$prev" ]; then dep="--dependency=afterany:$prev"; elif [ -n "$first" ]; then dep="--dependency=$first"; else dep=""; fi; prev=$(sbatch --parsable $dep w2f-mapped_chat_s20260924-p2.sbatch); echo "w2f-mapped_chat_s20260924-p2 $prev" | tee -a submitted.txt
