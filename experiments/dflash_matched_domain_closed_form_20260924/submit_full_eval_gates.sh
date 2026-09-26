#!/bin/bash
set -euo pipefail
root=/tmp/yashas.kotre/spec_decode
study=experiments/dflash_matched_domain_closed_form_20260924
jobs="$root/$study/jobs"
receipt="$root/$study/validation/full_eval_gate_submission.tsv"
cd "$root"
printf 'pair\tdomain\tdiagnostic_job\tgate_job\n' > "$receipt"
declare -A diagnostic=(
  [T1_codealpaca]=37128 [T1_chat]=37131
  [T2_codealpaca]=37133 [T2_chat]=37135
  [T4_codealpaca]=37137 [T4_chat]=37139
)
for pair in T1 T2 T4; do
  for domain in codealpaca chat; do
    key="${pair}_${domain}"
    if [[ "$key" = T1_chat ]]; then
      job=$(sbatch --parsable --dependency="afterok:${diagnostic[$key]}" "$jobs/${key}_full_checkpoint_eval_preflight.sbatch")
    else
      job=$(sbatch --parsable "$jobs/${key}_full_checkpoint_eval_preflight.sbatch")
    fi
    printf '%s\t%s\t%s\t%s\n' "$pair" "$domain" "${diagnostic[$key]}" "$job" >> "$receipt"
  done
done
cat "$receipt"
