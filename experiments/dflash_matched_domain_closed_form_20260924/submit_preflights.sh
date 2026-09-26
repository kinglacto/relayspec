#!/bin/bash
# Submit only the bounded six-case validation graph. Full scripts are untouched.
set -euo pipefail
cd /home/yashas.kotre/spec_decode
job_dir=experiments/dflash_matched_domain_closed_form_20260924/jobs
receipt=experiments/dflash_matched_domain_closed_form_20260924/validation/submission.tsv
: > "$receipt"
for pair in T1 T2 T4; do
  for domain in codealpaca chat; do
    stem="${pair}_${domain}"
    solve=$(sbatch --parsable "$job_dir/${stem}_solve_preflight.sbatch")
    solve_audit=$(sbatch --parsable --dependency="afterok:${solve}" "$job_dir/${stem}_solver_audit.sbatch")
    diagnostic=$(sbatch --parsable --dependency="afterok:${solve_audit}" "$job_dir/${stem}_diagnostic_preflight.sbatch")
    diagnostic_audit=$(sbatch --parsable --dependency="afterok:${diagnostic}" "$job_dir/${stem}_diagnostic_audit.sbatch")
    evaluate=$(sbatch --parsable --dependency="afterok:${diagnostic_audit}" "$job_dir/${stem}_eval_preflight.sbatch")
    evaluation_audit=$(sbatch --parsable --dependency="afterok:${evaluate}" "$job_dir/${stem}_evaluation_audit.sbatch")
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$pair" "$domain" "$solve" "$solve_audit" "$diagnostic" \
      "$diagnostic_audit" "$evaluate" "$evaluation_audit" >> "$receipt"
  done
done
cat "$receipt"
