#!/bin/bash
set -euo pipefail

root=/tmp/yashas.kotre/spec_decode
study=experiments/dflash_matched_domain_closed_form_20260924
jobs="$root/$study/jobs"
receipt="$root/$study/validation/full_submission.tsv"

cd "$root"
policy=$(/home/yashas.kotre/opsd/.venv/bin/python - <<'PY'
import json
print(json.load(open('experiments/dflash_matched_domain_closed_form_20260924/execution_policy.json'))['full_solve_authorized'])
PY
)
test "$policy" = True
printf 'pair\tdomain\trecapture_job\tsolve_job\tdiagnostic_job\n' > "$receipt"

submit_case() {
  local pair=$1 domain=$2 dependency=${3:-}
  local solve diag
  if [[ -n "$dependency" ]]; then
    solve=$(sbatch --parsable --dependency="afterok:$dependency" "$jobs/${pair}_${domain}_solve.sbatch")
  else
    solve=$(sbatch --parsable "$jobs/${pair}_${domain}_solve.sbatch")
  fi
  diag=$(sbatch --parsable --dependency="afterok:$solve" "$jobs/${pair}_${domain}_diagnostic.sbatch")
  printf '%s\t%s\t%s\t%s\t%s\n' "$pair" "$domain" "$dependency" "$solve" "$diag" >> "$receipt"
}

for domain in codealpaca chat; do
  recapture=$(sbatch --parsable "$jobs/T1_${domain}_recapture_features.sbatch")
  submit_case T1 "$domain" "$recapture"
done
for pair in T2 T4; do
  for domain in codealpaca chat; do
    submit_case "$pair" "$domain"
  done
done

cat "$receipt"
