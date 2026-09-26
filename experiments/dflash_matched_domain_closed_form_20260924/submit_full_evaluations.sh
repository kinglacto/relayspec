#!/bin/bash
set -euo pipefail
root=/tmp/yashas.kotre/spec_decode
study=experiments/dflash_matched_domain_closed_form_20260924
jobs="$root/$study/jobs"
receipt="$root/$study/validation/full_evaluation_submission.tsv"
cd "$root"
policy=$(/home/yashas.kotre/opsd/.venv/bin/python - <<'PY'
import json
print(json.load(open('experiments/dflash_matched_domain_closed_form_20260924/execution_policy.json'))['evaluation_authorized'])
PY
)
test "$policy" = True
if [[ ! -f "$receipt" ]]; then
  printf 'pair\tdomain\tpass0\tpass1\tpass2\n' > "$receipt"
fi
if [[ "$#" -eq 0 ]]; then
  set -- T1:codealpaca T1:chat T2:codealpaca T2:chat T4:codealpaca T4:chat
fi
for spec in "$@"; do
  pair=${spec%%:*}
  domain=${spec#*:}
  key="${pair}_${domain}"
  p0=$(sbatch --parsable "$jobs/${key}_eval_pass0.sbatch")
  p1=$(sbatch --parsable --dependency="afterok:$p0" "$jobs/${key}_eval_pass1.sbatch")
  p2=$(sbatch --parsable --dependency="afterok:$p1" "$jobs/${key}_eval_pass2.sbatch")
  printf '%s\t%s\t%s\t%s\t%s\n' "$pair" "$domain" "$p0" "$p1" "$p2" >> "$receipt"
done
cat "$receipt"
