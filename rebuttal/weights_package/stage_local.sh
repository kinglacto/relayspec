#!/bin/bash
# Run on the LOCAL machine: stage small local-repo records (no weights) to Turing for build_plan.py.
# Writes only to the scratchpad staging dir and ~/spec_decode/rebuttal/logs/weights_package/ on Turing.
set -euo pipefail
R=/home/yashas/spec_decode
S=${STAGE:-/tmp/claude-1000/-home-yashas-spec-decode/21fb1e72-e09d-480d-94b9-cfda34abfae5/scratchpad/weights_package/local_records}
mkdir -p $S
cd $R
LIST=$(mktemp)
for p in rebuttal/runs/*_2026110[67]; do
  for f in README.md results.json results.md summary.json plan.json results/summary.json results/comparison.md selection.json; do
    [ -f "$p/$f" ] && echo "$p/$f" >> $LIST
  done
done
[ -f rebuttal/weights_package/local_extra_records.txt ] && cat rebuttal/weights_package/local_extra_records.txt >> $LIST
rsync -a --files-from=$LIST $R/ $S/
python3 - "$S" <<'PY'
import json, subprocess, sys, os
S = sys.argv[1]
R = '/home/yashas/spec_decode'
def git(*a):
    return subprocess.run(['git', '-C', R] + list(a), capture_output=True, text=True).stdout.strip()
paths = sorted(set([os.path.dirname(l.strip()) if l.strip().startswith('rebuttal/runs/') else l.strip() for l in open(os.path.join(R, 'rebuttal/weights_package/repo_paths.txt'))] +
                   ['rebuttal/runs/' + d for d in os.listdir(os.path.join(R, 'rebuttal/runs'))]))
info = dict(head=git('rev-parse', 'HEAD'), date=git('log', '-1', '--format=%ci'), paths={})
for p in paths:
    if not p or not os.path.exists(os.path.join(R, p)):
        continue
    info['paths'][p] = dict(last_commit=git('log', '-1', '--format=%H', '--', p), tracked_files=len([x for x in git('ls-files', p).splitlines() if x]))
json.dump(info, open(os.path.join(S, 'repo_info.json'), 'w'), indent=1)
PY
rm -f $LIST
du -sh $S
rsync -a -e "ssh -o BatchMode=yes" $S/ yashas.kotre@turing.iiit.ac.in:spec_decode/rebuttal/logs/weights_package/local_records/
rsync -a -e "ssh -o BatchMode=yes" $R/rebuttal/weights_package/{build_plan.py,copy_job.py,copy_job.sbatch,paper_spec.json,readme_template.md} yashas.kotre@turing.iiit.ac.in:spec_decode/rebuttal/logs/weights_package/ 2>/dev/null || true
