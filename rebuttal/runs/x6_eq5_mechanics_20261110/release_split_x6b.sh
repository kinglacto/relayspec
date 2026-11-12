#!/bin/bash
# A5/A6 release for the per-stream seed fits (local): for each given seed whose fit completed on node08, read the export
# sha256, derive + release the x6s dev keys (audit_eval_x6s.py, audited 64068 contracts), render the one-job-per-task
# e_perstream_s<seed>_node08_<task>.sbatch (make_jobs_x6b.py --split), rebuild + upload the bundle (sha256 checked), submit.
# Never deletes or overwrites.   release_split_x6b.sh 43 [44]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
H=yashas.kotre@turing.iiit.ac.in
N=/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110
specs=""; split=""
for s in "$@"; do
  a=perstream_s$s
  c=$(python3 -c "import sys;sys.dont_write_bytecode=True;sys.path.insert(0,'.');import common_x6b as B;print(B.ARMS['$a']['cell'])")
  ssh -n -o BatchMode=yes $H "python3 -c \"import json;s=json.load(open('$N/runs/$c/summary.json'));assert s['complete'] and s['updates']==6144\""
  sha=$(ssh -n -o BatchMode=yes $H "sha256sum $N/runs/$c/export/overrides.safetensors" | cut -c1-64)
  echo "$a sha256 $sha"
  specs="$specs $a=$sha"; split="$split $a@node08=$sha"
done
PYTHONDONTWRITEBYTECODE=1 python3 audit_eval_x6s.py x6b/node_copy --sha $specs
PYTHONDONTWRITEBYTECODE=1 python3 make_jobs_x6b.py --split $split
PYTHONDONTWRITEBYTECODE=1 python3 make_bundle_x6b.py | tail -1
want=$(sha256sum x6b_dist/code_bundle.tar | cut -c1-64)
rsync -z --inplace -e "ssh -o BatchMode=yes" x6b_dist/code_bundle.tar $H:spec_decode/rebuttal/x6b/code_bundle.tar
rsync -e "ssh -o BatchMode=yes" -r jobs_x6b $H:spec_decode/rebuttal/x6b/
got=$(ssh -n -o BatchMode=yes $H "sha256sum spec_decode/rebuttal/x6b/code_bundle.tar" | cut -c1-64)
[ "$want" = "$got" ] || { echo BUNDLE_SHA_MISMATCH; exit 1; }
for s in "$@"; do
  for t in math gsm code chat; do
    j=$(ssh -n -o BatchMode=yes $H "cd spec_decode/rebuttal/x6b && sbatch --parsable jobs_x6b/e_perstream_s${s}_node08_$t.sbatch")
    echo "e_perstream_s${s}_node08_$t=$j" | ssh -o BatchMode=yes $H "tee -a spec_decode/rebuttal/x6b/submitted.txt"
  done
done
