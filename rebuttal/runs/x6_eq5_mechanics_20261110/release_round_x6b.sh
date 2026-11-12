#!/bin/bash
# One X6B eval-release round (local): for the given arms whose fits completed on node08, read the export sha256, release the
# mapped dev keys (audit_eval_x6b.py, the audited preflight contracts), render d_<arm>.sbatch, rebuild + upload the bundle
# (sha256 checked) and submit the d_ jobs on node09 (in the given dependency lane, if any). Never deletes or overwrites.
#   release_round_x6b.sh <after-jobid|none> arm1 arm2 ...
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
H=yashas.kotre@turing.iiit.ac.in
N=/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110
dep=$1; shift
specs=""
for a in "$@"; do
  c=$(python3 -c "import sys;sys.path.insert(0,'.');import common_x6b as B;print(B.ARMS['$a']['cell'])")
  ssh -n -o BatchMode=yes $H "python3 -c \"import json;s=json.load(open('$N/runs/$c/summary.json'));assert s['complete'] and s['updates']==6144\""
  sha=$(ssh -n -o BatchMode=yes $H "sha256sum $N/runs/$c/export/overrides.safetensors" | cut -c1-64)
  specs="$specs $a=$sha"
done
PYTHONDONTWRITEBYTECODE=1 python3 audit_eval_x6b.py x6b/node_copy --sha $specs --release --auditor "X6B operator subagent" \
  --note "mapped dev keys = audited X6B preflight contract (64068) with checkpoint_sha = the completed fit export sha256" \
  --confirm-zero-unresolved-disagreements | grep -E "passed|released"
python3 make_jobs_x6b.py --eval $specs
python3 make_bundle_x6b.py | tail -1
want=$(sha256sum x6b_dist/code_bundle.tar | cut -c1-64)
rsync -z --inplace -e "ssh -o BatchMode=yes" x6b_dist/code_bundle.tar $H:spec_decode/rebuttal/x6b/code_bundle.tar
rsync -e "ssh -o BatchMode=yes" -r jobs_x6b $H:spec_decode/rebuttal/x6b/
got=$(ssh -n -o BatchMode=yes $H "sha256sum spec_decode/rebuttal/x6b/code_bundle.tar" | cut -c1-64)
[ "$want" = "$got" ] || { echo BUNDLE_SHA_MISMATCH; exit 1; }
for s in $specs; do
  a=${s%%=*}
  d=""; [ "$dep" != none ] && d="--dependency=afterany:$dep"
  j=$(ssh -n -o BatchMode=yes $H "cd spec_decode/rebuttal/x6b && sbatch --parsable $d jobs_x6b/d_$a.sbatch")
  echo "d_$a=$j" | ssh -o BatchMode=yes $H "tee -a spec_decode/rebuttal/x6b/submitted.txt"
  dep=$j
done
