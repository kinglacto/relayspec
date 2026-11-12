#!/bin/bash
# A4 screen eval round (local): for completed screen fits, read the export sha256 (node08 scratch), release the GSM8K x6s key
# (audit_eval_x6s.py), render g_<arm>.sbatch, rebuild + upload the bundle (sha256 checked), submit on node09. Never overwrites.
#   screen_round_x6b.sh arm1 arm2 ...
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
H=yashas.kotre@turing.iiit.ac.in
N=/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110
specs=""
for a in "$@"; do
  c=$(python3 -c "import sys;sys.path.insert(0,'.');import common_x6b as B;print(B.ARMS['$a']['cell'])")
  ssh -n -o BatchMode=yes $H "python3 -c \"import json;s=json.load(open('$N/runs/$c/summary.json'));assert s['complete'] and s['updates']==1536\""
  sha=$(ssh -n -o BatchMode=yes $H "sha256sum $N/runs/$c/export/overrides.safetensors" | cut -c1-64)
  specs="$specs $a=$sha"
done
PYTHONDONTWRITEBYTECODE=1 python3 audit_eval_x6s.py x6b/node_copy --tasks gsm --sha $specs
python3 make_jobs_x6b.py --screen-eval $specs
python3 make_bundle_x6b.py | tail -1
want=$(sha256sum x6b_dist/code_bundle.tar | cut -c1-64)
rsync -z -e "ssh -o BatchMode=yes" x6b_dist/code_bundle.tar $H:spec_decode/rebuttal/x6b/code_bundle.tar.upload
ssh -n -o BatchMode=yes $H "cd spec_decode/rebuttal/x6b && test \$(sha256sum code_bundle.tar.upload | cut -c1-64) = $want && mv code_bundle.tar.upload code_bundle.tar"
rsync -e "ssh -o BatchMode=yes" -r jobs_x6b $H:spec_decode/rebuttal/x6b/
got=$(ssh -n -o BatchMode=yes $H "sha256sum spec_decode/rebuttal/x6b/code_bundle.tar" | cut -c1-64)
[ "$want" = "$got" ] || { echo BUNDLE_SHA_MISMATCH; exit 1; }
for s in $specs; do
  a=${s%%=*}
  j=$(ssh -n -o BatchMode=yes $H "cd spec_decode/rebuttal/x6b && sbatch --parsable jobs_x6b/g_$a.sbatch")
  echo "g_$a=$j" | ssh -o BatchMode=yes $H "tee -a spec_decode/rebuttal/x6b/submitted.txt"
done
