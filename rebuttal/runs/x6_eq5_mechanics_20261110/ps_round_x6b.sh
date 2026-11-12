#!/bin/bash
# A5: per-stream seed eval round (local). For the given completed per-stream seed fits (node08 scratch): export sha256 ->
# release x6s keys for all 4 tasks (audit_eval_x6s.py) -> render one node08 job per task -> rebuild + atomically upload the bundle
# (sha256 checked) -> submit. Never overwrites.     ps_round_x6b.sh perstream_s43 [perstream_s44]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
H=yashas.kotre@turing.iiit.ac.in
N=/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/x6_eq5_mechanics_20261110
specs=""; splits=""
for a in "$@"; do
  c=$(python3 -c "import sys;sys.path.insert(0,'.');import common_x6b as B;print(B.ARMS['$a']['cell'])")
  ssh -n -o BatchMode=yes $H "python3 -c \"import json;s=json.load(open('$N/runs/$c/summary.json'));assert s['complete'] and s['updates']==6144\""
  sha=$(ssh -n -o BatchMode=yes $H "sha256sum $N/runs/$c/export/overrides.safetensors" | cut -c1-64)
  specs="$specs $a=$sha"; splits="$splits $a@node08=$sha"
done
PYTHONDONTWRITEBYTECODE=1 python3 audit_eval_x6s.py x6b/node_copy --sha $specs
PYTHONDONTWRITEBYTECODE=1 python3 make_jobs_x6b.py --split $splits
python3 make_bundle_x6b.py | tail -1
want=$(sha256sum x6b_dist/code_bundle.tar | cut -c1-64)
rsync -z -e "ssh -o BatchMode=yes" x6b_dist/code_bundle.tar $H:spec_decode/rebuttal/x6b/code_bundle.tar.upload
rsync -e "ssh -o BatchMode=yes" -r jobs_x6b $H:spec_decode/rebuttal/x6b/
ssh -n -o BatchMode=yes $H "cd spec_decode/rebuttal/x6b && test \$(sha256sum code_bundle.tar.upload | cut -c1-64) = $want && mv code_bundle.tar.upload code_bundle.tar"
for a in "$@"; do for t in math gsm code chat; do
  j=$(ssh -n -o BatchMode=yes $H "cd spec_decode/rebuttal/x6b && sbatch --parsable jobs_x6b/e_${a}_node08_$t.sbatch")
  echo "e_${a}_node08_$t=$j" | ssh -o BatchMode=yes $H "tee -a spec_decode/rebuttal/x6b/submitted.txt"
done; done
