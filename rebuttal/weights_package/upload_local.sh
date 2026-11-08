#!/bin/bash
# Run LOCALLY while a CPU-only wpkg-copy job is RUNNING on node08:  ./upload_local.sh <jobid>
# Streams the local-repo-only weights (plan status local_pending) into their final place under DEST through a step of
# that job (srun --overlap: no new allocation, no GPU, no listening socket, nothing staged in home). Never overwrites
# (tar --keep-old-files), then prints sha256 of every uploaded file and checks it against the local file's sha256.
# Afterwards: rebuild the plan (they become status 'copy', verified in place) and run copy_job.sbatch once more.
set -euo pipefail
J=${1:?jobid of a running wpkg-copy job on node08}
W=/tmp/claude-1000/-home-yashas-spec-decode/21fb1e72-e09d-480d-94b9-cfda34abfae5/scratchpad/weights_package
ST=$W/upload_stage
DEST=/tmp/yashas.kotre/shared/relayspec_trained_weights_20261108
rsync -a -e "ssh -o BatchMode=yes" yashas.kotre@turing.iiit.ac.in:spec_decode/rebuttal/logs/weights_package/plan/plan.json $W/plan.json
rm -rf $ST && mkdir -p $ST
python3 - "$W/plan.json" "$ST" > $W/upload_expected.sha256 <<'PY'
import json, os, shutil, sys, hashlib
plan, st = json.load(open(sys.argv[1])), sys.argv[2]
for r in plan['runs']:
    if r['status'] != 'local_pending':
        continue
    for f in r['files']:
        src = f['local_src']
        dst = os.path.join(st, r['dest_dir'], f['dest'])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        h = hashlib.sha256(open(dst, 'rb').read()).hexdigest()
        assert h == f['expected_sha256'], (src, h, f['expected_sha256'])
        print('%s  %s' % (h, os.path.join(r['dest_dir'], f['dest'])))
PY
echo "staged $(wc -l < $W/upload_expected.sha256) files, $(du -sh $ST | cut -f1)"
tar -C $ST -cf - . | ssh -o BatchMode=yes yashas.kotre@turing.iiit.ac.in \
  "srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 --mem=512M bash -c 'umask 027; cd $DEST && tar --keep-old-files -xf - && echo TAR_OK'"
ssh -o BatchMode=yes yashas.kotre@turing.iiit.ac.in "srun --jobid=$J --overlap --ntasks=1 --cpus-per-task=1 --mem=256M bash -c 'cd $DEST && sha256sum -c -'" < $W/upload_expected.sha256 | tail -3
