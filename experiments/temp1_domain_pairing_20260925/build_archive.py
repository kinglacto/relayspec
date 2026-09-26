#!/usr/bin/env python3
"""Pack the small job archive that every job of this package extracts (CPU only; launches nothing).

  build_archive.py --stage preflight   # wrapper, cohort selection, policy, derived cohorts, the two T4 ops symlinks
  build_archive.py --stage full        # + the per-contract releases staged by audit_preflights.py
Only files of this package are packed (paths relative to the repo root, under experiments/<this folder>/), so
extracting it on a node cannot replace any other file.  validation/ops/*.py are packed as symlinks to the
unchanged paper_expansion_20260919 files (present on node09, which runs every sampled-T4 job).
Writes dist/<folder>.tar and its sha256; copy it to /home/yashas.kotre/spec_decode/<folder>.tar.
"""
import argparse, hashlib, json, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REL = f'experiments/{HERE.name}'

ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'full'], required=True)
a = ap.parse_args()
policy = json.loads((HERE / 'execution_policy.json').read_text())
flag = 'evaluation_preflight_authorized' if a.stage == 'preflight' else 'evaluation_authorized'
assert policy.get(flag), f'{flag} is false: the user has not authorized this stage'
selection = json.loads((HERE / 'cohort_selection.json').read_text())
own = sorted({v for d in selection.values() for v in d.values() if v.startswith(REL + '/')})
members = [f'{REL}/temp1_eval.py', f'{REL}/cohort_selection.json', f'{REL}/execution_policy.json',
           f'{REL}/validation/ops/evaluate_t4_sampled.py', f'{REL}/validation/ops/t4_sampled_bridge.py'] + own
for m in members[3:5]:
    assert (ROOT / m).is_symlink(), f'{m} must be the symlink to the paper_expansion file'
releases = []
if a.stage == 'full':
    audits = [json.loads(f.read_text()) for f in sorted(HERE.glob('audit*.json'))]
    assert audits and all(x['passed'] for x in audits), 'a preflight audit has not passed'
    keys = {k for x in audits for c in x['cases'] for k in c['release_keys']}
    releases = sorted((HERE / 'release').rglob('eval_*_release.json'))
    assert {json.loads(r.read_text())['contract'] for r in releases} == keys, 'staged releases do not match the passed audits'
(HERE / 'dist').mkdir(exist_ok=True)
out = HERE / f'dist/{HERE.name}.tar'
with tarfile.open(out, 'w') as t:
    for m in members: t.add(ROOT / m, arcname=m, recursive=False)
    for r in releases: t.add(r, arcname=str(r.relative_to(HERE / 'release')))
digest = hashlib.sha256(out.read_bytes()).hexdigest()
(HERE / f'dist/{HERE.name}.tar.sha256').write_text(f'{digest}  {HERE.name}.tar\n')
print(out, digest, len(members) + len(releases), 'entries', f'({len(releases)} releases)')
