#!/usr/bin/env python3
"""Pack the small job archive extracted by every fresh-cohort job (CPU only; launches nothing).

  build_archive.py --stage preflight   # wrapper, policy, cohort files
  build_archive.py --stage full        # + staged per-contract releases from audit_preflights.py
Writes dist/fresh_cohort_20260925.tar (paths relative to the repo root) and its sha256.
Copy it to /home/yashas.kotre/spec_decode/fresh_cohort_20260925.tar before submitting.
"""
import argparse, hashlib, json, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REL = 'experiments/fresh_cohort_20260925'

ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'full'], required=True)
a = ap.parse_args()
policy = json.loads((HERE / 'execution_policy.json').read_text())
flag = 'evaluation_preflight_authorized' if a.stage == 'preflight' else 'evaluation_authorized'
assert policy.get(flag), f'{flag} is false: the user has not authorized this stage'
selection = json.loads((HERE / 'cohort_selection.json').read_text())
members = [f'{REL}/fresh_eval.py', f'{REL}/cohort_selection.json', f'{REL}/execution_policy.json'] + sorted(set(selection.values()))
if a.stage == 'full':
    audit = json.loads((HERE / 'audit.json').read_text()); assert audit['passed'], 'preflight audit has not passed'
    releases = sorted((HERE / 'release').rglob('eval_*_release.json'))
    assert len(releases) == sum(len(c['release_keys']) for c in audit['cases']), 'release count mismatch'
(HERE / 'dist').mkdir(exist_ok=True)
out = HERE / 'dist/fresh_cohort_20260925.tar'
with tarfile.open(out, 'w') as t:
    for m in members: t.add(ROOT / m, arcname=m)
    if a.stage == 'full':
        for r in releases: t.add(r, arcname=str(r.relative_to(HERE / 'release')))
digest = hashlib.sha256(out.read_bytes()).hexdigest()
(HERE / 'dist/fresh_cohort_20260925.tar.sha256').write_text(f'{digest}  fresh_cohort_20260925.tar\n')
print(out, digest, len(members) + (len(releases) if a.stage == 'full' else 0), 'files')
