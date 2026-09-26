#!/usr/bin/env python3
"""Pack the small job archive extracted by every Spec-Bench job (CPU only; launches nothing).

  build_archive.py --stage preflight   # wrapper, policy, cohort_selection, shards, cohort, tokcheck script
  build_archive.py --stage full        # + staged per-contract releases from audit_preflights.py
Writes dist/specbench_t1_20260925.tar (paths relative to the repo root) and its sha256.
Copy it to /home/yashas.kotre/spec_decode/specbench_t1_20260925.tar before submitting (same pattern as
experiments/fresh_cohort_20260925/build_archive.py).
"""
import argparse, hashlib, json, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REL = 'experiments/specbench_t1_20260925'

ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'full'], required=True)
a = ap.parse_args()
policy = json.loads((HERE / 'execution_policy.json').read_text())
flag = 'evaluation_preflight_authorized' if a.stage == 'preflight' else 'evaluation_authorized'
assert policy.get(flag), f'{flag} is false: the user has not authorized this stage'
sel = json.loads((HERE / 'cohort_selection.json').read_text())
members = [f'{REL}/specbench_eval.py', f'{REL}/cohort_selection.json', f'{REL}/execution_policy.json',
           f'{REL}/check_tokenization.py', sel['cohort']] + list(sel['shards'])
releases = []
if a.stage == 'full':
    audit = json.loads((HERE / 'audit.json').read_text()); assert audit['passed'], 'preflight audit has not passed'
    plan = json.loads((HERE / 'plan.json').read_text())
    audited = {c['arm'] for c in audit['cases']}
    assert audited == {p['arm'] for p in plan}, 'audit.json does not cover every plan arm; re-run audit_preflights.py'
    keys = {k for c in audit['cases'] for k in c['release_keys']}
    assert len(keys) == sum(4 * len(p['passes']) for p in plan), 'release key count differs from plan'
    rdir = HERE / 'release' / REL / 'validation'
    releases = [rdir / f'eval_{k}_release.json' for k in sorted(keys)]
    missing = [r.name for r in releases if not r.exists()]
    assert not missing, f'missing staged releases: {missing[:3]}'
(HERE / 'dist').mkdir(exist_ok=True)
out = HERE / 'dist/specbench_t1_20260925.tar'
with tarfile.open(out, 'w') as t:
    for m in members: t.add(ROOT / m, arcname=m)
    for r in releases: t.add(r, arcname=str(r.relative_to(HERE / 'release')))
digest = hashlib.sha256(out.read_bytes()).hexdigest()
(HERE / 'dist/specbench_t1_20260925.tar.sha256').write_text(f'{digest}  specbench_t1_20260925.tar\n')
print(out, digest, len(members) + len(releases), 'files')
