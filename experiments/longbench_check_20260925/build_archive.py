#!/usr/bin/env python3
"""Pack dist/longbench_check_20260925.tar (repo-relative paths) for the LongBench jobs. Launches nothing.

  build_archive.py --stage preflight   # evaluator, policy, frozen prompts + warmup
  build_archive.py --stage full        # + the two releases staged by audit_preflights.py
Copy it to /home/yashas.kotre/spec_decode/longbench_check_20260925.tar before submitting.
"""
import argparse, hashlib, json, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REL = 'experiments/longbench_check_20260925'
ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'full'], required=True); a = ap.parse_args()
flag = 'evaluation_preflight_authorized' if a.stage == 'preflight' else 'evaluation_authorized'
assert json.loads((HERE / 'execution_policy.json').read_text()).get(flag), f'{flag} is false: stage not authorized'
members = [f'{REL}/{m}' for m in ['longbench_eval.py', 'execution_policy.json', 'data/longbench_buckets.json', 'data/warmup.json']]
releases = []
if a.stage == 'full':
    assert json.loads((HERE / 'audit.json').read_text())['passed'], 'preflight audit has not passed'
    releases = sorted((HERE / 'release').rglob('eval_*_release.json')); assert len(releases) == 2
(HERE / 'dist').mkdir(exist_ok=True)
out = HERE / 'dist/longbench_check_20260925.tar'
with tarfile.open(out, 'w') as t:
    for m in members: t.add(ROOT / m, arcname=m)
    for r in releases: t.add(r, arcname=str(r.relative_to(HERE / 'release')))
d = hashlib.sha256(out.read_bytes()).hexdigest()
(HERE / 'dist/longbench_check_20260925.tar.sha256').write_text(f'{d}  longbench_check_20260925.tar\n')
print(out, d, len(members) + len(releases), 'files')
