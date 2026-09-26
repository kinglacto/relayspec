#!/usr/bin/env python3
"""Pack the small archive every job of this package extracts (CPU only; launches nothing).

  build_archive.py --stage preflight   # wrapper + policy
  build_archive.py --stage full        # + per-contract releases staged by audit_preflights.py
Writes dist/ar_t1_lora_20260926.tar (repo-relative paths); copy it to
/home/yashas.kotre/spec_decode/ar_t1_lora_20260926.tar before submitting.
"""
import argparse, hashlib, json, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REL = 'experiments/ar_t1_lora_20260926'
ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'full'], required=True)
a = ap.parse_args()
policy = json.loads((HERE / 'execution_policy.json').read_text())
flag = 'evaluation_preflight_authorized' if a.stage == 'preflight' else 'evaluation_authorized'
assert policy.get(flag), f'{flag} is false: this stage is not authorized'
members = [f'{REL}/ar_eval.py', f'{REL}/execution_policy.json']
releases = []
if a.stage == 'full':
    audit = json.loads((HERE / 'audit.json').read_text()); assert audit['passed'], 'preflight audit has not passed'
    releases = sorted((HERE / 'release').rglob('eval_*_release.json')); assert len(releases) == len(audit['cases'])
(HERE / 'dist').mkdir(exist_ok=True)
out = HERE / 'dist/ar_t1_lora_20260926.tar'
with tarfile.open(out, 'w') as t:
    for m in members: t.add(ROOT / m, arcname=m)
    for r in releases: t.add(r, arcname=str(r.relative_to(HERE / 'release')))
digest = hashlib.sha256(out.read_bytes()).hexdigest()
(HERE / 'dist/ar_t1_lora_20260926.tar.sha256').write_text(f'{digest}  ar_t1_lora_20260926.tar\n')
print(out, digest, len(members) + len(releases), 'files')
