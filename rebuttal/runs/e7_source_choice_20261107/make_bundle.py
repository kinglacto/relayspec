#!/usr/bin/env python3
"""Amendment A1 (2026-11-11): versioned E7 bundles (local, CPU). Never overwrites or removes a file.

  python3 -B make_bundle.py --version NN --check-dir <empty dir outside the repo>

* base bundle  dist/e7_base_vNN.tar: exactly rebuttal/runs/node_stage_20261106/build_code_bundle.py members([E7]) (the
  shared repository subset + this package). Re-used from the latest earlier version when the (path, sha256) list of the
  members outside the state set is unchanged (the Turing home quota cannot hold one 118 MiB bundle per gate).
* state bundle dist/e7_state_vNN.tar: this package's member files except data/frozen/ (policy, receipts, code, README).
* required_files.sha256 (in the package, so in the state bundle): sha256 of every package member file, checked by every
  job under the extraction lock after extracting base then state.
* checks, on base + state extracted into <check-dir> (no repository access): the builder's IMPORT_CHECK (imports
  e7_eval.py), check_bundle.py's CHECK (pins, data files, wrappers, bridge identity) and `sha256sum -c` of
  required_files.sha256.
* dist/bundle_vNN.json: {version, base, base_sha256, state, state_sha256, ...} read by make_jobs.py --bundle-version NN.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PKG = 'rebuttal/runs/e7_source_choice_20261107'
DIST = HERE / 'dist'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def builder():
    spec = importlib.util.spec_from_file_location('build_code_bundle', ROOT / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py')
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    return b


def new_file(path):
    if path.exists():
        raise SystemExit(f'{path} exists; refusing to overwrite')
    return path


def tar(path, members):
    with tarfile.open(new_file(path), 'w') as t:
        for m in members:
            t.add(ROOT / m, arcname=m)
    return sha(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', type=int, required=True)
    ap.add_argument('--check-dir', required=True)
    a = ap.parse_args()
    v = f'v{a.version:02d}'
    DIST.mkdir(exist_ok=True)
    check = Path(a.check_dir)
    if check.exists() and any(check.iterdir()):
        raise SystemExit(f'{check} is not empty')
    assert ROOT not in check.resolve().parents
    b = builder()
    req = f'{PKG}/required_files.sha256'
    # required_files.sha256 lists every package member except itself
    members = [m for m in b.members([PKG]) if m != req]
    pkg_members = [m for m in members if m.startswith(PKG + '/')]
    (ROOT / req).write_text(''.join(f'{sha(ROOT / m)}  {m}\n' for m in pkg_members))
    members = b.members([PKG])
    assert req in members
    state = [m for m in members if m.startswith(PKG + '/') and not m.startswith(PKG + '/data/frozen/')]
    rest = [m for m in members if m not in state]
    rest_digest = hashlib.sha256(json.dumps([(m, sha(ROOT / m)) for m in rest]).encode()).hexdigest()
    prev = sorted(DIST.glob('bundle_v*.json'))
    base_name = None
    if prev:
        last = json.loads(prev[-1].read_text())
        if last['base_members_digest'] == rest_digest:
            base_name, base_sha = last['base'], last['base_sha256']
            assert sha(DIST / base_name) == base_sha
    if base_name is None:
        base_name = f'e7_base_{v}.tar'
        base_sha = tar(DIST / base_name, members)   # the full builder member list (state files included, overwritten by state)
    state_name = f'e7_state_{v}.tar'
    state_sha = tar(DIST / state_name, state)
    # checks on base + state extracted outside the repository
    check.mkdir(parents=True, exist_ok=True)
    for name in (base_name, state_name):
        with tarfile.open(DIST / name) as t:
            t.extractall(check)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    r = subprocess.run([sys.executable, '-c', b.IMPORT_CHECK, PKG], cwd=check, env=env, capture_output=True, text=True)
    spec = importlib.util.spec_from_file_location('check_bundle', HERE / 'check_bundle.py')
    cb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cb)
    r2 = subprocess.run([sys.executable, '-c', cb.CHECK], cwd=check, env=env, capture_output=True, text=True)
    r3 = subprocess.run(['sha256sum', '--quiet', '-c', req], cwd=check, capture_output=True, text=True)
    r4 = subprocess.run([sys.executable, '-c', f"import sys; sys.path.insert(0, '{PKG}'); import e7_closed_form, check_paper_t3_render, make_jobs, "
                         f"make_bundle; import common_e7 as E; E.verify_pins(pins=E.CF_PINS); print('A1_IMPORTS_OK')"], cwd=check, env=env, capture_output=True, text=True)
    ok = 'IMPORT_CHECK_OK' in r.stdout and 'BUNDLE_CHECK_OK' in r2.stdout and r3.returncode == 0 and 'A1_IMPORTS_OK' in r4.stdout
    if 'A1_IMPORTS_OK' not in r4.stdout:
        print(r4.stdout[-1500:], r4.stderr[-3000:])
    if not ok:
        print(r.stdout[-1500:], r.stderr[-3000:], r2.stdout[-1500:], r2.stderr[-3000:], r3.stdout[-1500:])
        raise SystemExit('BUNDLE CHECK FAILED (bundle files kept for inspection; not released)')
    info = dict(version=v, base=base_name, base_sha256=base_sha, base_members_digest=rest_digest, state=state_name, state_sha256=state_sha,
                members=len(members), state_members=len(state), required_files_sha256=sha(ROOT / req),
                policy=json.loads((HERE / 'execution_policy.json').read_text()), checks='IMPORT_CHECK_OK BUNDLE_CHECK_OK required_files OK')
    new_file(DIST / f'bundle_{v}.json').write_text(json.dumps(info, indent=1) + '\n')
    print(json.dumps({k: info[k] for k in ('version', 'base', 'base_sha256', 'state', 'state_sha256', 'members', 'state_members')}))
    print('BUNDLE COMPLETE', v)


if __name__ == '__main__':
    main()
