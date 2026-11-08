#!/usr/bin/env python3
"""Prove that the standard code bundle is complete for E4 (CPU, local; writes only under --out, outside the repository).

  python3 check_bundle.py --out <temporary directory>

E4 needs NO additional TREES in rebuttal/runs/node_stage_20261106/build_code_bundle.py: its node code is stdlib-only and calls the
partner's code from the staged partner copy (e4_stage.py), not from the bundle. The builder is imported unchanged; members are
tarred to <out>, extracted, the builder's own IMPORT_CHECK is run, then every E4 module is imported and package_sha256.txt is
verified inside the extracted tree.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import tarfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PKG_REL = 'rebuttal/runs/e4_baselines_auf_20261107'
EXTRA_TREES = []
CHECK = r'''
import sys, subprocess
from pathlib import Path
root = Path.cwd(); pkg = root / "PKG"
sys.path.insert(0, str(pkg))
r = subprocess.run(["sha256sum", "--quiet", "-c", "PKG/package_sha256.txt"], cwd=root)
assert r.returncode == 0, "package_sha256.txt mismatch"
need = ["data/paper_reference.json", "data/gpu_hours.json", "execution_policy.json", "binding/partner_binding.template.json",
        "e4_run.py", "e4_stage.py", "e4_loss_swap.py", "e4_partner_exec.py", "binding_lib.py", "common_e4.py",
        "binding/auf_trainer_adapter.py", "binding/partner_binding.json", "data/partner_pip_freeze_20261107.txt",
        "data/partner_model_sha256_20261107.txt"]
missing = [p for p in need if not (pkg / p).is_file()]
assert not missing, missing
import common_e4, binding_lib, e4_run, e4_stage, e4_loss_swap, e4_partner_exec, audit_runs, aggregate, bind_check, intake_partner, make_jobs, costs  # noqa
print("BUNDLE_CHECK_OK")
'''.replace('PKG', PKG_REL)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    assert ROOT not in out.resolve().parents, 'write the check bundle outside the repository'
    path = ROOT / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py'
    spec = importlib.util.spec_from_file_location('build_code_bundle', path)
    b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
    b.TREES = b.TREES + EXTRA_TREES
    files = b.members([PKG_REL])
    tar = out / 'e4_code_bundle_check.tar'
    with tarfile.open(tar, 'w') as t:
        for m in files:
            t.add(ROOT / m, arcname=m)
    root = out / 'root'; root.mkdir(exist_ok=True)
    with tarfile.open(tar) as t:
        t.extractall(root)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    r = subprocess.run([sys.executable, '-c', b.IMPORT_CHECK, PKG_REL], cwd=root, env=env, capture_output=True, text=True)
    print('build_code_bundle IMPORT_CHECK:', 'IMPORT_CHECK_OK' in r.stdout, r.stderr[-1500:] if 'IMPORT_CHECK_OK' not in r.stdout else '')
    r2 = subprocess.run([sys.executable, '-c', CHECK], cwd=root, env=env, capture_output=True, text=True)
    print(r2.stdout[-2000:], r2.stderr[-3000:] if 'BUNDLE_CHECK_OK' not in r2.stdout else '')
    pkg_members = [m for m in files if m.startswith(PKG_REL)]
    print(len(files), 'members', len(pkg_members), 'from E4', tar.stat().st_size // (1 << 20), 'MiB')
    ok = 'IMPORT_CHECK_OK' in r.stdout and 'BUNDLE_CHECK_OK' in r2.stdout
    print('BUNDLE COMPLETE' if ok else 'BUNDLE INCOMPLETE')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
