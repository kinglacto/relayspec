#!/usr/bin/env python3
"""Prove that the code bundle is complete for E7 (CPU, local).

  python3 -B check_bundle.py --out <temporary directory outside the repository>

rebuttal/runs/node_stage_20261106/build_code_bundle.py is imported unchanged; its TREES list is extended IN MEMORY with
EXTRA_TREES (the user adds the same entries to the builder before building the real bundle; this file does not edit it).
The members are written to <out>/e7_code_bundle_check.tar and extracted to <out>/root. Inside that tree (no repository
access) the builder's own import check runs (it imports e7_eval.py), every pinned paper file is hash-checked, every E7
wrapper is imported, the bridge transformation is re-proved, and every data file the node jobs read exists.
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
PKG_REL = 'rebuttal/runs/e7_source_choice_20261107'
EXTRA_TREES = []   # E7 needs no TREES addition: every reused file is already a member of the builder as of 2026-11-07
CHECK = r'''
import sys, ast
from pathlib import Path
root = Path.cwd(); pkg = root / "PKG"
sys.path.insert(0, str(pkg))
import common_e7 as E
E.verify_pins(root)
need = ["PKG/data/configs/T5.json", "PKG/data/configs/T5_provenance.json", "PKG/data/frozen/math_train.json", "PKG/data/frozen/release_receipt.json",
        "PKG/data/reference/expected_model_hashes.json", "PKG/data/reference/paper_t3.json", "PKG/execution_policy.json",
        "experiments/dflash_matched_domain_t2_t4_20260923/t4_alignment_cache.py", "experiments/dflash_matched_domain_t2_t4_20260923/build_t4_alignment_cache.py"]
missing = [p for p in need if not (root / p).is_file()]
assert not missing, missing
import paper_bridge
for name in ("evaluate.py", "collect_missing.py"):
    src, tree = paper_bridge.transformed(name)
    assert ast.dump(paper_bridge.inverse(name, tree)) == ast.dump(ast.parse(src))
import e7_collect, e7_align, build_manifest, e7_proxy, snapshot_watch, node_check, make_jobs, audit_e7, release, stage_llama3b  # noqa
for k in ("common", "evaluate"): sys.modules.pop(k, None)
import e7_eval, e7_fit  # noqa
assert e7_eval.canonical.HERE == pkg and e7_fit.fit_cross.HERE == pkg
cm = paper_bridge.load("collect_missing.py", "bundle_cm")
assert cm.read(cm.ROOT / "experiments/dflash_phase2_20260913/configs/T5.json")["pair"] == "T5"
print("BUNDLE_CHECK_OK")
'''.replace('PKG', PKG_REL)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    assert ROOT not in out.resolve().parents, 'write the check bundle outside the repository'
    path = ROOT / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py'
    spec = importlib.util.spec_from_file_location('build_code_bundle', path)
    b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
    b.TREES = b.TREES + [t for t in EXTRA_TREES if t not in b.TREES]
    files = b.members([PKG_REL])
    tar = out / 'e7_code_bundle_check.tar'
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
    print(len(files), 'members', tar.stat().st_size // (1 << 20), 'MiB')
    ok = 'IMPORT_CHECK_OK' in r.stdout and 'BUNDLE_CHECK_OK' in r2.stdout
    print('BUNDLE COMPLETE' if ok else 'BUNDLE INCOMPLETE')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
