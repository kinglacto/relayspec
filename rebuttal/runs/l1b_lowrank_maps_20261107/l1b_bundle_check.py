#!/usr/bin/env python3
"""Prove that the code bundle is complete for this package (CPU, local). Writes nothing inside the repository.

  python3 -B l1b_bundle_check.py --out <scratch directory outside the repository>   (deleted again at the end)

rebuttal/runs/node_stage_20261106/build_code_bundle.py is imported unchanged. Its TREES already contain every
historical tree L1b needs (paper_expansion_20260919, dflash_auf32/five_ba32 model code incl. pca.py, upstream DFlash,
SpecForge, dflash_lora_pilot). NO TREES additions are needed, and the bundle deliberately carries no L1/L45 file, so
extracting it can never overwrite L1's or L45's files on node08 (their own bundles keep them there; every L1b job
re-checks their SHA-256 under the extraction lock).
  1. The bundle of THIS package alone (exactly `build_code_bundle.py --package <this package>`) passes the builder's own
     IMPORT_CHECK (which imports l1b_eval.py; L1 is loaded only at run time).
  2. Node simulation: L1's bundle members + L45's + ours extracted together (as on node08). Inside that tree, with no
     access to the repository: L1's pinned paper sources verify; L1/L45 node pins verify; the stage-1 and stage-2 fit
     modules compile through L1's/L45's code and install the L1b rebinding; l1b_eval loads L1's l1_eval; the export
     rule loads; pca.py's transformation applies; the job renderer imports; every file the jobs read from the bundle
     exists (L1 dev split, L45 prefix manifests, this package's policy).
"""
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PKG_REL = 'rebuttal/runs/l1b_lowrank_maps_20261107'
L1_REL = 'rebuttal/runs/l1_lora_sweep_20261107'
L45_REL = 'rebuttal/runs/l45_maps_vs_lora_20261107'
CHECK = r'''
import sys, os
from pathlib import Path
sys.dont_write_bytecode = True
root = Path.cwd(); pkg = root / "PKG"
sys.path.insert(0, str(pkg))
import common_l1b as c
c.verify_pins(("l1_node", "l45_node"))
print("L1 pinned paper sources", len(c.load_l1("pinned", "l1_pinned").verify()))
need = ["L1REL/data/dev/%s_dev.json" % d for d in c.DOMAINS] + ["PKG/execution_policy.json"]
need += ["L45REL/manifests/4b_%s_subset43_n%d.json" % (d, n) for d in c.DOMAINS for n in (16, 128, 512, 2048)]
need += ["experiments/dflash_five_ba32_20260912/pca.py", "experiments/dflash_auf32_20260912/model.py"]
missing = [p for p in need if not (root / p).is_file()]
assert not missing, missing
os.environ.pop("SLURM_JOB_ID", None)
import l1b_fit, l1b_mapsdelta
l1 = l1b_fit.l1_modules(); mod = l1.build_module(1e-3); l1.install(mod, 1e-3, 43); l1b_fit.install(mod, l1, 1, 43)
assert mod.HERE == pkg and "mapsdelta_r768" in mod.KINDS
l4, l1b = l1b_fit.l45_modules(); m2 = l4.build_module(l1b, 1e-3, 512); l4.install(l1b, m2, 1e-3, 512); l1b_fit.install(m2, l1b, 2, 43)
assert (m2.STEPS, m2.EXAMPLES, m2.HERE) == (64, 512, pkg)
for k in ("common", "evaluate"): sys.modules.pop(k, None)
import l1b_eval
l1e = l1b_eval.load(); canonical = l1b_eval.install(l1e, "test", "eval_test_authorized"); assert canonical.HERE == pkg
assert "l1b/l1b_eval.py" in canonical.source_hashes()
import l1b_export_index; l1b_export_index.l1_rule()
import l1b_pca; l1b_pca.transformed_tree()
import l1b_node_check, l1b_jobs  # noqa
print("BUNDLE_CHECK_OK")
'''.replace('PKG', PKG_REL).replace('L1REL', L1_REL).replace('L45REL', L45_REL)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = Path(a.out).resolve() / 'l1b_bundle_check'
    assert ROOT not in out.parents, 'write the check bundle outside the repository'
    out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('build_code_bundle', ROOT / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py')
    b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
    ours = b.members([PKG_REL])
    assert not any(m.startswith((L1_REL + '/', L45_REL + '/')) for m in ours), 'our bundle must not contain L1/L45 files'
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    results = {}
    try:
        for name, members in (('alone', ours), ('node_simulation', sorted(set(b.members([L1_REL])) | set(b.members([L45_REL])) | set(ours)))):
            tar = out / f'l1b_{name}.tar'
            with tarfile.open(tar, 'w') as t:
                for m in members:
                    t.add(ROOT / m, arcname=m)
            size = tar.stat().st_size // (1 << 20)
            root = out / name; root.mkdir(exist_ok=True)
            with tarfile.open(tar) as t:
                t.extractall(root)
            tar.unlink()
            if name == 'alone':
                r = subprocess.run([sys.executable, '-c', b.IMPORT_CHECK, PKG_REL], cwd=root, env=env, capture_output=True, text=True)
                results[name] = 'IMPORT_CHECK_OK' in r.stdout
                print('bundle alone:', len(members), 'members', size, 'MiB; builder IMPORT_CHECK:', results[name],
                      '' if results[name] else r.stderr[-2000:])
            else:
                r = subprocess.run([sys.executable, '-c', CHECK], cwd=root, env=env, capture_output=True, text=True)
                results[name] = 'BUNDLE_CHECK_OK' in r.stdout
                print('node simulation (L1 + L45 + L1b):', len(members), 'members;', r.stdout.strip()[-400:],
                      '' if results[name] else r.stderr[-3000:])
            shutil.rmtree(root)
    finally:
        shutil.rmtree(out, ignore_errors=True)
    ok = all(results.values()) and len(results) == 2
    print('BUNDLE COMPLETE' if ok else 'BUNDLE INCOMPLETE')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
