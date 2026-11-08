#!/usr/bin/env python3
"""Prove that the code bundle with the TREES additions below is complete for this package (CPU, local).

  python3 check_bundle.py --out <temporary directory outside the repository>

rebuttal/runs/node_stage_20261106/build_code_bundle.py is imported unchanged; its module-level TREES list is extended
IN MEMORY with EXTRA_TREES (the file is not edited; the user adds the same entries before building the real bundle).
The members are written to <out>/l1_code_bundle_check.tar, extracted to <out>/root, and inside that tree (no access to
the repository) every pinned source is hash-checked, every wrapper is imported/compiled, and every data file the
node jobs read from the bundle is required to exist. Nothing is written to node_stage_20261106/dist.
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
PKG_REL = 'rebuttal/runs/l1_lora_sweep_20261107'
EXTRA_TREES = [
    ('experiments/dflash_auf32_20260912', 1, {'.py'}),            # historical model/objectives (maps_full, fusion_delta, body)
    ('experiments/dflash_five_ba32_20260912', 1, {'.py'}),        # maps_r128 model + the unchanged pca.py
    ('experiments/dflash_lora_pilot_20260906', 1, {'.py'}),       # capture_runtime.py, sampling.py (canonical 4B capture)
    ('experiments/paper_expansion_20260919/prompt_data', 1, {'.json'}),       # selected cohorts (collect_missing.setup)
    ('experiments/paper_expansion_20260919/cache_inventory', 1, {'.json'}),   # missing-ID inventories (collect_missing.setup)
    ('experiments/eagle_repeats_20260925/tokens', 1, {'.gz'}),    # preserved token IDs of the records E2 reused
]
CHECK = r'''
import sys, json
from pathlib import Path
root = Path.cwd(); pkg = root / "PKG"
sys.path.insert(0, str(pkg))
import pinned; n = len(pinned.verify()); print("pinned", n)
need = ["experiments/paper_expansion_20260919/prompt_data/4b_%s_subset%d.json" % (d, s) for d in ("math", "kicad", "nanocoder") for s in (43, 44)]
need += ["experiments/paper_expansion_20260919/cache_inventory/4b_%s_subset%d.json" % (d, s) for d in ("math", "kicad", "nanocoder") for s in (43, 44)]
need += ["PKG/data/dev/%s_dev.json" % d for d in ("math", "kicad", "nanocoder")] + ["PKG/execution_policy.json", "PKG/data/reference/e2_manifest_index.json"]
missing = [p for p in need if not (root / p).is_file()]
assert not missing, missing
import l1_fit; mod = l1_fit.build_module(1e-4); assert mod.LR == 1e-4
import s1_generate; compile(s1_generate.substituted_source(), str(s1_generate.SOURCE), "exec")
import s1_capture, s1_bind, s1_pca, export_index, stage_assets, make_jobs  # noqa
for k in ("common", "evaluate"): sys.modules.pop(k, None)
import l1_eval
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
    tar = out / 'l1_code_bundle_check.tar'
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
