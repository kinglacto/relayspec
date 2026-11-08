#!/usr/bin/env python3
"""Prove that the code bundle is complete for this package (CPU, local). Writes nothing inside the repository.

  python3 -B check_bundle.py --out <temporary directory outside the repository>

rebuttal/runs/node_stage_20261106/build_code_bundle.py is imported unchanged (its TREES already contain every
historical tree L4/L5 need: paper_expansion_20260919, dflash_auf32/five_ba32 model code, dflash_lora_pilot,
upstream DFlash, SpecForge). No TREES additions are needed.
  1. The bundle of THIS package alone (exactly what `build_code_bundle.py --package <this package>` builds) passes the
     builder's own IMPORT_CHECK (it imports l45_eval.py).
  2. Node simulation: this bundle extracted on top of L1's bundle (L1's package as on node08, where L1's jobs keep it
     extracted). Inside that tree, with no access to the repository: L1's pinned sources verify; the L1 files L4/L5
     import match common_l45.L1_CODE; l4_fit compiles the fit module for every N; l45_eval, node_check,
     l4_export_index and make_jobs import; every manifest/data file the node jobs read exists.
Our bundle deliberately does NOT contain L1's files: extracting it can never overwrite L1's newer files on the node.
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
PKG_REL = 'rebuttal/runs/l45_maps_vs_lora_20261107'
L1_REL = 'rebuttal/runs/l1_lora_sweep_20261107'
CHECK = r'''
import sys
from pathlib import Path
sys.dont_write_bytecode = True
root = Path.cwd(); pkg = root / "PKG"
sys.path.insert(0, str(pkg))
import common_l45
common_l45.verify_l1(local=False)
sys.path.append(str(root / "L1REL"))
import pinned; print("L1 pinned", len(pinned.verify()))
need = ["PKG/manifests/4b_%s_subset43_n%d.json" % (d, n) for d in ("math", "kicad", "nanocoder") for n in (16, 128, 512, 2048)]
need += ["PKG/execution_policy.json", "PKG/data/manifest_index.json"]   # prompt files are staged on node08 by L1 (stage_assets.py)
missing = [p for p in need if not (root / p).is_file()]
assert not missing, missing
import l4_fit
l1 = l4_fit.l1_modules()
for n in (16, 128, 512, 2048, 4096):
    mod = l4_fit.build_module(l1, 1e-4, n); assert (mod.STEPS, mod.EXAMPLES) == (n // 8, n)
for k in ("common", "evaluate"): sys.modules.pop(k, None)
import l45_eval, node_check, l4_export_index, make_jobs  # noqa
assert Path(l45_eval.__file__).resolve().parent == pkg.resolve()
print("BUNDLE_CHECK_OK")
'''.replace('PKG', PKG_REL).replace('L1REL', L1_REL)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    assert ROOT not in out.resolve().parents, 'write the check bundle outside the repository'
    spec = importlib.util.spec_from_file_location('build_code_bundle', ROOT / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py')
    b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
    ours = b.members([PKG_REL])
    assert not any(m.startswith(L1_REL + '/') for m in ours), 'our bundle must not contain L1 files'
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    results = {}
    for name, members in (('alone', ours), ('node_simulation', sorted(set(b.members([L1_REL])) | set(ours)))):
        tar = out / f'l45_{name}.tar'
        with tarfile.open(tar, 'w') as t:
            for m in members:
                t.add(ROOT / m, arcname=m)
        root = out / name; root.mkdir(exist_ok=True)
        with tarfile.open(tar) as t:
            t.extractall(root)
        if name == 'alone':
            r = subprocess.run([sys.executable, '-c', b.IMPORT_CHECK, PKG_REL], cwd=root, env=env, capture_output=True, text=True)
            results[name] = 'IMPORT_CHECK_OK' in r.stdout
            print('bundle alone:', len(members), 'members', tar.stat().st_size // (1 << 20), 'MiB; builder IMPORT_CHECK:', results[name],
                  '' if results[name] else r.stderr[-2000:])
        else:
            r = subprocess.run([sys.executable, '-c', CHECK], cwd=root, env=env, capture_output=True, text=True)
            results[name] = 'BUNDLE_CHECK_OK' in r.stdout
            print('node simulation (L1 bundle + ours):', r.stdout.strip()[-600:], '' if results[name] else r.stderr[-3000:])
    ok = all(results.values())
    print('BUNDLE COMPLETE' if ok else 'BUNDLE INCOMPLETE')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
