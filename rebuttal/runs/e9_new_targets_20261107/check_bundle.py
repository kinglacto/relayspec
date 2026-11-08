#!/usr/bin/env python3
"""Prove that the code bundle (current builder TREES + the EXTRA_TREES below) is complete for this package (CPU, local).

  python3 check_bundle.py --out <temporary directory outside the repository>

rebuttal/runs/node_stage_20261106/build_code_bundle.py is imported unchanged; its TREES list is extended IN MEMORY with
EXTRA_TREES (the file is not edited; the lead adds the same entries before building the real bundle). The members are
written to <out>/e9_code_bundle_check.tar and extracted to <out>/root; inside that tree (no access to the repository)
every pinned source is hash-checked, every wrapper is imported/compiled (including the three AST/text transformations)
and every data file the node jobs read from the bundle must exist. Nothing is written to node_stage_20261106/dist.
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
PKG_REL = 'rebuttal/runs/e9_new_targets_20261107'
EXTRA_TREES = [
    ('experiments/dflash_ready_20260913/setup', 1, {'.json'}),              # qwen8b.json (8B headroom base runs, evaluate.resolve_case)
    ('experiments/dflash_ready_20260913/setup/qwen8b_data', 1, {'.json'}),  # 8B evaluation/warmup prompts (paper eval_sha/warmup_sha)
]
CHECK = r'''
import sys
from pathlib import Path
root = Path.cwd(); pkg = root / "PKG"
sys.path.insert(0, str(pkg))
import pinned; n = len(pinned.verify()); print("pinned", n)
import common_e9
need = ["PKG/" + common_e9.EVAL[d][len("PKG/"):] for d in common_e9.DOMAINS] + ["PKG/" + common_e9.WARMUP[d][len("PKG/"):] for d in common_e9.DOMAINS]
need += ["PKG/data/prompt_data/4b_%s_subset%d.json" % (d, s) for d in common_e9.DOMAINS for s in (43, 44)]
need += ["PKG/data/cache_inventory/4b_%s_subset%d.json" % (d, s) for d in common_e9.DOMAINS for s in (43, 44)]
need += ["PKG/data/reuse/4b_%s_empty_reuse.json" % d for d in common_e9.DOMAINS] + ["PKG/execution_policy.json"]
need += ["experiments/paper_expansion_20260919/prompt_data/4b_math_subset%d.json" % s for s in (43, 44)]
need += ["experiments/paper_expansion_20260919/cache_inventory/4b_math_subset%d.json" % s for s in (43, 44)]
need += ["experiments/dflash_ready_20260913/setup/qwen8b.json"] + ["experiments/dflash_ready_20260913/setup/qwen8b_data/%s_%s.json" % (d, k) for d in ("math", "codealpaca") for k in ("eval", "train")]
need += ["PKG/local_meta/qwen3_8b_loras/%s/download_manifest.json" % d for d in ("codealpaca", "gsm8k_sumit_seed0")]
missing = [p for p in need if not (root / p).is_file()]
assert not missing, missing
import e9_fit; e9_fit.fit_tree(False); e9_fit.fit_tree(True); e9_fit.common_tree(); mod = e9_fit.build_module("maps_full")
import e9_s1; compile(e9_s1.substituted_source(), str(e9_s1.SOURCE), "exec")
import e9_eval; e9_eval.transformed_tree(); m = e9_eval.build_module(); e9_eval.install(m)
import e9_bind, export_index, stage_adapters, headroom_static, a9_check, make_jobs  # noqa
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
    tar = out / 'e9_code_bundle_check.tar'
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
