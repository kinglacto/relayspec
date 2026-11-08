#!/usr/bin/env python3
"""Prove that the code bundle with the TREES additions below is complete for L9 (CPU, local).

  python3 -B check_bundle.py --out <temporary directory outside the repository>

rebuttal/runs/node_stage_20261106/build_code_bundle.py is imported unchanged; its TREES list is extended IN MEMORY with
EXTRA_TREES (the user adds the same entries to the builder before building the real bundle; this file does not edit it).
The members are written to <out>/l9_code_bundle_check.tar and extracted to <out>/root. Inside that tree (no repository
access) the builder's own import check runs, every pinned paper serving file is hash-checked, every L9 wrapper is
compiled/imported (no GPU, no vLLM import), paper_exec splits server.py/benchmark.py/report.py, and every data file the
node jobs read from the bundle exists.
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
PKG_REL = 'rebuttal/runs/l9_serving_lora_20261107'
EXTRA_TREES = [
    ('experiments/dflash_peak_deployment_20260912', 1, {'.py'}),                    # the paper's Figure 4 serving harness
    ('experiments/dflash_peak_deployment_20260912/setup/runtime', 1, {'.py'}),      # its sitecustomize (mapped/native)
    ('experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime', 1, {'.py'}),  # on the paper's PYTHONPATH (run.sh)
    ('experiments/dflash_lora_pilot_20260906', 1, {'.py'}),                         # lora_draft_sharing, workers (already in TREES for L1)
]
CHECK = r'''
import sys, ast
from pathlib import Path
root = Path.cwd(); pkg = root / "PKG"
sys.path.insert(0, str(pkg))
import common_l9 as C
C.verify_pins(root)
need = ["PKG/data/paper_setup/" + r for r in C.SETUP_FILES] + ["PKG/data/paper_results/workload.json", "PKG/data/paper_results/router.json",
        "PKG/data/reference/paper_serving_cells.json", "PKG/data/reference/expected_4b_model_hashes.json", "PKG/data/reference/adapter_pins.json",
        "PKG/runtime_body/sitecustomize.py", "PKG/execution_policy.json",
        "experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime/sitecustomize.py"]
missing = [p for p in need if not (root / p).is_file()]
assert not missing, missing
import paper_exec
for name, after in (("server.py", ("R", "ROOT")), ("benchmark.py", ("R",)), ("report.py", ("R",))):
    tree, head, tail = paper_exec.split_points(root / "experiments/dflash_peak_deployment_20260912" / name, after)
    assert ast.dump(ast.Module(body=head.body + tail.body, type_ignores=[])) == ast.dump(tree)
import l9_serve, l9_bind, l9_micro, node_check, make_jobs, audit_l9, aggregate, release, l9_oracle, cpu_mock_vllm  # noqa
compile((pkg / "l9_body_runtime.py").read_text(), "l9_body_runtime.py", "exec")
for f in ("batch_runtime.py", "fusion_kernel.py", "batch_worker.py", "server.py", "benchmark.py", "counters.py", "contract.py", "router.py"):
    compile((root / "experiments/dflash_peak_deployment_20260912" / f).read_text(), f, "exec")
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
    tar = out / 'l9_code_bundle_check.tar'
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
