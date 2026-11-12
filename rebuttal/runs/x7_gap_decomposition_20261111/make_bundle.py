#!/usr/bin/env python3
"""Build X7's own code bundle (X7 + T1o packages + the standard repository subset) with the node-staging builder's member
list and import-closure check, written to this package's dist/ (the shared node_stage dist/ is not touched)."""
import hashlib, os, subprocess, sys, tarfile, tempfile
from pathlib import Path
PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'rebuttal/runs/node_stage_20261106'))
import build_code_bundle as B  # noqa: E402

PACKAGES = ['rebuttal/runs/x7_gap_decomposition_20261111', 'rebuttal/runs/t1_objectives_20261107']
files = B.members(PACKAGES)
out = PKG / 'dist/code_bundle.tar'
out.parent.mkdir(exist_ok=True)
with tarfile.open(out, 'w') as t:
    for m in files:
        t.add(ROOT / m, arcname=m)
with tempfile.TemporaryDirectory() as tmp:
    with tarfile.open(out) as t:
        t.extractall(tmp)
    r = subprocess.run([sys.executable, '-c', B.IMPORT_CHECK, *PACKAGES], cwd=tmp, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    if 'IMPORT_CHECK_OK' not in r.stdout:
        print(r.stdout[-2000:], r.stderr[-4000:])
        raise SystemExit('import closure check FAILED')
digest = hashlib.sha256(out.read_bytes()).hexdigest()
(PKG / 'dist/code_bundle.tar.sha256').write_text(f'{digest}  code_bundle.tar\n')
print(out, len(files), 'files', out.stat().st_size // 1024, 'KiB', digest, 'IMPORT_CHECK_OK')
