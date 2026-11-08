#!/usr/bin/env python3
"""Node staging (CPU job, 2 CPUs): copy the partner share into the node package and hash it. Flag stage_authorized.

  copy   <share_path>/  ->  /tmp/yashas.kotre/spec_decode/rebuttal/runs/e4_baselines_auf_20261107/partner/   (rsync -a, read-only on
         the share; Amendment 2: binding stage_excludes, i.e. the partner .venv (used in place, read-only) and the 4B target/drafter
         (byte-identical to the node's hash-verified model_staging, which the runs use through the path rebinding))
  hash   every staged file (SHA-256); every pin (local intake hashes) and remote pin (hashed on Turing, read-only) must match;
         every file that intake hashed locally must be identical; every node model file (binding model_pins) must match its
         expected hash (rebuttal/runs/node_stage_20261106/expected_model_hashes.json); the partner venv's `pip freeze` must hash
         to binding python_freeze_sha256.
  write  <node pkg>/validation/stage_receipt.json (incl. size+mtime of the model files, re-checked before every run) and
         <node pkg>/partner_inventory_node.json (fetched for the G2 audit)
"""
import fnmatch
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import binding_lib as bl  # noqa: E402
from common_e4 import NODE_PARTNER, NODE_PKG, PKG, guard, read, require_release, sha, verify_pins, write  # noqa: E402


def excluded(rel, patterns):
    return any(rel == p.rstrip('/') or rel.startswith(p.rstrip('/') + '/') or fnmatch.fnmatch(rel, p) for p in patterns)


def main():
    guard('stage_authorized')
    rel = require_release('bind_check.json')
    b = bl.load_binding(PKG / 'binding/partner_binding.json')
    assert rel['binding_sha256'] == bl.binding_sha(PKG / 'binding/partner_binding.json'), 'binding changed after bind_check'
    src = b['share_path'].rstrip('/') + '/'
    assert Path(src).is_dir(), f'share not readable: {src}'
    Path(NODE_PARTNER).mkdir(parents=True, exist_ok=True)
    ex = b.get('stage_excludes', [])
    t0 = time.time()
    subprocess.run(['rsync', '-a', '--no-owner', '--no-group'] + [f'--exclude=/{p}' for p in ex] + [src, NODE_PARTNER + '/'], check=True)
    copied = time.time() - t0
    files = {}
    for dirpath, dirnames, filenames in os.walk(NODE_PARTNER):
        dirnames.sort()
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            files[str(p.relative_to(NODE_PARTNER))] = dict(size=p.stat().st_size, sha256=sha(p))
    write(Path(NODE_PKG) / 'partner_inventory_node.json', dict(share=src, excludes=ex, files=files))
    bad_pins = verify_pins(NODE_PARTNER, dict(b['pins'], **b.get('remote_pins', {})), retries=1)
    local = {f['path']: f['sha256'] for f in read(PKG / 'intake/partner_inventory.json')['files'] if f.get('sha256')}
    mismatch = {k: (v, files.get(k, {}).get('sha256')) for k, v in local.items()
                if not excluded(k, ex) and files.get(k, {}).get('sha256') != v}
    leaked = [k for k in files if excluded(k, ex)]
    model_files, bad_models = {}, {}
    for path, want in sorted(b.get('model_pins', {}).items()):
        p = Path(path)
        got = sha(p) if p.is_file() else None
        if got != want:
            bad_models[path] = got
        else:
            st = p.stat(); model_files[path] = [st.st_size, st.st_mtime_ns]
    fr = subprocess.run([b['python'], '-m', 'pip', 'freeze', '--disable-pip-version-check', '--no-input'], capture_output=True,
                        text=True, timeout=600, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PIP_NO_CACHE_DIR='1'))
    freeze_sha = hashlib.sha256(fr.stdout.encode()).hexdigest()
    (Path(NODE_PKG) / 'validation').mkdir(parents=True, exist_ok=True)
    (Path(NODE_PKG) / 'validation/partner_pip_freeze_node.txt').write_text(fr.stdout)
    freeze_ok = freeze_sha == b.get('python_freeze_sha256')
    receipt = dict(passed=not bad_pins and not mismatch and not leaked and not bad_models and freeze_ok and bool(model_files),
                   share=src, node=os.uname().nodename, slurm=os.environ.get('SLURM_JOB_ID'), excludes=ex,
                   n_files=len(files), gib=round(sum(f['size'] for f in files.values()) / 2 ** 30, 2), copy_seconds=round(copied),
                   bad_pins=bad_pins, intake_mismatch=dict(list(mismatch.items())[:50]), n_intake_mismatch=len(mismatch),
                   excluded_but_present=leaked[:20], model_files=model_files, bad_models=bad_models,
                   python_freeze_sha256=freeze_sha, python_freeze_ok=freeze_ok, binding_sha256=rel['binding_sha256'])
    write(Path(NODE_PKG) / 'validation/stage_receipt.json', receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k not in ('intake_mismatch', 'model_files')}, indent=1))
    print('E4_STAGED_OK' if receipt['passed'] else 'E4_STAGE_FAILED')
    sys.exit(0 if receipt['passed'] else 1)


if __name__ == '__main__':
    main()
