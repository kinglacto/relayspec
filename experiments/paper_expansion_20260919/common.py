"""Expansion-only contracts; historical outputs and implementations are read-only."""
from pathlib import Path
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def resolve(path):
    path = str(path)
    for prefix in ['/tmp/yashas.kotre/spec_decode/', '/home/yashas.kotre/spec_decode/']:
        if path.startswith(prefix):
            return ROOT / path[len(prefix):]
    return Path(path) if Path(path).is_absolute() else ROOT / path

def source_hashes():
    return {p.name: sha(p) for p in sorted(HERE.glob('*.py'))}

def require_release(path, contract):
    release = read(path)
    if not (release.get('passed') and release.get('manual_audit')
            and release.get('contract') == contract):
        raise RuntimeError('Missing or stale audited release: ' + str(path))

def identity(domain, seed, kind):
    return f'{domain}_subset{seed}_{kind}'

def execution_guard(preflight=False):
    policy=read(HERE/'execution_policy.json')
    allowed=policy.get('preflight_authorized',False) if preflight else policy['gpu_execution_authorized']
    if not allowed:
        raise RuntimeError('Expansion is paused by the user. No GPU execution authorized.')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU work requires a recorded Slurm allocation.')
