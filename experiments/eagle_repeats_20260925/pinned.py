"""Shared helper for the thin wrappers: load a historical entry point, verify its pinned
SHA-256, apply a small number of exact single-occurrence path substitutions, and exec it with
its original __file__ so every ROOT/HERE/sys.path computation inside it is unchanged.

Nothing here edits a historical file. Only output/input *locations* are substituted.
"""
import hashlib
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = (43, 44)
DOMAINS = ('math', 'nanocoder', 'kicad')

# Hashes verified on 2026-09-25: local repo == node09 scratch copies (sha256sum).
PINS = {
    'experiments/phase1_eagle_auf_20260916/train.py': '0635e73be175cb7b9f800658df0dced473130c150d8a73e7282538c360a7d202',
    'experiments/phase1_eagle_auf_20260916/evaluate.py': '9e5f6ade32a8d9ee1874022782765f7f53a7b983b8f8851c2a61046eb7b119ab',
    'experiments/phase1_extensions_20260916/capture_eagle.py': '57e54babfaaf0edfff10b77341d312a2dac433f607b023197a866322abe7f0c7',
    'experiments/phase1_extensions_20260916/evaluate.py': 'be04ddb0e837b2f539caf6fb674e2fc9b23f85fe648cb4203db4a41eb54bbf83',
    'experiments/phase1_extensions_20260916/modules.py': '6db8cf9e87cc1d44693cd71a3110574a74606adb6196db20e05b6bfbc4296af6',
    'experiments/dflash_reconstruction_20260913/common.py': 'b049e4c4718860db22d13220628a9bcf532f50d93c187f865c066c46352e8028',
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_pins():
    bad = {k: sha(ROOT / k) for k in PINS if sha(ROOT / k) != PINS[k]}
    if bad:
        raise RuntimeError(f'Pinned historical source changed: {bad}')


def seed():
    s = int(os.environ['EAGLE_REPEAT_SEED'])
    assert s in SEEDS, s
    return s


def capture_dir(s):
    return HERE / 'capture' / f'subset{s}'


def fit_dir(s):
    return HERE / 'fit' / f'subset{s}'


def source_dir(domain, s):
    return HERE / 'sources' / f'{domain}_subset{s}'


def run(rel, replacements, dry=False):
    """exec ROOT/rel after exact, single-occurrence substitutions (old -> new); dry=True only compiles."""
    verify_pins()
    path = ROOT / rel
    text = path.read_text()
    for old, new in replacements:
        n = text.count(old)
        if n != 1:
            raise RuntimeError(f'{rel}: expected one occurrence of {old!r}, found {n}')
        text = text.replace(old, new)
    code = compile(text, str(path), 'exec')
    if dry:
        return text
    g = {'__name__': '__main__', '__file__': str(path)}
    exec(code, g)
    return g
