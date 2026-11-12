"""A9 constants (README Amendment A9). No torch import at module level."""
import hashlib
import json
import os
from pathlib import Path

NODE_ROOT = Path('/tmp/yashas.kotre/spec_decode')
L1_REL = 'rebuttal/runs/l1_lora_sweep_20261107'
L1_NODE = NODE_ROOT / L1_REL
NODE_PKG = NODE_ROOT / 'rebuttal/runs/l1_a9_joint_r64_20261111'    # outputs (node08 local scratch)
HOME_PKG = Path('/home/yashas.kotre/spec_decode/rebuttal/a9j')      # scripts + policy on Turing (small files only)
DOMAINS = ['math', 'kicad', 'nanocoder']
SUBSETS = [43, 44]
KIND = 'mapsfull_body_r64'
BODY = 'body_r64'
# selection_a3.json chosen_extended (verified by a9_tests.py against the file)
MAPS_LR = {'math': 1e-4, 'kicad': 3e-3, 'nanocoder': 1e-4}
BODY_LR = {'math': 1e-3, 'kicad': 3e-3, 'nanocoder': 3e-4}
MAPS_PARAMS = 5 * 2560 * 2560            # 32,768,000
LORA_PARAMS = 64 * 286_720               # 18,350,080
VARIANTS = ['split', 'shared']


def lrs(domain, variant):
    if variant == 'split':
        return {'maps': MAPS_LR[domain], 'lora': BODY_LR[domain]}
    assert variant == 'shared'
    return {'maps': BODY_LR[domain], 'lora': BODY_LR[domain]}


def schedule(k):
    """The paper's multiplier (fit_lora.py line 162 with peak 1)."""
    import math
    return 1 * min(1, k / (.05 * 512)) * .5 * (1 + math.cos(math.pi * max(0, (k - .05 * 512) / (.95 * 512))))


def run_id(domain, subset, variant):
    return f'4b_{domain}_subset{subset}_{KIND}_{variant}'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    """Write JSON; never overwrite an existing different file."""
    path = Path(path)
    text = json.dumps(value, indent=1) + '\n'
    if path.exists():
        if path.read_text() != text:
            raise SystemExit(f'{path} exists with different content; refusing to overwrite')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        f.write(text)


def guard(flag):
    policy = read(HOME_PKG / 'execution_policy.json')
    if not policy.get(flag, False):
        raise SystemExit(f'{flag} is false in {HOME_PKG}/execution_policy.json')
    if not os.environ.get('SLURM_JOB_ID'):
        raise SystemExit('A9 work requires a Slurm allocation')
