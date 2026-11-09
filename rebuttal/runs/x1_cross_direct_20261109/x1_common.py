"""X1 (UbxB W1, cross-width): direct cross-width fusion projection vs RelaySpec maps, same start, both tuned.

Pre-registered in README.md (2026-11-09, user-approved). This package reuses the T1o package (rebuttal/runs/
t1_objectives_20261107) UNCHANGED: its fit wrapper (the paper's mse25 loop), its S2 data release, its evaluation wrapper
(the canonical evaluator) and its native passes. Nothing in T1o is edited; X1 arms are registered into T1o's ARMS table
in-process only, and every X1 output and release lives in this package.
"""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
REL = 'rebuttal/runs/x1_cross_direct_20261109'
T1O_DIR = ROOT / 'rebuttal/runs/t1_objectives_20261107'
sys.dont_write_bytecode = True
sys.path.insert(0, str(T1O_DIR))
import common_t1o as T  # noqa: E402

IDENTITY_REL = 'experiments/dflash_identity_20260915/train.py'
PINS = {IDENTITY_REL: '886239a4128070eb314eb18f9b641ad85327a36b4ec256ef90816da343142adf'}
CODE = ('x1_common.py', 'x1_losses.py', 'x1_fit.py', 'x1_eval.py', 'x1_audit.py', 'x1_select.py', 'x1_aggregate.py')
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/x1/code_bundle.tar'
TURING_DIR = '/home/yashas.kotre/spec_decode/rebuttal/x1'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs/x1'

LRS = ('1e-4', '3e-4', '1e-3', '3e-3', '1e-2')       # 1e-2: Amendment A1 (2026-11-09, user-approved)
LR_VALUE = {'1e-4': 1e-4, '3e-4': 3e-4, '1e-3': 1e-3, '3e-3': 3e-3, '1e-2': 1e-2}
A1_LRS = ('1e-2',)
SELECTION_FILES = ('data/x1_selection.json', 'data/x1_selection_a1.json')   # original grid; extended grid (A1)
BASE_CELL = 'T1_mse25_n8192_e3_lr0.001'   # paper cell = E10b data setting (first 8,192, 25% positions, 3,072 updates)


def _arm(kind, lr):
    tag = 'x1direct' if kind == 'fusion' else 'x1mapsid'
    return dict(study='X1', trainer='mse25', examples=T.N_HALF, epochs=3, lr=LR_VALUE[lr], loss='mse25',
                eq5=None if kind == 'fusion' else 'both', kind=kind, initialization='rectangular_identity',
                cell=f'T1_{tag}_n8192_e3_lr{LR_VALUE[lr]}', base_cell=BASE_CELL, est_fit=16, pair='T1')


ARMS = {}
for _lr in LRS:
    ARMS[f'x1_direct_lr{_lr}'] = _arm('fusion', _lr)
    ARMS[f'x1_mapsid_lr{_lr}'] = _arm('fivew', _lr)
for _k, _v in ARMS.items():
    _v['arm'] = _k
FAMILIES = {'direct': [f'x1_direct_lr{x}' for x in LRS], 'mapsid': [f'x1_mapsid_lr{x}' for x in LRS]}
REFERENCES = ('e10_mse25_lr1e-4', 'e10_mse25_lr1e-3')   # T1o RelaySpec maps, Xavier init, same data setting

STAGES = ('x1_fit_preflight_authorized', 'x1_fit_authorized', 'x1_eval_dev_authorized', 'x1_eval_authorized')


def register():
    """Register the X1 arms in T1o's ARMS table (this process only)."""
    for k, v in ARMS.items():
        T.ARMS[k] = v


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n')
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def package_hashes():
    return {f'x1/{n}': sha(PKG / n) for n in CODE if (PKG / n).is_file()}


def verify_pins():
    for rel, want in PINS.items():
        got = sha(ROOT / rel)
        if got != want:
            raise RuntimeError(f'pin mismatch {rel}: {got}')


def policy():
    return read(PKG / 'execution_policy.json')


def guard(stage):
    if stage not in STAGES:
        raise RuntimeError(f'unknown X1 policy key {stage}')
    if policy().get(stage) is not True:
        raise RuntimeError(f'{stage} is false in {REL}/execution_policy.json; this stage is not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('X1 GPU stages require a recorded Slurm allocation')


def require_release(name, contract=None):
    path = PKG / 'validation' / name
    if not path.is_file():
        raise RuntimeError(f'Missing X1 release {path}')
    value = read(path)
    if not (value.get('passed') and value.get('manual_audit')) or (contract is not None and value.get('contract') != contract):
        raise RuntimeError(f'Missing or stale X1 release: {path}')
    return value


def identity_initializer():
    """The paper's rectangular-identity initializer from its ORIGINAL file (pinned), as L6b loads it."""
    verify_pins()
    spec = importlib.util.spec_from_file_location('x1_paper_identity_retry', str(ROOT / IDENTITY_REL))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.identity_maps


def run_dir(arm, preflight=False):
    return PKG / ('validation_fits' if preflight else 'runs') / ARMS[arm]['cell']


def export_rel(arm):
    return str((run_dir(arm) / 'export/overrides.safetensors').relative_to(ROOT))


def arm_contract(arm, data_key):
    """X1 fit contract: the T1o-style contract of the arm (registered in T1o's ARMS) + X1 code + the identity pin."""
    register()
    a = {k: v for k, v in ARMS[arm].items() if k != 'est_fit'}
    t1o = digest(dict(arm=a, data=data_key, sources={k: T.PINS[k] for k in T.PINS if any(t in k for t in T.GROUPS['fit'])},
                      package=T.package_hashes(('common_t1o.py', 't1o_losses.py', 'fit_phase2.py'))))
    return digest(dict(t1o=t1o, x1=package_hashes(), pins=PINS))
