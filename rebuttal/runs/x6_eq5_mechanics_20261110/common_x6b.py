"""X6B (README A3, 2026-11-11): LR sweep of the three Eq. 5 arms + map checkpoints for the Task A dynamics.

Arms registered here are injected into common_x6.ARMS in-process by fit_x6b.py (common_x6.py itself is not edited).
Own policy file (execution_policy_x6b.json) and own release receipts (validation_x6b/). No side effects at import.
"""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_x6 as X  # noqa: E402

T = X.T
REL = X.REL
LOGS = X.LOGS
TURING_DIR = '/home/yashas.kotre/spec_decode/rebuttal/x6b'
BUNDLE = f'{TURING_DIR}/code_bundle.tar'

LRS = {'1e-4': 1e-4, '3e-4': 3e-4, '1e-3': 1e-3, '3e-3': 3e-3, '1e-2': 1e-2}
LR_CELL = {'1e-4': '0.0001', '3e-4': '0.0003', '1e-3': '0.001', '3e-3': '0.003', '1e-2': '0.01'}
KINDS = ('both', 'fused', 'perstream')
SFX = {'both': '', 'fused': '_eq5fused', 'perstream': '_eq5perstream'}
CKPTS = (0, 64, 128, 256, 512, 1024, 2048, 3072, 4096, 6144)
CKPTS_PREFLIGHT = (0, 1, 2, 3)

ARMS = {}
for _k in KINDS:
    for _t, _lr in LRS.items():
        ARMS[f'{_k}_lr{_t}'] = dict(study='X6B', kind=_k, eq5=X.MODES[_k], seed=42, t1o_arm=X.E6[_k][0], base_cell=X.BASE_CELL,
                                    examples=16384, cell=f'T1_mse25_n16384_e3_lr{LR_CELL[_t]}{SFX[_k]}_x6b', s4=False, lr=_lr,
                                    lr_tag=_t)
for _k, _v in ARMS.items():
    _v['arm'] = _k
# A4 (2026-11-11 19:05 IST, user reprioritization): quick LR screen at 4,096 trajectories (first 4,096 rows, 3 epochs = 1,536
# updates; the X6 S5 cell T1_mse25_n4096_e3_lr0.001 with only id/LR changed), seed 42, no checkpoint hook. both/fused at LR 1e-3
# are X6's both_n4096 / fused_n4096 (reused, not refit).
SCREEN = {}
for _k in KINDS:
    for _t, _lr in LRS.items():
        if _t == '1e-3' and _k in ('both', 'fused'):
            continue
        SCREEN[f'{_k}_n4096_lr{_t}'] = dict(study='X6B-screen', kind=_k, eq5=X.MODES[_k], seed=42, t1o_arm=X.E6[_k][0],
                                            base_cell=X.BASE_CELL_4096, examples=4096,
                                            cell=f'T1_mse25_n4096_e3_lr{LR_CELL[_t]}{SFX[_k]}_x6b', s4=False, lr=_lr,
                                            lr_tag=_t, screen=True)
for _k, _v in SCREEN.items():
    _v['arm'] = _k
ARMS.update(SCREEN)
SCREEN_REUSED = {'both_n4096_lr1e-3': 'both_n4096', 'fused_n4096_lr1e-3': 'fused_n4096'}   # X6 S5 fits (common_x6.ARMS)
# A5 (2026-11-11 19:50 IST, user priority): per-stream-only seeds 43/44 with X6's S2 recipe (X6 cell naming), no hook.
PS_SEEDS = {}
for _s in X.NEW_SEEDS:
    PS_SEEDS[f'perstream_s{_s}'] = dict(study='S2', kind='perstream', eq5=X.MODES['perstream'], seed=_s, t1o_arm=X.E6['perstream'][0],
                                        base_cell=X.BASE_CELL, examples=16384, cell=f"{X.E6['perstream'][1]}_x6s{_s}", s4=False,
                                        lr=1e-3, lr_tag='1e-3', screen=True, arm=f'perstream_s{_s}')
ARMS.update(PS_SEEDS)
# submission order: the LR 1e-3 hooked reruns first (Task A dynamics), then the rest
ORDER = [f'{k}_lr1e-3' for k in KINDS] + [f'{k}_lr{t}' for t in ('3e-3', '3e-4', '1e-2', '1e-4') for k in KINDS]

STAGES = ('preflight_authorized', 'fit_authorized', 'eval_preflight_authorized', 'dev_eval_authorized', 'analysis_authorized')
read, write, digest, sha = X.read, X.write, X.digest, X.sha


def policy():
    return read(PKG / 'execution_policy_x6b.json')


def guard(stage):
    if stage not in STAGES:
        raise RuntimeError(f'unknown X6B stage {stage}')
    if policy().get(stage) is not True:
        raise RuntimeError(f'{stage} is false in {REL}/execution_policy_x6b.json')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('X6B stages require a Slurm allocation')


def require_release(name, contract=None):
    path = PKG / 'validation_x6b' / name
    if not path.is_file():
        raise RuntimeError(f'Missing X6B release receipt {path}')
    value = read(path)
    if not (value.get('passed') and value.get('manual_audit')) or (contract is not None and value.get('contract') != contract):
        raise RuntimeError(f'Missing or stale audited X6B release: {path}')
    return value


CODE = ('common_x6.py', 'fit_x6.py', 'common_x6b.py', 'fit_x6b.py')


def arm_contract(arm):
    return digest(dict(arm=dict(ARMS[arm]), data=T.data_contract(), sources=T.verify_pins('fit'),
                       package={**{f'x6/{n}': sha(PKG / n) for n in CODE},
                                **{f't1o/{n}': sha(T.PKG / n) for n in ('common_t1o.py', 't1o_losses.py')}}))


def run_dir(arm, preflight=False):
    return PKG / ('validation_fits' if preflight else 'runs') / ARMS[arm]['cell']


def exports():
    """Dev-evaluation checkpoints (repo-relative export paths on the node)."""
    return {arm: f"{REL}/runs/{a['cell']}/export/overrides.safetensors" for arm, a in ARMS.items()}
