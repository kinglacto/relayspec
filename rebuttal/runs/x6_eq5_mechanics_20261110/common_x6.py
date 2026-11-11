"""X6 (Eq. 5 optimization mechanics; 1TGT W2): constants, arm registry, policy gates and release helpers.

Reuses the T1 objectives package (rebuttal/runs/t1_objectives_20261107, "T1o") by import only; nothing in T1o is edited.
Importing this module has no side effects besides disabling bytecode writes.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
REL = 'rebuttal/runs/x6_eq5_mechanics_20261110'
T1O = ROOT / 'rebuttal/runs/t1_objectives_20261107'
sys.path.insert(0, str(T1O))
import common_t1o as T  # noqa: E402  (T1o constants, pins, loaders; read-only)

NODE_ROOT = '/tmp/yashas.kotre/spec_decode'
PY = '/home/yashas.kotre/.venv/bin/python'
TURING_DIR = '/home/yashas.kotre/spec_decode/rebuttal/x6'
BUNDLE = f'{TURING_DIR}/code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs/x6'

# --------------------------------------------------------------------------------------------------------------
# S2 arms (user reprioritization 2026-11-10, before any output: Eq. 5 vs fused-only only): e6_both and e6_fused refit with
# seeds 43 and 44. The seed controls exactly two things in the paper loop (experiments/dflash_mse25_20260914/train.py):
#   (1) the Xavier-uniform initialization of the five maps: interfaces.initial_maps(ds, dt, seed=42) (own torch.Generator);
#   (2) the per-epoch data order: random.Random(42 + epoch).shuffle(range(n)).
# The loop's other seeds (torch.manual_seed(42) after process-group init; torch.manual_seed(42000+...) before every
# micro-batch) feed no random operation on the reconstruction path (no dropout, no anchor sampling) and are unchanged.
# S5 arms (data efficiency): e6_both / e6_fused at 2,048 and 4,096 trajectories (the first n of the same cohort, as the
# paper's T1 data-size cells T1_mse25_n{4096,8192,16384}_e3_lr0.001: 3 epochs = 3n/8 updates, LR 1e-3, seed 42).
BASE_CELL = 'T1_mse25_n16384_e3_lr0.001'
BASE_CELL_4096 = 'T1_mse25_n4096_e3_lr0.001'
E6 = {'both': ('e6_both', BASE_CELL), 'fused': ('e6_fused', BASE_CELL + '_eq5fused'),
      'perstream': ('e6_perstream', BASE_CELL + '_eq5perstream')}
MODES = {'both': 'both', 'fused': 'fused', 'perstream': 'per_stream'}
SFX = {'both': '', 'fused': '_eq5fused'}
NEW_SEEDS = (43, 44)
S4_UPDATES = 2048            # S4 dropped by the user's reprioritization (kept in code, not run)
S4_PREFLIGHT_UPDATES = 2

ARMS = {}
for _k in ('both', 'fused'):
    for _s in NEW_SEEDS:
        ARMS[f'{_k}_s{_s}'] = dict(study='S2', kind=_k, eq5=MODES[_k], seed=_s, t1o_arm=E6[_k][0], base_cell=BASE_CELL,
                                   examples=16384, cell=f'{E6[_k][1]}_x6s{_s}', s4=False)
    for _n in (2048, 4096):
        ARMS[f'{_k}_n{_n}'] = dict(study='S5', kind=_k, eq5=MODES[_k], seed=42, t1o_arm=E6[_k][0], base_cell=BASE_CELL_4096,
                                   examples=_n, cell=f'T1_mse25_n{_n}_e3_lr0.001{SFX[_k]}_x6', s4=False)
for _k, _v in ARMS.items():
    _v['arm'] = _k
FIT_ARMS = tuple(ARMS)


def updates(arm):
    return ARMS[arm]['examples'] * 3 // 8


# The fits analysed in S2/S3/S5: seed 42 = the released T1o E6 runs (read-only, node08 scratch), the rest = X6 fits.
def fit_dirs(node_root=NODE_ROOT):
    out = {}
    for k, (_, cell) in E6.items():
        out[(k, 42)] = Path(node_root) / T.REL / 'runs' / cell
    for arm, a in ARMS.items():
        key = (a['kind'], a['seed']) if a['study'] == 'S2' else (a['kind'], f"n{a['examples']}")
        out[key] = Path(node_root) / REL / 'runs' / a['cell']
    return out


# Dev-evaluation checkpoints (repo-relative export paths; seed 42 = T1o released exports)
def checkpoints():
    out = {f'{k}_s42': f"{T.REL}/runs/{E6[k][1]}/export/overrides.safetensors" for k in ('both', 'fused')}
    out.update({arm: f"{REL}/runs/{a['cell']}/export/overrides.safetensors" for arm, a in ARMS.items()})
    return out


def run_dir(arm, preflight=False):
    return PKG / ('validation_fits' if preflight else 'runs') / ARMS[arm]['cell']


# --------------------------------------------------------------------------------------------------------------
STAGES = ('preflight_authorized', 'fit_authorized', 's1_authorized', 's3_capture_authorized', 's3_eval_authorized',
          'dev_eval_authorized', 's4_authorized', 's4_analysis_authorized')


def read(path):
    return json.loads(Path(path).read_text())


write, digest, sha = T.write, T.digest, T.sha


def policy():
    return read(PKG / 'execution_policy.json')


def guard(stage):
    if stage not in STAGES:
        raise RuntimeError(f'unknown stage {stage}')
    if policy().get(stage) is not True:
        raise RuntimeError(f'{stage} is false in {REL}/execution_policy.json')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('X6 GPU/CPU stages require a Slurm allocation')


PACKAGE_CODE = ('common_x6.py', 'fit_x6.py', 's1_spectra.py', 's3_capture.py', 's3_errors.py', 's4_attribution.py',
                'features_x6.py', 'x6_eval.py')


def package_hashes():
    out = {f'x6/{n}': sha(PKG / n) for n in PACKAGE_CODE if (PKG / n).is_file()}
    out.update({f't1o/{n}': sha(T.PKG / n) for n in ('common_t1o.py', 't1o_losses.py')})
    return out


def require_release(name, contract=None):
    path = PKG / 'validation' / name
    if not path.is_file():
        raise RuntimeError(f'Missing release receipt {path}')
    value = read(path)
    if not (value.get('passed') and value.get('manual_audit')) or (contract is not None and value.get('contract') != contract):
        raise RuntimeError(f'Missing or stale audited release: {path}')
    return value


def arm_contract(arm):
    """Fit contract: arm spec + T1o's released S2 data key + pinned paper sources + X6/T1o wrapper code."""
    a = dict(ARMS[arm])
    return digest(dict(arm=a, data=T.data_contract(), sources=T.verify_pins('fit'),
                       package={k: v for k, v in package_hashes().items() if k in
                                ('x6/common_x6.py', 'x6/fit_x6.py', 't1o/common_t1o.py', 't1o/t1o_losses.py')}))


STAGE_CODE = {'s1': ('s1_spectra.py',), 's3_capture': ('s3_capture.py',), 's3_eval': ('s3_errors.py',),
              's4_analysis': ('s4_attribution.py',)}


def stage_contract(stage):
    """Contract of an analysis stage: stage + T1o data key + that stage's code (+ shared helpers)."""
    names = STAGE_CODE[stage] + ('common_x6.py', 'features_x6.py')
    return digest(dict(stage=stage, data=T.data_contract(), code={n: sha(PKG / n) for n in names},
                       t1o={n: sha(T.PKG / n) for n in ('common_t1o.py',)}))


def provenance(stage, extra=None):
    import socket
    import time
    if os.environ.get('LOCAL_RANK') not in (None, '0'):
        return
    job = os.environ.get('SLURM_JOB_ID', 'nojob')
    write(PKG / 'provenance' / f'{stage}_{job}.json',
          dict(stage=stage, job_id=job, node=socket.gethostname(), time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               package=package_hashes(), argv=sys.argv, bundle_sha256=os.environ.get('X6_BUNDLE_SHA256'), extra=extra or {}))
