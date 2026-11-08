"""L1/L2/L3 package constants and small helpers (no torch import at module level).

Everything that defines the pre-registered design lives here so that wrappers, job rendering,
audits and selection read one source of truth. Changing this file after any output exists
violates the pre-registration (README.md, section 2).
Amendment A3 (2026-11-08, user-approved, README): only the A3_* constants and ALL_LRS were added, and lr_tag() looks
the tag up in ALL_LRS. LRS (the original grid) and every other constant are unchanged.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # never leave .pyc files in the historical experiment directories

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
PKG_REL = 'rebuttal/runs/l1_lora_sweep_20261107'
X = ROOT / 'experiments/paper_expansion_20260919'          # canonical E2 code (fit_lora.py, evaluate.py, ...)
NODE_ROOT = '/tmp/yashas.kotre/spec_decode'

DOMAINS = ['math', 'kicad', 'nanocoder']
SUBSETS = [43, 44]
SWEEP_SUBSET = 43                 # LR sweep and dev selection use subset-43 fits only (README 2.3)
FINAL_SUBSET = 44                 # subset 44 is fitted at the selected LR only
LRS = {'3e-5': 3e-5, '1e-4': 1e-4, '3e-4': 3e-4, '1e-3': 1e-3}
PAPER_LR = '1e-4'

# kinds accepted by the unchanged fit_lora.py argparse, in its literal order
PAPER_KINDS = ['maps_full', 'fusion_delta', 'body_r128', 'joint_auf', 'maps_r128']
JOINT = 'mapsfull_body_r128'      # L3: five identity maps + drafter body LoRA r128, trained jointly
NEW_KINDS = ['body_r11', 'body_r16', 'body_r64', 'body_r256', JOINT]

# per-rank body LoRA size: 5 layers x (q 2560->4096, k/v 2560->1024, o 4096->2560,
# gate/up 2560->9728, down 9728->2560) = 5 x 57,344 = 286,720 parameters per rank
BODY_PER_RANK = 286_720
ARMS = [  # name, kind, studies, trainable parameters (verified on the meta device by test_cpu.py)
    dict(arm='maps_full', kind='maps_full', studies=['L1', 'L3'], params=32_768_000),
    dict(arm='maps_r128', kind='maps_r128', studies=['L1', 'L2'], params=3_276_800),
    dict(arm='fusion_delta', kind='fusion_delta', studies=['L1'], params=32_768_000),
    dict(arm='body_r16', kind='body_r16', studies=['L1'], params=16 * BODY_PER_RANK),
    dict(arm='body_r64', kind='body_r64', studies=['L1'], params=64 * BODY_PER_RANK),
    dict(arm='body_r128', kind='body_r128', studies=['L1', 'L3'], params=128 * BODY_PER_RANK),
    dict(arm='body_r256', kind='body_r256', studies=['L1'], params=256 * BODY_PER_RANK),
    dict(arm='body_r11', kind='body_r11', studies=['L2'], params=11 * BODY_PER_RANK),
    dict(arm='maps_full+body_r128', kind=JOINT, studies=['L3'], params=32_768_000 + 128 * BODY_PER_RANK),
]
KIND_PARAMS = {a['kind']: a['params'] for a in ARMS}
# Paper pass convention for the placement table (results/*_architecture_greedy.json):
# five per-stream maps 3 timing passes per checkpoint, every other placement 1; native 3.
TEST_PASSES = {a['kind']: ([0, 1, 2] if a['kind'] == 'maps_full' else [0]) for a in ARMS}
NATIVE_TEST_PASSES = [0, 1, 2]
TIE_BAND = 0.02                   # selection: LRs within 2% of the best dev TPS are tied -> higher tau wins

PAPER_COLLECTION = {  # E2 full collection contracts (validation/collection_4b_*_release.json)
    'math': 'b71ac7762038935508aca3982fa516c26c285f0572b9c6aa564f8454a5f88050',
    'kicad': '415003e99be2c2df12437bbc8d72638909f8c9991af0cee576d21f69e5f1e2be',
    'nanocoder': '457c49a275be8ec84214c9a655a617bbbd35ae0e9fd6c7aef1429dc927c83690',
}
PAPER_PREFLIGHT_COLLECTION = {  # E2 bounded collection preflights (validation/remote_audit/node09/...)
    'math': '9d4c92a49257a2384278f0251c01d8680f5fd6a488b4879a0915e813130bb10c',
    'kicad': 'e5ad7e3e9ad7a2480a07fe1256b2f01b10444e595255a8fce105ca8484da528b',
    'nanocoder': 'f85b5732d4c9f4fafc2b8c94b0025eeeb33971986fbd7458a39b76a8f37630bd',
}
REGENERATE = ['math', 'nanocoder']   # KiCad E2 token sequences survive (eagle_repeats sources backup)

# Amendment A3 (2026-11-08): the grid gains 3e-3 for six L1 arms only (maps included, so the extension is symmetric).
# body_r11 (L2), maps_r128 and maps_full+body_r128 (L3) are not extended. The A3 dev campaign compares, per (arm,
# target), the re-measured incumbent LR (selection.json, existing subset-43 export) with the new 3e-3 fit under the
# unchanged rule (select_lr.choose). Evaluations of this campaign carry case['l1_campaign'] = 'a3' (l1_eval.py).
A3_LRS = {'3e-3': 3e-3}
ALL_LRS = dict(LRS, **A3_LRS)
A3_KINDS = ['maps_full', 'fusion_delta', 'body_r16', 'body_r64', 'body_r128', 'body_r256']
A3_CAMPAIGN = 'a3'


def lr_tag(lr):
    return next(k for k, v in ALL_LRS.items() if v == lr) if not isinstance(lr, str) else lr


def run_id(domain, subset, kind, lr):
    """Fit directory name: the canonical size_identity() with the LR appended (l1_fit.identity)."""
    return f'4b_{domain}_subset{subset}_{kind}_lr{lr_tag(lr)}'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1) + '\n')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def guard(key):
    """Package execution policy + Slurm allocation check; every GPU entry point calls this."""
    policy = read(PKG / 'execution_policy.json')
    if not policy.get(key, False):
        raise RuntimeError(f'{key} is false in {PKG.name}/execution_policy.json; not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU/CPU stage work requires a recorded Slurm allocation')


def require_release(name, contract):
    """Package-local audited release (written only by the audit_*.py scripts after review)."""
    path = PKG / 'validation' / name
    release = read(path) if path.exists() else {}
    if not (release.get('passed') and release.get('manual_audit') and release.get('contract') == contract):
        raise RuntimeError(f'Missing or stale audited release: {path}')
