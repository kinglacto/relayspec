"""L4/L5 package constants and helpers (no torch import at module level).

Single source of truth for the pre-registered design (README.md section 2). Changing this file after any L4/L5
output exists violates the pre-registration. L4/L5 reuse the L1 package (rebuttal/runs/l1_lora_sweep_20261107):
its fit wrapper, S1 data, PCA bases, evaluation contract and selected learning rates. The L1 files are imported
from their own location and are never modified; their SHA-256 are pinned below and checked before every use.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # never leave .pyc files in L1's folder or in the historical experiment folders

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
PKG_REL = 'rebuttal/runs/l45_maps_vs_lora_20261107'
L1_REL = 'rebuttal/runs/l1_lora_sweep_20261107'
L1 = ROOT / L1_REL
X = ROOT / 'experiments/paper_expansion_20260919'
NODE_ROOT = '/tmp/yashas.kotre/spec_decode'

DOMAINS = ['math', 'kicad', 'nanocoder']
NAMES = {'math': 'GSM8K', 'kicad': 'KiCad', 'nanocoder': 'NanoCoder'}
SUBSET = 43                      # L4 trains on prefixes of L1's subset-43 manifest (the L1 sweep subset)
SIZES = [16, 128, 512, 2048]     # L4 training-set sizes; N = 4,096 is L1's own subset-43 fit at the selected LR
FULL = 4096
LRS = {'3e-5': 3e-5, '1e-4': 1e-4, '3e-4': 3e-4, '1e-3': 1e-3}   # = common_l1.LRS (checked in test_cpu.py)
PREFLIGHT_LR = '1e-3'            # fit preflights use the top of L1's grid, as L1's fit preflights did

# L4 arms (README 2.1). The primary pair is pre-registered; O1 (equal-parameter pair, L2 sizes) runs only if the
# lead sets o1_authorized before any L4 test output exists.
PRIMARY = ['maps_full', 'body_r128']
O1 = ['maps_r128', 'body_r11']
L5_KINDS = ['maps_full', 'body_r128']
BODY_PER_RANK = 286_720
KIND_PARAMS = {'maps_full': 32_768_000, 'body_r128': 128 * BODY_PER_RANK, 'maps_r128': 3_276_800, 'body_r11': 11 * BODY_PER_RANK}

# fit preflights (2 updates each, LR 1e-3): every (domain, primary kind) at N = 2,048, plus GSM8K maps_full at the
# three other sizes (runtime proof of the update-count substitution at every N); O1 adds its kinds at N = 2,048
FIT_PREFLIGHTS = [(d, k, 2048) for d in DOMAINS for k in PRIMARY] + [('math', 'maps_full', n) for n in (16, 128, 512)]
O1_FIT_PREFLIGHTS = [(d, k, 2048) for d in DOMAINS for k in O1]

# L5: each target LoRA keeps its adapter, tokenizer, chat template and warmup; only the 128-prompt workload changes
WORKLOADS = {t: [w for w in DOMAINS if w != t] for t in DOMAINS}
L5_CELLS = [(t, w) for t in DOMAINS for w in WORKLOADS[t]]
EVAL_FILE = {d: f'experiments/dflash_auf32_20260912/setup/{d}_eval.json' for d in DOMAINS}
EVAL_SHA = {  # paper eval_sha of the 128 Table-2 prompt files (= L1 validation/eval_templates.json, = local files)
    'math': 'e0ef0088ca471b7d3b714b821ad5b27fc548ab88df8a66449649e08d5c7d49c4',
    'kicad': '776c763fa3dc62b07624b853af68d8723321c64727409f3ff7f51723d646bcf2',
    'nanocoder': 'ce2d3d0624de40d937bcf5ba5bba171d112de3a0e3d928408a649b237dee6334',
}
NATIVE_PASSES = [0, 1, 2]        # unadapted drafter on each L5 cell: 3 timing passes (the denominator)
MAPPED_PASSES = [0]              # every L4/L5 checkpoint: one timing pass (equal for maps and LoRA)
NOISE_BAND = 0.02                # = L1 TIE_BAND: one-pass timing noise 1-3 %

# L1 files that L4/L5 import or read (unchanged); refuse on any mismatch (local and on node08)
L1_CODE = {
    'l1_fit.py': '717e9544039fe5f2f8a86f3b3da86df70a57fc822cf112a4847c6177f86558d6',
    'common_l1.py': '993ecaee619d0c7f212f287f431797d90fd76bb88f776e31cfdce52ce358405e',
    'pinned.py': 'bd71442bea7db5e4c12932c8d26c5e7875fb19a0a23a7a58edbd073580529c5d',
    'export_index.py': '534b3998cc78d5b76e764418ca3e5167f84121c9fe4cc68ac7a21dddcacf59cf',   # L1 Amendment A2 (FP32 error bound)
}
L1_LOCAL_ONLY = {   # read by the local audits only (contract reconstruction, templates)
    'audit_fits.py': '74b08418dead13c820b2dc2aed1602c4d1e01b1995d48b06652d42dd14889fa8',
    'validation/pca_sha256.json': '9e0a5700d925755c2b9615574675a2857e9b62432b51014e8beceec0d6dad7ab',
    'validation/eval_templates.json': '9b958de5d36d4678c96884503a4eefe66e90b189a63e8a99a4a0d5ef29bcc788',
}
# L1 S1 receipt (validation/s1_receipt.json, audited at L1 gate G3): subset-43 manifest contracts
L1_MANIFEST = {
    'math': '212d446f581bfa9df241b3a1332114aee8c89818efd3ca22e3329edbd4d7b9fb',
    'kicad': 'f670d1432b9031717acc32801b3bc1cab62a2e83d34b3d15b53283794e086aa3',
    'nanocoder': '30401cd2f17377e7224ababa00872a8f53a258719bba202c7334596b66e7c915',
}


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


def l4_run(d, kind, lr, n):
    """Fit directory name = canonical size + identity with the LR tag (as L1) and the training-set size appended."""
    return f'4b_{d}_subset{SUBSET}_{kind}_lr{lr}_n{n}'


def l1_run(d, subset, kind, lr):
    return f'4b_{d}_subset{subset}_{kind}_lr{lr}'


def manifest_rel(d, n):
    return f'{PKG_REL}/manifests/4b_{d}_subset{SUBSET}_n{n}.json'


def verify_l1(local=True):
    """Refuse unless every L1 file this package imports/reads has its pinned SHA-256."""
    files = dict(L1_CODE, **(L1_LOCAL_ONLY if local else {}))
    bad = {k: (sha(L1 / k) if (L1 / k).is_file() else 'missing') for k in files
           if not (L1 / k).is_file() or sha(L1 / k) != files[k]}
    if bad:
        raise RuntimeError(f'L1 files differ from the pinned versions (update the pins only after review): {bad}')
    return files


def load_l1(name, alias=None):
    """Import an L1 module from its own file under a name that cannot collide with this package's modules (both
    packages have audit_fits.py, make_jobs.py, ...). L1 modules put their folder first on sys.path when imported;
    this package's folder is put back in front afterwards so that its own module names always win."""
    import importlib.util
    alias = alias or name
    if alias in sys.modules:
        return sys.modules[alias]
    if str(L1) not in sys.path:
        sys.path.append(str(L1))
    spec = importlib.util.spec_from_file_location(alias, L1 / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    while str(PKG) in sys.path:
        sys.path.remove(str(PKG))
    sys.path.insert(0, str(PKG))
    return mod


def guard(key):
    policy = read(PKG / 'execution_policy.json')
    if not policy.get(key, False):
        raise RuntimeError(f'{key} is false in {PKG.name}/execution_policy.json; not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU/CPU stage work requires a recorded Slurm allocation')


def binding():
    """L1 selection/checkpoint binding written by bind_l1.py (after L1 gates G7/G8)."""
    f = PKG / 'validation/l1_binding.json'
    if not f.exists():
        raise SystemExit('validation/l1_binding.json missing: run bind_l1.py after L1 selection (README gate G2)')
    return read(f)
