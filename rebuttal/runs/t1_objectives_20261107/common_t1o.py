"""T1 objectives package (S2, E10b, E6, E5): constants, arm registry, source pins, policy gates and release helpers.

Importing this module has no side effects besides disabling bytecode writes (the code-bundle import check and the CPU
tests import it). Every GPU/CPU entry point calls guard() and verify_pins() before doing anything.

Digest formulas are the reused code's own:
  digest()    = paper_expansion_20260919/common.py   sha256(json.dumps(v, sort_keys=True))
  p2digest()  = dflash_phase2_20260913/common.py     sha256(json.dumps(v, sort_keys=True, separators=(',', ':')))
"""
import hashlib
import importlib.util
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # never drop __pycache__ into the reused (paper) source trees

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
REL = 'rebuttal/runs/t1_objectives_20261107'

# Reused paper trees (read-only; never written by this package)
OLD = ROOT / 'experiments/dflash_phase2_20260913'            # T1 config, data.Cache, capture.py, interfaces, assets
T1SWEEP = OLD / 't1_sweep'                                     # Table 22 AUF/decay/MSE-32 loop (t1_sweep/train.py)
MSE25 = ROOT / 'experiments/dflash_mse25_20260914'            # canonical T1 fit loop (train.py + cache_view 25% view)
MSE50 = ROOT / 'experiments/dflash_mse50_20260914'            # half-coverage paired capture (capture_phase2.py)
EXPANSION = ROOT / 'experiments/paper_expansion_20260919'     # canonical evaluator; fit_cross (optional T4 arms)
E3 = ROOT / 'rebuttal/runs/e3_t4_mixed_20261107'              # optional T4 arms read E3's released T4 mixed data

# Node / Turing layout (same conventions as E2b/E3)
NODE_ROOT = '/tmp/yashas.kotre/spec_decode'
PY = '/home/yashas.kotre/.venv/bin/python'
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/t1o/code_bundle.tar'
LOGS = os.environ.get('T1O_LOGS', '/home/yashas.kotre/spec_decode/rebuttal/logs/t1o')
TURING_DIR = '/home/yashas.kotre/spec_decode/rebuttal/t1o'

# ---------------------------------------------------------------------------------------------------------------
# S2 data: the 16,384 saved Qwen3-8B NuminaMath trajectories behind T1_mse25_n16384_e3_lr0.001, re-captured (no
# generation) with the paper's own T1 capture path: dense target context (phase2 capture.py) -> 50% paired source
# features (mse50 capture_phase2.py) -> 25% view at fit time (mse25 cache_view.py).
CONFIG = OLD / 'configs/T1.json'
CONFIG_REVISION = 'd24623bd34f9815f5a0d262ffbe8ab02e7f993fdb1899f5f5be173af847b6775'   # = every paper T1 record
COHORT = '/home/yashas.kotre/spec_decode/phase2_shared_audit/T1/cohort.json'
COHORT_SHA256 = '11f0feab807d0cc333ac1f82e759f6cf12f242edad8d1904a4c36ae94b5cdae6'
N_ALL, N_HALF = 16384, 8192
DENSE = PKG / 's2/dense/T1'                    # phase2 capture.py output (rebound cache_root)
DENSE_PF = DENSE / 'preflight'                 # capture.py --preflight writes <cache_root>/preflight
HALF_HERE = PKG / 's2/half'                    # rebound capture_phase2.HERE
HALF = HALF_HERE / 'cache/prompt_response/T1'  # full half cache; cache_view.HALF is rebound here
HALF_PF = HALF_HERE / 'validation/prompt_response/T1'
HALF_GATE = HALF_HERE / 'validation/T1_prompt_response_approved.json'      # capture_phase2's own gate
MSE25_HERE = PKG / 'mse25_view'                                             # rebound mse25 train.HERE
MSE25_GATE = MSE25_HERE / 'validation/T1_prompt_response_approved.json'    # mse25 train.py's own gate
HALF_WORKERS = 2
TASKS = ('math', 'gsm', 'code', 'chat')
CONF_FILES = {t: f'experiments/dflash_phase2_20260913/data/workloads/qwen/{t}_confirmation.json' for t in TASKS}
DEV_FILES = {t: f'experiments/dflash_phase2_20260913/data/workloads/qwen/{t}_development.json' for t in TASKS}
DEV_WORKERS = 4      # E5 dev subset = rows[0::4] of each 128-prompt development file (32 prompts), via --worker 0 --workers 4
DEV_MARKER = 'development_rows_0_mod_4_t1o_e5_lambda_selection'

# Paper fit records used for reproduction checks (local; see reference/paper_reference.json)
PAPER_CANONICAL_EXPORT_SHA = '0a910656'  # prefix of experiments/dflash_phase2_20260913/runs/T1_mse25_n16384_e3_lr0.001 export

# ---------------------------------------------------------------------------------------------------------------
# Arms. trainer: 'mse25' = experiments/dflash_mse25_20260914/train.py (canonical T1 MSE loop, 25% positions);
# 't1_sweep' = experiments/dflash_phase2_20260913/t1_sweep/train.py (Table 22 token-objective loop and MSE-32);
# 'hybrid' = t1_sweep loop with the two existing losses summed; 'fit_cross' = paper_expansion fit_cross.py (T4 only).
# paper_cell=True: the cell id/recipe is a paper cell and is used unchanged.
_E10 = dict(study='E10b', examples=N_HALF, epochs=3)
ARMS = {
    # E6 (1TGT W2) at the canonical T1 recipe: 16,384 examples, 25% positions, LR 1e-3, 6,144 updates. e6_both IS the
    # paper's canonical T1 fit cell and also the canonical-recipe point reported with E10b.
    'e6_both': dict(study='E6', trainer='mse25', examples=N_ALL, epochs=3, lr=1e-3, loss='mse25', eq5='both',
                    cell='T1_mse25_n16384_e3_lr0.001', paper_cell=True, est_fit=27),
    'e6_perstream': dict(study='E6', trainer='mse25', examples=N_ALL, epochs=3, lr=1e-3, loss='mse25', eq5='per_stream',
                         cell='T1_mse25_n16384_e3_lr0.001_eq5perstream', base_cell='T1_mse25_n16384_e3_lr0.001', est_fit=27),
    'e6_fused': dict(study='E6', trainer='mse25', examples=N_ALL, epochs=3, lr=1e-3, loss='mse25', eq5='fused',
                     cell='T1_mse25_n16384_e3_lr0.001_eq5fused', base_cell='T1_mse25_n16384_e3_lr0.001', est_fit=27),
    # E10b (24zd Q2): Table 22 data (first 8,192 of the same cohort), Xavier seed-42 init, AdamW wd 0, clip 1, 5% warmup +
    # cosine, 3 epochs = 3,072 updates, global batch 8, seed-42 epoch shuffles. Only the loss (and LR in {1e-4, 1e-3}) vary.
    'e10_mse25_lr1e-3': dict(_E10, trainer='mse25', lr=1e-3, loss='mse25', eq5='both', cell='T1_mse25_n8192_e3_lr0.001',
                             paper_cell=True, est_fit=14),
    'e10_mse25_lr1e-4': dict(_E10, trainer='mse25', lr=1e-4, loss='mse25', eq5='both', cell='T1_mse25_n8192_e3_lr0.0001',
                             base_cell='T1_mse25_n8192_e3_lr0.001', est_fit=14),
    'e10_mse32_lr1e-3': dict(_E10, trainer='t1_sweep', lr=1e-3, loss='mse', anchors=32, eq5='both',
                             cell='T1_sweep_mse_n8192_a32_e3', paper_cell=True, est_fit=4),
    'e10_mse32_lr1e-4': dict(_E10, trainer='t1_sweep', lr=1e-4, loss='mse', anchors=32, eq5='both',
                             cell='T1_sweep_mse_n8192_a32_e3_lr0.0001', optional='optional_mse32_lr1e4_authorized', est_fit=4),
    'e10_auf_lr1e-4': dict(_E10, trainer='t1_sweep', lr=1e-4, loss='auf', anchors=32, cell='T1_sweep_auf_n8192_a32_e3',
                           paper_cell=True, est_fit=33),
    'e10_auf_lr1e-3': dict(_E10, trainer='t1_sweep', lr=1e-3, loss='auf', anchors=32, cell='T1_sweep_auf_n8192_a32_e3_lr0.001',
                           est_fit=33),
    'e10_decay_lr1e-4': dict(_E10, trainer='t1_sweep', lr=1e-4, loss='decay7', anchors=32, cell='T1_sweep_decay7_n8192_a32_e3',
                             paper_cell=True, est_fit=30),
    'e10_decay_lr1e-3': dict(_E10, trainer='t1_sweep', lr=1e-3, loss='decay7', anchors=32,
                             cell='T1_sweep_decay7_n8192_a32_e3_lr0.001', est_fit=30),
    # E5 (1TGT W1): reconstruction (Eq. 5, 25% positions, FP32) + lambda * AUF (32 anchors, BF16 autocast), jointly, on the
    # E10b common setting at LR 1e-3 (the reconstruction recipe's LR). lambda grid pre-registered; selected on dev tau.
    'e5_hybrid_l0.1': dict(study='E5', trainer='hybrid', examples=N_HALF, epochs=3, lr=1e-3, loss='auf', anchors=32, lam=0.1,
                           eq5='both', cell='T1_e5_hybrid_l0.1_n8192_a32_e3_lr0.001', est_fit=46),
    'e5_hybrid_l1': dict(study='E5', trainer='hybrid', examples=N_HALF, epochs=3, lr=1e-3, loss='auf', anchors=32, lam=1.0,
                         eq5='both', cell='T1_e5_hybrid_l1_n8192_a32_e3_lr0.001', est_fit=46),
    # Optional T4 (Llama-3.1-8B <- Qwen3-4B) E6 arms on E3's released mixed T4 data; E3's own fit is the 'both' arm.
    't4e6_perstream': dict(study='E6-T4', trainer='fit_cross', pair='T4', examples=N_ALL, epochs=3, lr=1e-3, eq5='per_stream',
                           subset_seed='mixed_20261107_e6perstream', optional='optional_t4_e6_authorized', est_fit=18),
    't4e6_fused': dict(study='E6-T4', trainer='fit_cross', pair='T4', examples=N_ALL, epochs=3, lr=1e-3, eq5='fused',
                       subset_seed='mixed_20261107_e6fused', optional='optional_t4_e6_authorized', est_fit=18),
}
for _k, _v in ARMS.items():
    _v.setdefault('pair', 'T1')
    _v['arm'] = _k
E6_ARMS = ('e6_both', 'e6_perstream', 'e6_fused')
E10_ARMS = ('e10_mse25_lr1e-3', 'e10_mse25_lr1e-4', 'e10_mse32_lr1e-3', 'e10_mse32_lr1e-4',
            'e10_auf_lr1e-4', 'e10_auf_lr1e-3', 'e10_decay_lr1e-4', 'e10_decay_lr1e-3')
E5_ARMS = ('e5_hybrid_l0.1', 'e5_hybrid_l1')
T4_ARMS = ('t4e6_perstream', 't4e6_fused')
E5_TIE = 0.01              # relative dev-tau tie band; ties go to the smaller lambda (closer to pure reconstruction)
T4_E3_MANIFEST = 'rebuttal/runs/e3_t4_mixed_20261107/manifests/T4_mixed_20261107.json'
T4_E3_RUN_ID = 'T4_subsetmixed_20261107_fivew'


def updates(arm):
    a = ARMS[arm]
    return a['examples'] * a['epochs'] // 8


def run_dir(arm, preflight=False):
    a = ARMS[arm]
    if a['trainer'] == 'fit_cross':
        return PKG / ('preflight' if preflight else 'fits') / f"{a['pair']}_subset{a['subset_seed']}_fivew"
    return PKG / ('validation_fits' if preflight else 'runs') / a['cell']


def export_rel(arm):
    return str((run_dir(arm) / 'export/overrides.safetensors').relative_to(ROOT))


# ---------------------------------------------------------------------------------------------------------------
# Execution policy (all false as prepared). Optional flags additionally gate the optional arms/passes.
STAGES = ('s2_preflight_authorized', 's2_capture_authorized', 'fit_preflight_authorized', 'fit_authorized',
          'evaluation_preflight_authorized', 'evaluation_dev_authorized', 'evaluation_authorized')
OPTIONAL = ('optional_mse32_lr1e4_authorized', 'optional_e6_extra_passes_authorized',
            'optional_e5_second_lambda_authorized', 'optional_t4_e6_authorized')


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


def p2digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_original(path, name):
    """Execute an unmodified paper module from its ORIGINAL path (its __file__ and source digest stay the paper's)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def policy():
    return read(PKG / 'execution_policy.json')


def guard(stage, optional=None):
    """Refuse unless the stage flag (and the optional-arm flag, if any) is true and a Slurm allocation exists."""
    value = policy()
    for key in [stage] + ([optional] if optional else []):
        if key not in STAGES + OPTIONAL:
            raise RuntimeError(f'unknown policy key {key}')
        if value.get(key) is not True:
            raise RuntimeError(f'{key} is false in {REL}/execution_policy.json; this prepared stage is not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('t1o GPU/CPU stages require a recorded Slurm allocation')


# ---------------------------------------------------------------------------------------------------------------
# Pins: every reused file, by group. sha256 taken from the local repository on 2026-11-07 and cross-checked against the
# paper's records (README section 5). Wrappers call verify_pins(group) before running.
PINS = {
    # phase2 T1 path (dense capture, cache, interfaces, training assets) + T1 config
    'experiments/dflash_phase2_20260913/capture.py': 'e05eee643ff92334ec0a1a00846e5b9117dea0ec396da5cae49b2ed4c016c072',
    'experiments/dflash_phase2_20260913/data.py': 'c84ebe25771d6b4cb4fde8124a02204fd1d9e7853383e54dfb6a0a1622401123',
    'experiments/dflash_phase2_20260913/common.py': '1f9e3d858df9aca82e170d87bf0d44b867d6d359d6fb63c8c0cf3dce7b56f719',
    'experiments/dflash_phase2_20260913/interfaces.py': '92a297ad646f2e9ab76d17032229787ae2a6970c66b2a01b67ac841f29d54e4e',
    'experiments/dflash_phase2_20260913/assets.py': '6693d0aaccf826ac1aade1d33aaba469e7f28d41dadcb9b6effcc5d6649f56a5',
    'experiments/dflash_phase2_20260913/runtime.py': 'e2b769be77ec424d8ab6fd0302420193c54e91168b7a973247e05aca8acef4f4',
    'experiments/dflash_phase2_20260913/configs/T1.json': 'a4c4dead7c5e77e7e74e35aa1174778e835232ca4c22169d46f686b3ec590fe7',
    'experiments/dflash_phase2_20260913/setup/manifest.json': 'c16a0dc21780d0d69bcfcfff705d6087615e00bbbc55cd102abb9f7e22afb7a3',
    'experiments/dflash_phase2_20260913/t1_sweep/train.py': '5458c217adff32bc6ed99a6bdc9fe0d94d9f23319253879d0691844bb50819a8',
    'experiments/dflash_phase2_20260913/worker_bootstrap/sitecustomize.py': '36210401f6ae79efb8d3581bc1e51776e10e1ff137763612be3b961fb27f919b',
    # canonical T1 MSE loop and its 25% view; half capture
    'experiments/dflash_mse25_20260914/train.py': 'b189ad92d96cbe79e4a39443b8da7819332d0af702b3d74feb7d562a704cdc4f',
    'experiments/dflash_mse25_20260914/cache_view.py': '143806c6ef499d39670c49a1f0d872a8b091078f3222d8a2cb6bebd9ddb6b155',
    'experiments/dflash_mse25_20260914/sampling.py': '49f079cb1393bc498e52ef415faefc46dd29f3e778221a2c82bf897c6ff6d049',
    'experiments/dflash_mse25_20260914/manifest.json': '7aff2edf538eb25f128c27db1e94a94f3298fd24d93d26bdcbc1c5fb90170997',
    'experiments/dflash_mse50_20260914/capture_phase2.py': '3b1feeadd93e9c19fc975487a98dc95d355f903e718923fd6f83db22a501a465',
    'experiments/dflash_mse50_20260914/sampling.py': '33bebd6328c96a94af79337b5657a51004f6fff2150538b705c3279dfa48941b',
    # token objectives: AUF formula + pinned SpecForge DFlash family model + pinned upstream DFlash
    'experiments/dflash_auf32_20260912/objectives.py': '0e148eebd4b71a0c09aa0d5d9684027c1a5fc41a5fa6e5cc3a4986021d6acde6',
    'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/algorithms/common/dflash_family_model.py': '92cee15b55df6a8081558cae1f03f3f98257d85227a76ec8aa52bacd79ad2491',
    'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/modeling/draft/dflash.py': '97af112a6ecf66d4b397aae77f0f97c08a49759c6305a4c70577a4f78b45ca90',
    'experiments/dflash_transformers_20260912/upstream/dflash/model.py': 'f55b7fe0a4c0b3073e0f9cdce547cce29f4b8e2168c4d2818760007c43b7651e',
    'experiments/dflash_transformers_20260912/upstream/dflash/benchmark.py': 'd19d3c1688768e13783150ce23178fcf2ed4c94d9ad7960e96f50c99d8a9d48f',
    # canonical evaluator (Tables 3/4 cross-model cells) + canonical fitter (optional T4 arms only)
    'experiments/paper_expansion_20260919/evaluate.py': 'ddc05c57591967afa4ae5e38a8746997a2e0c4305cdf4bf59464b717630c5c0f',
    'experiments/paper_expansion_20260919/common.py': '65187d9d9a3777ed43e17f92b115c3e461e0a79e1781f205b3a58ccdf42aca20',
    'experiments/paper_expansion_20260919/fit_cross.py': '14d87939e4aef9e366de0a17d60fa1f4a4f1a836e44780fb7205c481b4671881',
    'experiments/paper_expansion_20260919/cross_data.py': 'bbf190941848e8ac7ed75ce3548947750925681077ea5148d2ccdfdf9d412148',
    'experiments/dflash_phase2_20260913/configs/T4.json': 'b590bea58a9a282e4c3584918c7f6d26537d50a82eaa2acd3c4e03f48ee84509',
    'experiments/dflash_phase2_20260913/t4/generation.py': '1d636fa9b0d992c3c10e57e56d2c683cb4266e439263b9c311d47653e911b366',
    # evaluation prompts: Table 3/4 T1 cohorts (= eval_sha in the paper's T1 contracts), E5 dev files, canonical warmup
    'experiments/dflash_phase2_20260913/data/workloads/qwen/math_confirmation.json': '5200dc46580c75ac1730e25b97c8b27c38507345f33b63b9dbdb04bf1be84c10',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/gsm_confirmation.json': '1169e676cade2269cf5b95c5ad691c0fedae86b9727ab6654f10e69d585c6390',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/code_confirmation.json': '33c32784926b0dbb9fde8e76970659c286048a5fb2034614a45bccab67353c68',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/chat_confirmation.json': '403f21f1c8d811887fd5a86cd3e8e9cf6f8cac7be1e8f7e975fa29569c1672bb',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/math_development.json': '589aa4fdc6ad61a07645733cc551d5a55409a12f28800bdd0e8f15bb97fdd57c',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/gsm_development.json': '704ba0702116ba797f5fdacb24e094894a4798d278479fad410b5d4429028739',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/code_development.json': '471068ce25ff6361ce4776df44069e66b31e1ad8e59f807665ca01251f057243',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/chat_development.json': '7672a03a9e337bbe8b6492b743621a7c970152b1422a61897fb1224814b0cda4',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/warmup.json': '0ac2272b43dd89238c02a4fffc2e4837098d3cc60a14b0e517fe7fcfb9327401',
    'experiments/dflash_phase2_20260913/data/workloads/llama/math_confirmation.json': 'b78434c0b337931b66628095dbbab29d38ab1e94ec9c600158afb771a3971809',
    'experiments/dflash_phase2_20260913/data/workloads/llama/gsm_confirmation.json': 'e8ccb7904aaa78de47707b7ae81d760b06757f5f4ad2a4bfbd90098b6797a546',
    'experiments/dflash_phase2_20260913/data/workloads/llama/code_confirmation.json': '1877f44dafc4f00fd4afd3bc8e509d3496eb4a5b7e18fe002aa9d0c5828af616',
    'experiments/dflash_phase2_20260913/data/workloads/llama/chat_confirmation.json': '5fc799f7971d77594071f8b87fb834fffc1612cad0b4e7062b037e8448d5470f',
}
GROUPS = {
    's2': ['phase2_20260913/capture.py', 'phase2_20260913/data.py', 'phase2_20260913/common.py', 'configs/T1.json',
           'mse50_20260914', 'sitecustomize'],
    'fit': ['phase2_20260913/data.py', 'phase2_20260913/common.py', 'interfaces.py', 'assets.py', 'configs/T1.json',
            'setup/manifest.json', 't1_sweep/train.py', 'sitecustomize', 'mse25_20260914', 'mse50_20260914/sampling.py',
            'objectives.py', 'SpecForge', 'upstream/dflash/model.py'],
    'fit_cross': ['fit_cross.py', 'cross_data.py', 'paper_expansion_20260919/common.py', 'interfaces.py', 'configs/T4.json'],
    'eval': ['evaluate.py', 'paper_expansion_20260919/common.py', 'runtime.py', 'assets.py', 'upstream/dflash', 'workloads/',
             'configs/T1.json', 'configs/T4.json', 't4/generation.py'],
}


def verify_pins(group=None):
    names = [k for k in PINS if group is None or any(t in k for t in GROUPS[group])]
    assert names, group
    bad = {}
    for k in names:
        p = ROOT / k
        got = sha(p) if p.is_file() else None
        if got != PINS[k]:
            bad[k] = (PINS[k], got)
    if bad:
        raise RuntimeError(f'Reused source differs from its pin (or is unpinned): {bad}')
    return {k: PINS[k] for k in names}


PACKAGE_CODE = ('common_t1o.py', 't1o_losses.py', 'fit_phase2.py', 'fit_t4e6.py', 's2_dense.py', 's2_half.py', 't1o_eval.py')


def package_hashes(names=PACKAGE_CODE):
    return {f't1o/{n}': sha(PKG / n) for n in names if (PKG / n).is_file()}


# ---------------------------------------------------------------------------------------------------------------
# Releases (manual receipts written by release.py after a machine audit; never overwritten)
def require_release(name, contract=None):
    path = PKG / 'validation' / name
    if not path.is_file():
        raise RuntimeError(f'Missing release receipt {path}')
    value = read(path)
    if not (value.get('passed') and value.get('manual_audit')) or (contract is not None and value.get('contract') != contract):
        raise RuntimeError(f'Missing or stale audited release: {path}')
    return value


def data_contract():
    """Key of the released S2 data (dense + half): set at gate G1b from the full-capture machine audit."""
    return require_release('s2_full_release.json')['contract']


def arm_contract(arm, data_key):
    """Fit contract for one arm: arm spec + released S2 data + pinned trainer sources + package wrapper code."""
    a = {k: v for k, v in ARMS[arm].items() if k not in ('est_fit',)}
    group = 'fit_cross' if a['trainer'] == 'fit_cross' else 'fit'
    return digest(dict(arm=a, data=data_key, sources={k: PINS[k] for k in PINS if any(t in k for t in GROUPS[group])},
                       package=package_hashes(('common_t1o.py', 't1o_losses.py', 'fit_phase2.py', 'fit_t4e6.py'))))


def provenance(stage, original=None, argv=None, rebinds=None, extra=None):
    """Per-job receipt (rank 0 only): wrapper/original hashes, argv, rebinds, node, job, bundle sha."""
    if os.environ.get('LOCAL_RANK') not in (None, '0'):
        return
    job = os.environ.get('SLURM_JOB_ID', 'nojob')
    caller = Path(sys.argv[0]).resolve()
    value = dict(stage=stage, job_id=job, node=socket.gethostname(),
                 time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                 wrapper=str(caller), wrapper_sha256=sha(caller) if caller.is_file() else None,
                 package=package_hashes(), original=str(original) if original else None,
                 original_sha256=sha(original) if original else None, argv=list(argv if argv is not None else sys.argv),
                 rebinds=rebinds or [], bundle_sha256=os.environ.get('T1O_BUNDLE_SHA256'), extra=extra or {})
    write(PKG / 'provenance' / f'{stage}_{job}.json', value)


def flat(d, prefix=''):
    out = {}
    for k, v in d.items():
        key = f'{prefix}{k}'
        if isinstance(v, dict) and k not in ('artifact_sha256', 'code'):
            out.update(flat(v, key + '.'))
        else:
            out[key] = v
    return out


def field_diff(new, ref):
    a, b = flat(new), flat(ref)
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
