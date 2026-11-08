"""L6 package constants, arm registry, source pins, policy gate and release helpers (no torch import at module level).

L6 (plan row L6, reviewer aBh8 W1): on T1 = Qwen3-8B target <- Qwen3-4B DFlash drafter the target width (4,096) differs
from what the drafter's fusion reads (5 x 2,560), so a drafter LoRA alone cannot be applied. The arms put a drafter-body
LoRA r128 behind a FROZEN projection (a: the maps' own untrained Xavier init; b: a fixed least-squares projection solved
with the paper's closed-form solver) and train it with the paper's T1 output objective (AUF, Table 22 loop); they are
compared with the paper's RelaySpec maps. Single source of truth for the pre-registered design (README section 3);
changing it after any L6 output exists violates the pre-registration.

Importing this module has no side effects besides disabling bytecode writes (the bundle import check and the CPU tests
import it).
"""
import hashlib
import importlib.util
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True   # never drop __pycache__ into the reused paper trees or into other packages

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
REL = 'rebuttal/runs/l6_crossmodel_lora_20261107'

# reused paper trees (read-only)
OLD = ROOT / 'experiments/dflash_phase2_20260913'             # T1 config, data.Cache, interfaces, assets, t1_sweep loop
T1SWEEP = OLD / 't1_sweep'
CF = ROOT / 'experiments/dflash_matched_domain_closed_form_20260924'   # paper closed-form weighted least squares
EXPANSION = ROOT / 'experiments/paper_expansion_20260919'     # canonical evaluator, cross_data (half -> 25% reader)
CONFIG = OLD / 'configs/T1.json'
CONFIG_REVISION = 'd24623bd34f9815f5a0d262ffbe8ab02e7f993fdb1899f5f5be173af847b6775'   # = every paper T1 record
COHORT = '/home/yashas.kotre/spec_decode/phase2_shared_audit/T1/cohort.json'
COHORT_SHA256 = '11f0feab807d0cc333ac1f82e759f6cf12f242edad8d1904a4c36ae94b5cdae6'

# T1 S2 data, re-captured by the t1_objectives package (read-only reuse; never written here)
T1O_REL = 'rebuttal/runs/t1_objectives_20261107'
T1O = ROOT / T1O_REL
DENSE = T1O / 's2/dense/T1'                                    # phase2 capture.py dense target context (AUF data)
HALF = T1O / 's2/half/cache/prompt_response/T1'                # mse50 half paired cache (-> canonical 25% positions)
HALF_PAPER_PREFIX = 'experiments/dflash_mse50_20260914/cache/prompt_response/T1/'
HALF_L6_PREFIX = f'{T1O_REL}/s2/half/cache/prompt_response/T1/'
T1O_S2_RELEASE = T1O / 'validation/s2_full_release.json'      # t1o gate G1b (data contract)
# t1o reference cells reused read-only (README 3.4); t1o arm -> L6 label
T1O_REF_CELLS = {'e6_both': 'T1_mse25_n16384_e3_lr0.001', 'e10_mse25_lr1e-3': 'T1_mse25_n8192_e3_lr0.001',
                 'e10_auf_lr1e-4': 'T1_sweep_auf_n8192_a32_e3', 'e10_auf_lr1e-3': 'T1_sweep_auf_n8192_a32_e3_lr0.001'}
T1O_REFERENCES = {
    'e6_both': 'RelaySpec maps, paper canonical T1 recipe (Eq. 5, 16,384, LR 1e-3, 6,144 updates) = Tables 3/4 cell',
    'e10_mse25_lr1e-3': 'RelaySpec maps, paper recipe on the L6 data (Eq. 5, first 8,192, LR 1e-3, 3,072 updates)',
    'e10_auf_lr1e-4': 'trainable maps + AUF (Table 22 AUF row; same data/loop/schedule as the L6 arms), LR 1e-4',
    'e10_auf_lr1e-3': 'trainable maps + AUF, LR 1e-3',
}

# Node / Turing layout
NODE_ROOT = '/tmp/yashas.kotre/spec_decode'
PY = '/home/yashas.kotre/.venv/bin/python'
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/l6_code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs_l6'
LOCK = f'{NODE_ROOT}/.rebuttal-extract.lock'

# ------------------------------------------------------------------------------------------------ pre-registered design
N_TRAIN, EPOCHS, ANCHORS = 8192, 3, 32          # Table 22 T1 AUF recipe: first 8,192 cohort trajectories, 3 epochs
UPDATES = N_TRAIN * EPOCHS // 8                 # 3,072 updates at global batch 8 (2 GPUs x 2 x accumulation 2)
LORA = dict(r=128, lora_alpha=256, lora_dropout=0, bias='none',
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
BODY_PARAMS = 128 * 286_720                     # 36,700,160 (5 layers; = L1/Table 21 body_r128 on the same drafter)
INTERFACE_PARAMS = 5 * 2560 * 4096              # 52,428,800 frozen projection entries (not trained in L6 arms)
SOLVE_DOMAIN = 'numina8192'                     # regression.run_id('T1', domain) -> T1_matched_numina8192_weighted_feature_ls
SOLVE_RUN = f'T1_matched_{SOLVE_DOMAIN}_weighted_feature_ls'
SOLVE_MANIFEST = f'{REL}/manifests/T1_numina8192_ls.json'
SOLVE_PF_MANIFEST = f'{REL}/manifests/T1_numina16_ls_preflight.json'
SOLVE_PF_RECORDS = 16


def cell_id(interface, lr):
    return f'T1_l6_{interface}_body_r128_n{N_TRAIN}_a{ANCHORS}_e{EPOCHS}_lr{float(lr)!r}'


ARMS = {   # fit arms: body LoRA r128 behind a frozen projection, AUF, t1_sweep loop (README 3.2)
    'xavier_r128_lr1e-4': dict(interface='xavier', lr=1e-4, core=True),
    'lsq_r128_lr1e-4': dict(interface='lsq', lr=1e-4, core=True),
    'xavier_r128_lr1e-3': dict(interface='xavier', lr=1e-3, core=False),   # O1 (LR grid), decided before any fit
    'lsq_r128_lr1e-3': dict(interface='lsq', lr=1e-3, core=False),
}
for _k, _v in ARMS.items():
    _v.update(arm=_k, cell=cell_id(_v['interface'], _v['lr']), loss='auf', anchors=ANCHORS, epochs=EPOCHS,
              examples=N_TRAIN, lora=dict(LORA), trainer='t1_sweep', template='T1_fivew_auf_n4096_a32')
PAPER_LR = 1e-4                                  # Table 22 AUF row LR (and the paper's body-LoRA LR, Table 21)
LSQ_ONLY = 'lsq_only'                            # evaluation-only arm: the frozen least-squares projection alone
TASKS = ('math', 'gsm', 'code', 'chat')
CONF_FILES = {t: f'experiments/dflash_phase2_20260913/data/workloads/qwen/{t}_confirmation.json' for t in TASKS}
DEV_FILES = {t: f'experiments/dflash_phase2_20260913/data/workloads/qwen/{t}_development.json' for t in TASKS}
DEV_WORKERS = 4                                  # O1 dev subset = rows[0::4] of each development file (32 prompts; = t1o)
DEV_MARKER = 'development_rows_0_mod_4_l6_lr_selection'
DEV_TIE = 0.01                                   # O1: relative dev-tau band; ties go to the paper LR 1e-4

# ------------------------------------------------------------------------------------------------ policy
STAGES = ('solve_preflight_authorized', 'fit_preflight_authorized', 'solve_authorized',
          'fit_authorized', 'eval_preflight_authorized', 'eval_dev_authorized', 'eval_authorized')
OPTIONAL = ('o1_lr_grid_authorized', 'fallback_native_authorized', 'fallback_reference_eval_authorized')

# ------------------------------------------------------------------------------------------------ pins
PINS = {
    # closed-form weighted least squares (paper Table 3 closed-form column); contract code map = these three files
    'experiments/dflash_matched_domain_closed_form_20260924/regression.py': '1401b03b574c02cef6a3db2229e0a0c2782f018407ad01c202e116d2ab9360ec',
    'experiments/dflash_matched_domain_closed_form_20260924/common.py': '4eb171c7e682b919c30399d3f0e37f3df70dc37bb56a689631a771a76b8f223b',
    'experiments/dflash_matched_domain_closed_form_20260924/build_manifest.py': 'cfc6473be6519877d5a0c37201e11f836ac4784d400046c4e709b8192c6f70c2',
    # canonical T1 25% reader (half cache -> quarter positions), used by fit_cross on T1_canonical
    'experiments/paper_expansion_20260919/cross_data.py': 'bbf190941848e8ac7ed75ce3548947750925681077ea5148d2ccdfdf9d412148',
    'experiments/paper_expansion_20260919/common.py': '65187d9d9a3777ed43e17f92b115c3e461e0a79e1781f205b3a58ccdf42aca20',
    'experiments/paper_expansion_20260919/manifests/T1_canonical.json': 'bdfda63912be6a2db4f0b5797fd29ccd798463145fb3e01fd6adc69ad0ec101b',
    'experiments/dflash_mse25_20260914/sampling.py': '49f079cb1393bc498e52ef415faefc46dd29f3e778221a2c82bf897c6ff6d049',
    'experiments/dflash_mse50_20260914/sampling.py': '33bebd6328c96a94af79337b5657a51004f6fff2150538b705c3279dfa48941b',
    # Table 22 T1 token-objective loop and the phase2 assets it imports (= t1o PINS)
    'experiments/dflash_phase2_20260913/t1_sweep/train.py': '5458c217adff32bc6ed99a6bdc9fe0d94d9f23319253879d0691844bb50819a8',
    'experiments/dflash_phase2_20260913/common.py': '1f9e3d858df9aca82e170d87bf0d44b867d6d359d6fb63c8c0cf3dce7b56f719',
    'experiments/dflash_phase2_20260913/data.py': 'c84ebe25771d6b4cb4fde8124a02204fd1d9e7853383e54dfb6a0a1622401123',
    'experiments/dflash_phase2_20260913/interfaces.py': '92a297ad646f2e9ab76d17032229787ae2a6970c66b2a01b67ac841f29d54e4e',
    'experiments/dflash_phase2_20260913/assets.py': '6693d0aaccf826ac1aade1d33aaba469e7f28d41dadcb9b6effcc5d6649f56a5',
    'experiments/dflash_phase2_20260913/runtime.py': 'e2b769be77ec424d8ab6fd0302420193c54e91168b7a973247e05aca8acef4f4',
    'experiments/dflash_phase2_20260913/configs/T1.json': 'a4c4dead7c5e77e7e74e35aa1174778e835232ca4c22169d46f686b3ec590fe7',
    'experiments/dflash_phase2_20260913/setup/manifest.json': 'c16a0dc21780d0d69bcfcfff705d6087615e00bbbc55cd102abb9f7e22afb7a3',
    'experiments/dflash_phase2_20260913/worker_bootstrap/sitecustomize.py': '36210401f6ae79efb8d3581bc1e51776e10e1ff137763612be3b961fb27f919b',
    'experiments/dflash_auf32_20260912/objectives.py': '0e148eebd4b71a0c09aa0d5d9684027c1a5fc41a5fa6e5cc3a4986021d6acde6',
    'experiments/dflash_auf32_20260912/model.py': '05c2ff574730fda16f1d562dd870820623078022766350daf42229f41d1f0565',
    'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/algorithms/common/dflash_family_model.py': '92cee15b55df6a8081558cae1f03f3f98257d85227a76ec8aa52bacd79ad2491',
    'experiments/dflash_lora_objective_20260907/upstream/SpecForge/specforge/modeling/draft/dflash.py': '97af112a6ecf66d4b397aae77f0f97c08a49759c6305a4c70577a4f78b45ca90',
    'experiments/dflash_transformers_20260912/upstream/dflash/model.py': 'f55b7fe0a4c0b3073e0f9cdce547cce29f4b8e2168c4d2818760007c43b7651e',
    'experiments/dflash_transformers_20260912/upstream/dflash/benchmark.py': 'd19d3c1688768e13783150ce23178fcf2ed4c94d9ad7960e96f50c99d8a9d48f',
    # canonical evaluator of every Table 3/4 cross-model cell + its metrics
    'experiments/paper_expansion_20260919/evaluate.py': 'ddc05c57591967afa4ae5e38a8746997a2e0c4305cdf4bf59464b717630c5c0f',
    'experiments/paper_expansion_20260919/aggregate.py': '69a00fc2aaf4d68d6380ff3fbe83119a98a6637b23cb116a7d1a4c7784bd156b',
    # T1 Table 3/4 prompt cohorts (= eval_sha of the paper's T1 contracts), dev files (O1), canonical warmup
    'experiments/dflash_phase2_20260913/data/workloads/qwen/math_confirmation.json': '5200dc46580c75ac1730e25b97c8b27c38507345f33b63b9dbdb04bf1be84c10',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/gsm_confirmation.json': '1169e676cade2269cf5b95c5ad691c0fedae86b9727ab6654f10e69d585c6390',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/code_confirmation.json': '33c32784926b0dbb9fde8e76970659c286048a5fb2034614a45bccab67353c68',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/chat_confirmation.json': '403f21f1c8d811887fd5a86cd3e8e9cf6f8cac7be1e8f7e975fa29569c1672bb',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/math_development.json': '589aa4fdc6ad61a07645733cc551d5a55409a12f28800bdd0e8f15bb97fdd57c',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/gsm_development.json': '704ba0702116ba797f5fdacb24e094894a4798d278479fad410b5d4429028739',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/code_development.json': '471068ce25ff6361ce4776df44069e66b31e1ad8e59f807665ca01251f057243',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/chat_development.json': '7672a03a9e337bbe8b6492b743621a7c970152b1422a61897fb1224814b0cda4',
    'experiments/dflash_phase2_20260913/data/workloads/qwen/warmup.json': '0ac2272b43dd89238c02a4fffc2e4837098d3cc60a14b0e517fe7fcfb9327401',
    # L1's independent FP64 export comparison (compare(), gamma(); Amendment A2 FP32 forward-error bound), imported read-only
    'rebuttal/runs/l1_lora_sweep_20261107/export_index.py': '534b3998cc78d5b76e764418ca3e5167f84121c9fe4cc68ac7a21dddcacf59cf',
}
GROUPS = {
    'solve': ['closed_form_20260924', 'cross_data.py', 'paper_expansion_20260919/common.py',
              'mse25_20260914/sampling.py', 'mse50_20260914/sampling.py', 'configs/T1.json'],
    'local': ['T1_canonical.json', 'auf32_20260912/model.py'],    # read by the local builders/verifiers only
    'fit': ['t1_sweep/train.py', 'phase2_20260913/common.py', 'phase2_20260913/data.py', 'interfaces.py', 'assets.py',
            'configs/T1.json', 'setup/manifest.json', 'sitecustomize', 'auf32_20260912/objectives.py', 'SpecForge',
            'upstream/dflash/model.py'],
    'export': ['l1_lora_sweep_20261107/export_index.py', 'interfaces.py'],
    'eval': ['paper_expansion_20260919/evaluate.py', 'paper_expansion_20260919/common.py', 'runtime.py', 'assets.py',
             'upstream/dflash', 'workloads/', 'configs/T1.json'],
    'aggregate': ['paper_expansion_20260919/aggregate.py', 'paper_expansion_20260919/common.py'],
}
PACKAGE_CODE = ('common_l6.py', 'l6_solve.py', 'l6_fit.py', 'l6_eval.py', 'l6_export_audit.py', 'node_check.py')


# ------------------------------------------------------------------------------------------------ helpers
def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1) + '\n')
    tmp.replace(path)


def digest(value):             # = paper_expansion_20260919/common.py digest
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def p2digest(value):           # = dflash_phase2_20260913/common.py digest (file names of the S2 records)
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_pins(group=None):
    names = [k for k in PINS if group is None or any(t in k for t in GROUPS[group])]
    assert names, group
    bad = {k: (PINS[k], sha(ROOT / k) if (ROOT / k).is_file() else None) for k in names
           if not (ROOT / k).is_file() or sha(ROOT / k) != PINS[k]}
    if bad:
        raise RuntimeError(f'Reused source differs from its pin: {bad}')
    return {k: PINS[k] for k in names}


def package_hashes(names=PACKAGE_CODE):
    return {f'l6/{n}': sha(PKG / n) for n in names if (PKG / n).is_file()}


def load_original(path, name):
    """Execute an unmodified paper module from its ORIGINAL path (its __file__ and digest stay the paper's)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def policy():
    return read(PKG / 'execution_policy.json')


def guard(stage, optional=None):
    value = policy()
    for key in [stage] + ([optional] if optional else []):
        if key not in STAGES + OPTIONAL:
            raise RuntimeError(f'unknown policy key {key}')
        if value.get(key) is not True:
            raise RuntimeError(f'{key} is false in {REL}/execution_policy.json; this prepared stage is not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('L6 GPU/CPU stages require a recorded Slurm allocation')


def arm_optional(arm):
    return None if ARMS[arm]['core'] else 'o1_lr_grid_authorized'


def require_release(name, contract=None):
    path = PKG / 'validation' / name
    if not path.is_file():
        raise RuntimeError(f'Missing release receipt {path}')
    value = read(path)
    if not (value.get('passed') and value.get('manual_audit')) or (contract is not None and value.get('contract') != contract):
        raise RuntimeError(f'Missing or stale audited release: {path}')
    return value


T1O_BINDING = PKG / 'validation/t1o_s2_binding.json'     # L6's own copy of t1o's S2 release key (audit.py --stage bind)


def t1o_data_contract():
    """t1o's released S2 data key (t1o gate G1b). L6 binds every solve/fit to it through its own receipt
    validation/t1o_s2_binding.json (written at L6 gate G1 from t1o's local release); if t1o's release file is also
    present (local repo, or on the node from t1o's bundle) it must carry the same key."""
    t1o = read(T1O_S2_RELEASE) if T1O_S2_RELEASE.is_file() else None
    if t1o is not None and not (t1o.get('passed') and t1o.get('manual_audit')):
        raise RuntimeError(f'{T1O_S2_RELEASE} is not a passed, manually audited release')
    if T1O_BINDING.is_file():
        own = read(T1O_BINDING)
        if t1o is not None and own['contract'] != t1o['contract']:
            raise RuntimeError('t1o S2 release changed after L6 bound it')
        return own['contract']
    if t1o is None:
        raise RuntimeError('t1o S2 release (G1b) not available and no L6 binding receipt')
    return t1o['contract']


def solve_contract(preflight, data_key):
    """Release key of the least-squares solve: manifest contract + t1o data + pinned sources + wrapper code."""
    m = read(ROOT / (SOLVE_PF_MANIFEST if preflight else SOLVE_MANIFEST))
    return digest(dict(stage='solve_preflight' if preflight else 'solve', manifest=m['contract'], data=data_key,
                       sources=verify_pins('solve'), package=package_hashes(('common_l6.py', 'l6_solve.py'))))


def arm_contract(arm, data_key, lsq_key):
    """Fit release key: arm spec + t1o S2 data + LS-solve release (lsq arms) + pinned sources + wrapper code."""
    a = dict(ARMS[arm])
    return digest(dict(arm=a, data=data_key, lsq=lsq_key if a['interface'] == 'lsq' else None,
                       sources={k: PINS[k] for k in PINS if any(t in k for t in GROUPS['fit'])},
                       package=package_hashes(('common_l6.py', 'l6_fit.py'))))


def run_dir(arm, preflight=False):
    return PKG / ('validation_fits' if preflight else 'runs') / ARMS[arm]['cell']


def solve_dir(preflight=False):
    return PKG / 'solve' / ('preflight' if preflight else 'fits') / SOLVE_RUN


def t1o_checkpoint_rel(ref):
    """Export of a t1o reference cell (read-only; evaluated by L6 only under fallback_reference_eval_authorized)."""
    return f'{T1O_REL}/runs/{T1O_REF_CELLS[ref]}/export/overrides.safetensors'


def checkpoint_rel(arm, preflight=False):
    """Evaluation checkpoint of an L6 arm (repo-relative): LoRA arms -> full drafter export written by l6_fit.py;
    lsq_only -> the closed-form solver's own export (fc.weight override, as for every paper cross-model checkpoint)."""
    if arm == LSQ_ONLY:
        return str((solve_dir(preflight) / 'export/overrides.safetensors').relative_to(ROOT))
    return str((run_dir(arm, preflight) / 'export/model.safetensors').relative_to(ROOT))


def provenance(stage, extra=None):
    if os.environ.get('LOCAL_RANK') not in (None, '0'):
        return
    job = os.environ.get('SLURM_JOB_ID', 'nojob')
    write(PKG / 'provenance' / f'{stage}_{job}.json',
          dict(stage=stage, job_id=job, node=socket.gethostname(), time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               argv=list(sys.argv), package=package_hashes(), bundle_sha256=os.environ.get('L6_BUNDLE_SHA256'), extra=extra or {}))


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
