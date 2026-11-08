"""L6b (README Amendment A3, 2026-11-08, approved by the user; plan row L6b): constants, arms, pins, policy gate and
contracts of the two rectangular-identity arms. No torch import at module level; importing has no side effects besides
disabling bytecode writes.

Arms (T1 = Qwen3-8B target <- Qwen3-4B DFlash drafter; everything else identical to the L6 LoRA arms):
  rectid_r128      W_i fixed at the paper's rectangular identity [I_2560 0] and FROZEN; drafter body LoRA r128 trained (AUF)
  rectid_map_r128  the same W_i init, trained JOINTLY with the drafter body LoRA r128 (one AdamW group, the loop's own)
The initializer is the paper's own: experiments/dflash_identity_20260915/train.py identity_maps (the T1 rectangular-identity
retry, phase2_probe.md section 10), loaded unchanged from its original path and pinned by SHA-256.

Why this is a separate module: common_l6.py, l6_fit.py, l6_solve.py and l6_eval.py enter L6's audited release contracts
(fit/solve receipts hash them; every L6 evaluation contract records l6/common_l6.py and l6/l6_eval.py). They stay
byte-identical so that every existing L6 release stays valid.
"""
import importlib.util
import os
import sys

sys.dont_write_bytecode = True
import common_l6 as C  # noqa: E402  (callers put the package directory on sys.path)

PKG = C.PKG
AMENDMENT = 'A3 (L6b), 2026-11-08'

# ------------------------------------------------------------------------------------------------ paper initializer
IDENTITY_REL = 'experiments/dflash_identity_20260915/train.py'
# L6's export comparison (L1 export_index.compare/gamma) is pinned at 534b3998... in common_l6.PINS. L1's Amendment A3
# (2026-11-08) edited L1's export_index.py (main() only; compare/gamma AST-identical), so the pinned bytes now live only
# in L1's pre-edit copy audit/pre_a3/export_index.py (local and node08, from L1's bundle). L6b loads them from there.
L1_PIN_KEY = 'rebuttal/runs/l1_lora_sweep_20261107/export_index.py'
L1_COMPARE_REL = 'rebuttal/runs/l1_lora_sweep_20261107/audit/pre_a3/export_index.py'
PINS = {IDENTITY_REL: '886239a4128070eb314eb18f9b641ad85327a36b4ec256ef90816da343142adf',
        L1_COMPARE_REL: C.PINS[L1_PIN_KEY]}
PIN_GROUPS = {'fit': (IDENTITY_REL,), 'export': (IDENTITY_REL, L1_COMPARE_REL)}
INIT = 'rectangular_identity'          # the identity retry's own recipe tag (its patched template recipe.initialization)
INIT_TEXT = ('rectangular identity W_i = [I_2560 0_2560x1536], i = 1..5 (copies the first 2,560 target coordinates; '
             'experiments/dflash_identity_20260915/train.py identity_maps, unchanged)')

# ------------------------------------------------------------------------------------------------ arms
INTERFACES = ('rectid', 'rectid_map')
MAP_TRAINABLE = {'rectid': False, 'rectid_map': True}


def cell_id(interface, lr):
    return f'T1_l6b_{interface}_body_r128_n{C.N_TRAIN}_a{C.ANCHORS}_e{C.EPOCHS}_lr{float(lr)!r}'


ARMS = {
    'rectid_r128_lr1e-4': dict(interface='rectid', lr=1e-4),
    'rectid_r128_lr1e-3': dict(interface='rectid', lr=1e-3),
    'rectid_map_r128_lr1e-4': dict(interface='rectid_map', lr=1e-4),
    'rectid_map_r128_lr1e-3': dict(interface='rectid_map', lr=1e-3),
}
for _k, _v in ARMS.items():
    _t = MAP_TRAINABLE[_v['interface']]
    _v.update(arm=_k, cell=cell_id(_v['interface'], _v['lr']), map_trainable=_t, initialization=INIT, loss='auf',
              anchors=C.ANCHORS, epochs=C.EPOCHS, examples=C.N_TRAIN, lora=dict(C.LORA), trainer='t1_sweep',
              template='T1_fivew_auf_n4096_a32', optimizer='loop AdamW, one parameter group (LoRA' + (' + W' if _t else '') + ')',
              trainable_parameters=C.BODY_PARAMS + (C.INTERFACE_PARAMS if _t else 0))
PREFLIGHT_ARMS = ('rectid_r128_lr1e-4', 'rectid_map_r128_lr1e-4')     # 3-update fit preflights + bounded eval preflights
LRS = (1e-4, 1e-3)                                                    # = L6 O1 grid; selection = L6 rule (select_lr.py)


def arm_of(interface, lr):
    return next(k for k, v in ARMS.items() if v['interface'] == interface and v['lr'] == lr)


# ------------------------------------------------------------------------------------------------ policy
STAGES = ('l6b_fit_preflight_authorized', 'l6b_eval_preflight_authorized', 'l6b_fit_authorized',
          'l6b_eval_dev_authorized', 'l6b_eval_authorized')
OPTIONAL = ('l6b_native_authorized',)   # same-campaign natives (only if L6b is evaluated off node08 / lead asks)

# ------------------------------------------------------------------------------------------------ files
CODE = ('l6b_eval.py', 'common_l6b.py')                     # recorded in every L6b evaluation contract (code map)
PACKAGE_CODE = ('common_l6b.py', 'l6b_fit.py', 'l6b_eval.py', 'l6b_export_audit.py')
SELECTION = PKG / 'data/l6b_lr_selection.json'
TEMPLATES = PKG / 'validation/l6b_eval_templates.json'
L6_SELECTION = PKG / 'data/lr_selection.json'                # L6's frozen dev selection (xavier 1e-3, lsq 1e-4)


def verify_pins(group='fit'):
    names = PIN_GROUPS[group]
    bad = {k: (PINS[k], C.sha(C.ROOT / k) if (C.ROOT / k).is_file() else None) for k in names
           if not (C.ROOT / k).is_file() or C.sha(C.ROOT / k) != PINS[k]}
    if bad:
        raise RuntimeError(f'L6b reused source differs from its pin: {bad}')
    return {k: PINS[k] for k in names}


def l1_compare():
    """L1's export_index.compare() and gamma() from the bytes L6 pinned (534b3998...), i.e. exactly L6's comparison rule.
    The module puts its own folder first on sys.path to import its (pre-A3) common_l1; both are undone afterwards."""
    verify_pins('export')
    path = C.ROOT / L1_COMPARE_REL
    saved = sys.modules.pop('common_l1', None)
    spec = importlib.util.spec_from_file_location('l6b_l1_export_index_pre_a3', str(path))
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        while str(path.parent) in sys.path:
            sys.path.remove(str(path.parent))
        sys.modules.pop('common_l1', None)
        if saved is not None:
            sys.modules['common_l1'] = saved
    return module.compare, module.gamma


def identity_initializer():
    """The paper's rectangular-identity initializer, executed from its ORIGINAL file (pinned). Loading the module only
    defines functions (its main() is guarded by __name__); it puts experiments/dflash_phase2_20260913 on sys.path and
    imports torch and the paper's interfaces module, exactly as the identity retry does."""
    verify_pins()
    path = C.ROOT / IDENTITY_REL
    spec = importlib.util.spec_from_file_location('l6b_paper_identity_retry', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.identity_maps


def guard(stage, optional=None):
    value = C.policy()
    for key in [stage] + ([optional] if optional else []):
        if key not in STAGES + OPTIONAL:
            raise RuntimeError(f'unknown L6b policy key {key}')
        if value.get(key) is not True:
            raise RuntimeError(f'{key} is false in {C.REL}/execution_policy.json; this prepared L6b stage is not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('L6b GPU/CPU stages require a recorded Slurm allocation')


def package_hashes():
    return C.package_hashes(PACKAGE_CODE)


def arm_contract(arm, data_key):
    """Fit release key: arm spec + t1o S2 data + the paper initializer pin + pinned loop sources + wrapper code
    (L6's common_l6.py/l6_fit.py, which l6b_fit.py imports, and the two L6b files)."""
    return C.digest(dict(arm=dict(ARMS[arm]), data=data_key, initializer=verify_pins('fit'),
                         sources={k: C.PINS[k] for k in C.PINS if any(t in k for t in C.GROUPS['fit'])},
                         package=C.package_hashes(('common_l6.py', 'l6_fit.py', 'common_l6b.py', 'l6b_fit.py'))))


def run_dir(arm, preflight=False):
    return PKG / ('validation_fits' if preflight else 'runs') / ARMS[arm]['cell']


def checkpoint_rel(arm, preflight=False):
    """Full drafter export written by l6b_fit.py (35 LoRA-merged body weights + the folded fc of the loop)."""
    return str((run_dir(arm, preflight) / 'export/model.safetensors').relative_to(C.ROOT))


def rebuttal_block(arm):
    a = ARMS[arm]
    return dict(package=C.REL, amendment=AMENDMENT, arm=arm, study='L6b', interface=a['interface'],
                interface_trainable=a['map_trainable'], interface_init=INIT_TEXT, initializer_sha256=PINS[IDENTITY_REL],
                lsq=None, body_lora=dict(C.LORA), body_lora_dtype='float32', objective='AUF (pinned auf32 objectives.py)',
                optimizer=a['optimizer'] + '; LR, warmup/cosine schedule and clip-1 norm shared (loop unchanged)')


def source_entries():
    """Code-map entries the L6b evaluator adds to L6's (l6/l6_eval.py, l6/common_l6.py stay as recorded by L6)."""
    return {f'l6/{n}': C.sha(PKG / n) for n in CODE}
