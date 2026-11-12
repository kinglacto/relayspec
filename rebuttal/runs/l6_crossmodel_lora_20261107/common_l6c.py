"""L6c (README Amendment A4, 2026-11-11): constants, arms, policy gate and contracts of the xavier_map arm
(the paper's seed-42 Xavier maps trained JOINTLY with the drafter-body LoRA r128 under AUF). Identical to L6b's
rectid_map arm except the map init (no initializer rebind: interfaces.initial_maps, the paper's own). No torch import
at module level; importing has no side effects besides disabling bytecode writes.

L6c lives in new files so that every L6/L6b file and release stays byte-identical. Its own policy file is
execution_policy_l6c.json.
"""
import os
import sys

sys.dont_write_bytecode = True
import common_l6 as C  # noqa: E402  (callers put the package directory on sys.path)

PKG = C.PKG
AMENDMENT = 'A4 (L6c), 2026-11-11'
POLICY = PKG / 'execution_policy_l6c.json'
INIT_TEXT = 'paper Xavier-uniform maps, seed 42 (interfaces.initial_maps, unchanged; built on the GPU by Interface)'

INTERFACES = ('xavier_map',)


def cell_id(interface, lr):
    return f'T1_l6c_{interface}_body_r128_n{C.N_TRAIN}_a{C.ANCHORS}_e{C.EPOCHS}_lr{float(lr)!r}'


ARMS = {
    'xavier_map_r128_lr1e-4': dict(interface='xavier_map', lr=1e-4),
    'xavier_map_r128_lr1e-3': dict(interface='xavier_map', lr=1e-3),
}
for _k, _v in ARMS.items():
    _v.update(arm=_k, cell=cell_id(_v['interface'], _v['lr']), map_trainable=True, initialization='paper_xavier_seed42',
              loss='auf', anchors=C.ANCHORS, epochs=C.EPOCHS, examples=C.N_TRAIN, lora=dict(C.LORA), trainer='t1_sweep',
              template='T1_fivew_auf_n4096_a32', optimizer='loop AdamW, one parameter group (LoRA + W)',
              trainable_parameters=C.BODY_PARAMS + C.INTERFACE_PARAMS)
PREFLIGHT_ARMS = ('xavier_map_r128_lr1e-4',)
LRS = (1e-4, 1e-3)

# reference interface.pt files whose 'initial' must equal this arm's (same GPU Xavier init; node08 paths)
INIT_REFERENCES = {
    'l6:xavier_r128_lr1e-3': 'rebuttal/runs/l6_crossmodel_lora_20261107/runs/T1_l6_xavier_body_r128_n8192_a32_e3_lr0.001/interface.pt',
    't1o:e10_auf_lr1e-3': 'rebuttal/runs/t1_objectives_20261107/runs/T1_sweep_auf_n8192_a32_e3_lr0.001/interface.pt',
}


def arm_of(interface, lr):
    return next(k for k, v in ARMS.items() if v['interface'] == interface and v['lr'] == lr)


STAGES = ('l6c_fit_preflight_authorized', 'l6c_eval_preflight_authorized', 'l6c_fit_authorized',
          'l6c_eval_dev_authorized', 'l6c_eval_authorized')

CODE = ('l6c_eval.py', 'common_l6c.py')                     # recorded in every L6c evaluation contract
PACKAGE_CODE = ('common_l6c.py', 'l6c_fit.py', 'l6c_eval.py', 'l6c_export_audit.py')
SELECTION = PKG / 'data/l6c_lr_selection.json'
TEMPLATES = PKG / 'validation/l6c_eval_templates.json'


def policy():
    return C.read(POLICY)


def guard(stage):
    if stage not in STAGES:
        raise RuntimeError(f'unknown L6c policy key {stage}')
    if policy().get(stage) is not True:
        raise RuntimeError(f'{stage} is false in {C.REL}/execution_policy_l6c.json; this L6c stage is not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('L6c GPU/CPU stages require a recorded Slurm allocation')


def package_hashes():
    return C.package_hashes(PACKAGE_CODE)


def arm_contract(arm, data_key):
    """Fit release key: arm spec + t1o S2 data + pinned loop sources + wrapper code (L6's common_l6.py/l6_fit.py, which
    l6c_fit.py imports, and the two L6c files)."""
    return C.digest(dict(arm=dict(ARMS[arm]), data=data_key,
                         sources={k: C.PINS[k] for k in C.PINS if any(t in k for t in C.GROUPS['fit'])},
                         package=C.package_hashes(('common_l6.py', 'l6_fit.py', 'common_l6c.py', 'l6c_fit.py'))))


def run_dir(arm, preflight=False):
    return PKG / ('validation_fits' if preflight else 'runs') / ARMS[arm]['cell']


def checkpoint_rel(arm, preflight=False):
    return str((run_dir(arm, preflight) / 'export/model.safetensors').relative_to(C.ROOT))


def rebuttal_block(arm):
    a = ARMS[arm]
    return dict(package=C.REL, amendment=AMENDMENT, arm=arm, study='L6c', interface=a['interface'],
                interface_trainable=True, interface_init=INIT_TEXT, lsq=None, body_lora=dict(C.LORA),
                body_lora_dtype='float32', objective='AUF (pinned auf32 objectives.py)',
                optimizer=a['optimizer'] + '; LR, warmup/cosine schedule and clip-1 norm shared (loop unchanged)')


def source_entries():
    return {f'l6/{n}': C.sha(PKG / n) for n in CODE}
