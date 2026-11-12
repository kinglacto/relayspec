"""L6d (README Amendment A5, 2026-11-12): constants, arms, policy gate and contracts of the gd arm (the RelaySpec
gradient-descent maps of t1o cell T1_mse25_n8192_e3_lr0.001, FROZEN, + drafter-body LoRA r128 under AUF). Identical to
L6's lsq_r128 arm except the source of the frozen maps. No torch import at module level; importing has no side effects
besides disabling bytecode writes. L6d lives in new files; its policy file is execution_policy_l6d.json.
"""
import os
import sys

sys.dont_write_bytecode = True
import common_l6 as C  # noqa: E402  (callers put the package directory on sys.path)

PKG = C.PKG
AMENDMENT = 'A5 (L6d), 2026-11-12'
POLICY = PKG / 'execution_policy_l6d.json'

# RelaySpec gradient-descent maps (t1o reference cell e10_mse25_lr1e-3 = paper cell T1_mse25_n8192_e3_lr0.001)
GD_REF = 'e10_mse25_lr1e-3'
GD_CELL = C.T1O_REF_CELLS[GD_REF]
GD_RUN = f'{C.T1O_REL}/runs/{GD_CELL}'
GD_INTERFACE = f'{GD_RUN}/interface.pt'
GD_INTERFACE_SHA256 = '13ee5d14227b33e1002fbb3e204ec230e3daf4c7c917b63d12359d0b8d4f1b91'   # node08, read 2026-11-12
GD_EXPORT = f'{GD_RUN}/export/overrides.safetensors'
GD_EXPORT_SHA256 = 'c57cea12ee070a94fc7e44524475aab9c0488155d18e51b6b7d58284bf002e47'      # = t1o fit receipt export_sha256
GD_RECEIPT = f'{C.T1O_REL}/validation/fit_e10_mse25_lr1e-3_receipt.json'
GD_REFOLD_MIN = 0.99                                                                      # t1o audit_fit rule
GD_BINDING = dict(source='t1o ' + GD_REF, cell=GD_CELL, interface=GD_INTERFACE, interface_sha256=GD_INTERFACE_SHA256,
                  export=GD_EXPORT, export_sha256=GD_EXPORT_SHA256, receipt=GD_RECEIPT,
                  recipe='Eq. 5 (per-stream + fused), first 8,192 T1 NuminaMath trajectories, LR 1e-3, 3,072 updates')
INIT_TEXT = 'RelaySpec gradient-descent maps (t1o T1_mse25_n8192_e3_lr0.001 interface.pt maps), frozen'

INTERFACES = ('gd',)


def cell_id(interface, lr):
    return f'T1_l6d_{interface}_body_r128_n{C.N_TRAIN}_a{C.ANCHORS}_e{C.EPOCHS}_lr{float(lr)!r}'


ARMS = {
    'gd_r128_lr1e-4': dict(interface='gd', lr=1e-4),
    'gd_r128_lr1e-3': dict(interface='gd', lr=1e-3),
}
for _k, _v in ARMS.items():
    _v.update(arm=_k, cell=cell_id(_v['interface'], _v['lr']), map_trainable=False, maps=dict(GD_BINDING),
              loss='auf', anchors=C.ANCHORS, epochs=C.EPOCHS, examples=C.N_TRAIN, lora=dict(C.LORA), trainer='t1_sweep',
              template='T1_fivew_auf_n4096_a32', trainable_parameters=C.BODY_PARAMS)
PREFLIGHT_ARMS = ('gd_r128_lr1e-4',)
LRS = (1e-4, 1e-3)


def arm_of(interface, lr):
    return next(k for k, v in ARMS.items() if v['interface'] == interface and v['lr'] == lr)


STAGES = ('l6d_fit_preflight_authorized', 'l6d_eval_preflight_authorized', 'l6d_fit_authorized',
          'l6d_eval_dev_authorized', 'l6d_eval_authorized')

CODE = ('l6d_eval.py', 'common_l6d.py')                     # recorded in every L6d evaluation contract
PACKAGE_CODE = ('common_l6d.py', 'l6d_fit.py', 'l6d_eval.py', 'l6d_export_audit.py')
SELECTION = PKG / 'data/l6d_lr_selection.json'
TEMPLATES = PKG / 'validation/l6d_eval_templates.json'


def policy():
    return C.read(POLICY)


def guard(stage):
    if stage not in STAGES:
        raise RuntimeError(f'unknown L6d policy key {stage}')
    if policy().get(stage) is not True:
        raise RuntimeError(f'{stage} is false in {C.REL}/execution_policy_l6d.json; this L6d stage is not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('L6d GPU/CPU stages require a recorded Slurm allocation')


def package_hashes():
    return C.package_hashes(PACKAGE_CODE)


def verify_gd_files():
    """SHA-256 of the t1o map source (interface.pt) and of its receipted export; the receipt, if present, must agree."""
    got = {GD_INTERFACE: C.sha(C.ROOT / GD_INTERFACE), GD_EXPORT: C.sha(C.ROOT / GD_EXPORT)}
    want = {GD_INTERFACE: GD_INTERFACE_SHA256, GD_EXPORT: GD_EXPORT_SHA256}
    if got != want:
        raise RuntimeError(f'RelaySpec map source differs from its pins: {got}')
    if (C.ROOT / GD_RECEIPT).is_file():
        r = C.read(C.ROOT / GD_RECEIPT)
        if not (r.get('passed') and r.get('manual_audit') and r.get('export_sha256') == GD_EXPORT_SHA256):
            raise RuntimeError(f'{GD_RECEIPT} does not release export {GD_EXPORT_SHA256}')
    return got


def arm_contract(arm, data_key):
    """Fit release key: arm spec (incl. the map binding) + t1o S2 data + pinned loop sources + wrapper code (L6's
    common_l6.py/l6_fit.py, which l6d_fit.py imports, and the two L6d files)."""
    return C.digest(dict(arm=dict(ARMS[arm]), data=data_key,
                         sources={k: C.PINS[k] for k in C.PINS if any(t in k for t in C.GROUPS['fit'])},
                         package=C.package_hashes(('common_l6.py', 'l6_fit.py', 'common_l6d.py', 'l6d_fit.py'))))


def run_dir(arm, preflight=False):
    return PKG / ('validation_fits' if preflight else 'runs') / ARMS[arm]['cell']


def checkpoint_rel(arm, preflight=False):
    return str((run_dir(arm, preflight) / 'export/model.safetensors').relative_to(C.ROOT))


def rebuttal_block(arm):
    a = ARMS[arm]
    return dict(package=C.REL, amendment=AMENDMENT, arm=arm, study='L6d', interface=a['interface'],
                interface_trainable=False, interface_init=INIT_TEXT, lsq=None, gd=dict(GD_BINDING), body_lora=dict(C.LORA),
                body_lora_dtype='float32', objective='AUF (pinned auf32 objectives.py)')


def source_entries():
    return {f'l6/{n}': C.sha(PKG / n) for n in CODE}
