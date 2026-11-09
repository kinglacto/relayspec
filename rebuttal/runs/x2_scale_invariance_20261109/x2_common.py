"""X2 (UbxB W1/Q1, Proposition 1): empirical test of scale invariance. Rescale the frozen fusion F of the Qwen3-4B DFlash
drafter by s in {8, 1/8} (powers of two: exact in bf16; the drafter itself is unchanged because fc feeds RMSNorm) and
re-train the L1 maps and direct update on the L1 data (subset 43), evaluating on the L1 dev split (acceptance length).
Reuses the L1 package (rebuttal/runs/l1_lora_sweep_20261107) and the paper trainer/evaluator UNCHANGED; README has the
pre-registration and predictions."""
import hashlib, json, os, sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
REL = 'rebuttal/runs/x2_scale_invariance_20261109'
L1_DIR = ROOT / 'rebuttal/runs/l1_lora_sweep_20261107'
sys.dont_write_bytecode = True
sys.path.insert(0, str(L1_DIR))
import common_l1 as C  # noqa: E402

CODE = ('x2_common.py', 'x2_fit.py', 'x2_eval.py', 'x2_audit.py')
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/x2/code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs/x2'
SCALES = {'s8': 8.0, 's1_8': 0.125}
BEST = {  # L1 dev-selected LRs on the pre-registered grid (selection.json)
    'maps_full': {'math': 1e-4, 'kicad': 3e-4, 'nanocoder': 1e-4},
    'fusion_delta': {'math': 1e-3, 'kicad': 1e-3, 'nanocoder': 3e-4},
}
EXTRA_LRS = {'8e-3': 8e-3, '2.4e-3': 2.4e-3, '1.25e-4': 1.25e-4, '3.75e-5': 3.75e-5}


def tag(lr):
    for k, v in list(C.ALL_LRS.items()) + list(EXTRA_LRS.items()):
        if abs(v - lr) <= 1e-12 * max(1.0, lr):
            return k
    raise KeyError(lr)


def build_arms():
    arms = {}
    for st, s in SCALES.items():
        for d in C.DOMAINS:
            arms[f'{d}_{st}_maps'] = dict(domain=d, scale=s, scale_tag=st, kind='maps_full', lr=BEST['maps_full'][d],
                                          role='maps at the s=1 best LR (prediction: = s=1)')
            arms[f'{d}_{st}_direct_same'] = dict(domain=d, scale=s, scale_tag=st, kind='fusion_delta', lr=BEST['fusion_delta'][d],
                                                 role='direct update at the s=1 best LR (prediction: = s=1 at LR/s)')
            arms[f'{d}_{st}_direct_scaled'] = dict(domain=d, scale=s, scale_tag=st, kind='fusion_delta', lr=s * BEST['fusion_delta'][d],
                                                   role='direct update at s x the s=1 best LR (prediction: = s=1 best)')
    for k, v in arms.items():
        v['arm'] = k
        v['lr_tag'] = tag(v['lr'])
    return arms


ARMS = build_arms()
STAGES = ('x2_fit_preflight_authorized', 'x2_fit_authorized', 'x2_eval_dev_authorized')


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + '.tmp'); t.write_text(json.dumps(v, indent=1, sort_keys=True) + '\n'); os.replace(t, p)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def package_hashes():
    return {f'x2/{n}': sha(PKG / n) for n in CODE if (PKG / n).is_file()}


def guard(stage):
    if stage not in STAGES or read(PKG / 'execution_policy.json').get(stage) is not True:
        raise RuntimeError(f'{stage} is false in {REL}/execution_policy.json')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('X2 GPU stages require a recorded Slurm allocation')


def run_id(arm):
    a = ARMS[arm]
    return f"4b_{a['domain']}_subset{C.SWEEP_SUBSET}_{a['kind']}_lr{a['lr_tag']}_{a['scale_tag']}"


def export_rel(arm):
    return f'{REL}/fits/{run_id(arm)}/export/model.safetensors'
