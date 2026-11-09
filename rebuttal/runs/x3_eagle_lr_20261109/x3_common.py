"""X3 (UbxB W1, practical advantage of the maps): learning-rate sweep on a second drafter, Qwen3-4B EAGLE-3, for the maps
and the direct fusion update. Pre-registered in README.md. Reuses the L7 package (rebuttal/runs/l7_eagle_lora_20261107)
UNCHANGED: its EAGLE-3 features (capture/paired, E2 subset 43), the paper's EAGLE-3 trainer via l7_train.py's
substitutions, the Table 13 evaluator via l7_evaluate.py, node_check.py and audit.stats. Stdlib only at import."""
import hashlib, json, os, sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
REL = 'rebuttal/runs/x3_eagle_lr_20261109'
L7_DIR = ROOT / 'rebuttal/runs/l7_eagle_lora_20261107'
L1_DEV_REL = 'rebuttal/runs/l1_lora_sweep_20261107/data/dev'      # the 64-prompt L1 dev split = rows[0::2] of <d>_dev.json
sys.dont_write_bytecode = True
sys.path.insert(0, str(L7_DIR))
import common_l7 as C7  # noqa: E402

CODE = ('x3_common.py', 'x3_fit.py', 'x3_eval.py', 'x3_audit.py', 'x3_relay.py', 'x3_rebuild.py')
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/x3/code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs/x3'
DOMAINS = ('kicad', 'math', 'nanocoder')
LRS = {'3e-5': 3e-5, '1e-4': 1e-4, '3e-4': 3e-4, '1e-3': 1e-3, '3e-3': 3e-3}      # = the L1 / UbxB DFlash grid
KINDS = ('maps', 'direct')
ARMS = {f'{k}_lr{t}': dict(kind=k, lr=v, tag=t) for k in KINDS for t, v in LRS.items()}
GATE_ARMS = ('maps_lr1e-3', 'direct_lr1e-3')
STAGES = ('x3_gate_authorized', 'x3_fit_authorized', 'x3_eval_dev_authorized')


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
    return {f'x3/{n}': sha(PKG / n) for n in CODE if (PKG / n).is_file()}


def guard(stage):
    if stage not in STAGES or read(PKG / 'execution_policy.json').get(stage) is not True:
        raise RuntimeError(f'{stage} is false in {REL}/execution_policy.json')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('X3 GPU stages require a recorded Slurm allocation')


def fit_dir(aid):
    return PKG / 'fit' / aid


def eval_dir(aid, gatecheck=False):
    return PKG / 'eval' / (aid + ('_gatecheck' if gatecheck else ''))
