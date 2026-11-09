"""X4 (UbxB W1): learning-rate sweep of the maps and the direct fusion update on the two E9 LoRA targets (NACHA, medical;
Qwen3-4B DFlash), the same grid and dev protocol as L1. Pre-registered in README.md. Reuses the E9 package
(rebuttal/runs/e9_new_targets_20261107) UNCHANGED: its S1 features/manifests (subset 43), e9_fit's build/install (the
paper fit_lora with E9's domain handling) and e9_eval's build/install (the canonical evaluator with E9's domain choices)."""
import hashlib, json, os, sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
REL = 'rebuttal/runs/x4_e9_lr_20261109'
E9_DIR = ROOT / 'rebuttal/runs/e9_new_targets_20261107'
sys.dont_write_bytecode = True
sys.path.insert(0, str(E9_DIR))
import common_e9 as CE  # noqa: E402

CODE = ('x4_common.py', 'x4_fit.py', 'x4_eval.py', 'x4_audit.py', 'build_dev_split.py')
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/x4/code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs/x4'
DOMAINS = ('nacha', 'medical')
SUBSET = 43
LRS = {'3e-5': 3e-5, '1e-4': 1e-4, '3e-4': 3e-4, '1e-3': 1e-3, '3e-3': 3e-3}
KINDS = ('maps_full', 'fusion_delta')
ARMS = {f'{k}_lr{t}': dict(kind=k, lr=v, tag=t) for k in KINDS for t, v in LRS.items()}
STAGES = ('x4_fit_preflight_authorized', 'x4_fit_authorized', 'x4_eval_dev_authorized')
DEV = {d: f'{REL}/data/dev/4b_{d}_dev.json' for d in DOMAINS}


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
    out = {f'x4/{n}': sha(PKG / n) for n in CODE if (PKG / n).is_file()}
    out.update({f'x4/{v}': sha(ROOT / v) for v in DEV.values()})
    return out


def guard(stage):
    if stage not in STAGES or read(PKG / 'execution_policy.json').get(stage) is not True:
        raise RuntimeError(f'{stage} is false in {REL}/execution_policy.json')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('X4 GPU stages require a recorded Slurm allocation')


def run_id(aid, d):
    a = ARMS[aid]
    return f"4b_{d}_subset{SUBSET}_{a['kind']}_lr{a['tag']}"


def export_rel(aid, d):
    return f'{REL}/fits/{run_id(aid, d)}/export/model.safetensors'


def manifest_rel(d):
    return f'rebuttal/runs/e9_new_targets_20261107/s1/bind_root/manifests/4b_{d}_subset{SUBSET}.json'
