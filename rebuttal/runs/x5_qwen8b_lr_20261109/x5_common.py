"""X5 (UbxB W1): learning-rate sweep of the maps and the direct fusion update on the paper's two Qwen3-8B LoRA targets
(math/GSM8K: sumitdotml/lora-and-friends; CodeAlpaca: lovepon/Qwen3-8B-code_alpaca-lora), drafter
z-lab/Qwen3-8B-DFlash-b16 @9b41424b. Pre-registered in README.md (written before any X5 output).

Every reused paper source is pinned below and checked (verify()) before it runs. No torch import at module level."""
import hashlib, json, os, sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
REL = 'rebuttal/runs/x5_qwen8b_lr_20261109'
X = ROOT / 'experiments/paper_expansion_20260919'          # canonical E2 code: collect_missing, bind_selected, fit_lora, evaluate
Q8 = ROOT / 'experiments/dflash_qwen8b_20260913'            # the paper's 8B model/objective (MapProjection, FullDelta, export)
sys.dont_write_bytecode = True

CODE = ('x5_common.py', 'x5_stage.py', 'x5_s1.py', 'x5_bind.py', 'x5_fit.py', 'x5_eval.py', 'x5_audit.py',
        'build_dev_split.py', 'make_jobs.py', 'test_cpu.py')
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/x5/code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs/x5'
LOGIN_STAGE = Path('/home/yashas.kotre/spec_decode/rebuttal/x5_stage')
NODE = '/tmp/yashas.kotre/spec_decode'
DOMAINS = ('math', 'codealpaca')
SCOPES = {d: f'8b_{d}' for d in DOMAINS}
SUBSET = 43
LRS = {'3e-5': 3e-5, '1e-4': 1e-4, '3e-4': 3e-4, '1e-3': 1e-3, '3e-3': 3e-3}
KINDS = ('maps_full', 'fusion_delta')
ARMS = {f'{k}_lr{t}': dict(kind=k, lr=v, tag=t) for k in KINDS for t, v in LRS.items()}
STAGES = ('x5_stage_authorized', 'x5_s1_preflight_authorized', 'x5_s1_authorized', 'x5_fit_preflight_authorized',
          'x5_fit_authorized', 'x5_eval_dev_authorized')
DEV = {d: f'{REL}/data/dev/8b_{d}_dev.json' for d in DOMAINS}
S1_DATA = PKG / 'data/s1'                                    # prompt_data (byte copies of the paper's) + X5 cache inventories
PARAMS = 83_886_080

PINNED = {
    'experiments/paper_expansion_20260919/fit_lora.py': 'ffda03718e8bf00fb877b7b8b40972d68f43b2d5acc726f1faabaf2ab74fd6a5',
    'experiments/paper_expansion_20260919/evaluate.py': 'ddc05c57591967afa4ae5e38a8746997a2e0c4305cdf4bf59464b717630c5c0f',
    'experiments/paper_expansion_20260919/common.py': '65187d9d9a3777ed43e17f92b115c3e461e0a79e1781f205b3a58ccdf42aca20',
    'experiments/paper_expansion_20260919/collect_missing.py': 'b4284de45e9d9b37778ec49e3438e5c64103fa9e3995805fe70f26e2e71127d5',
    'experiments/paper_expansion_20260919/bind_selected.py': 'fa9cbbbcda56568e842c1b89a01e727cb7d1fe554a2e18ce1f9288ad0643b280',
    'experiments/paper_expansion_20260919/aggregate.py': '69a00fc2aaf4d68d6380ff3fbe83119a98a6637b23cb116a7d1a4c7784bd156b',
    'experiments/paper_expansion_20260919/prompt_data/8b_math_subset43.json': '92e7abf85e551b10866cd801e406a0bfc507f4edf8c179788a03c3dd125556b5',
    'experiments/paper_expansion_20260919/prompt_data/8b_math_subset44.json': '85338039f97d7e6d396b7f5d45f3a19b5dd3300a473c62401478d5fed6e36a41',
    'experiments/paper_expansion_20260919/prompt_data/8b_codealpaca_subset43.json': '01881a1b337a05b08fa5d214dc3dd8982afc704ca6fbbf16b63ccc13b899c156',
    'experiments/paper_expansion_20260919/prompt_data/8b_codealpaca_subset44.json': '4cf997f5d2a0857858df49045c338186f5903796162c682956e96220c52cacca',
    'experiments/dflash_qwen8b_20260913/model.py': 'ef9ffcd35718d44c03060eb4bf35648b188a5fa8756aa39543725d7ae42f26f6',
    'experiments/dflash_qwen8b_20260913/objectives.py': '0e148eebd4b71a0c09aa0d5d9684027c1a5fc41a5fa6e5cc3a4986021d6acde6',
    'experiments/dflash_qwen8b_20260913/common.py': '5311cb8b9bf72d52eb1aef9ee780589a46f743127980524cf0479b9ffaecb383',
    'experiments/dflash_transformers_20260912/upstream/dflash/model.py': 'f55b7fe0a4c0b3073e0f9cdce547cce29f4b8e2168c4d2818760007c43b7651e',
    'experiments/dflash_ready_20260913/setup/qwen8b.json': '8236139522c5e81691204d36d2bba4e8f0019b7c1e05115ba48364ee366ba981',
    'experiments/dflash_ready_20260913/setup/qwen8b_data/math_eval.json': '1b829091ddca612b55e8898bc6f980d2b7b2cd220957e4c82a2f0a26757379f0',
    'experiments/dflash_ready_20260913/setup/qwen8b_data/math_train.json': '9d3306b7c4f906c4bd1b7ee2b9736b4a1d7fcdb6db777b2bb52284b5776bf404',
    'experiments/dflash_ready_20260913/setup/qwen8b_data/codealpaca_eval.json': '05b1d15630b7e8dbb59734b1e5bd8d0d85e945bc4c0aa7a73a5596a48d6bffc8',
    'experiments/dflash_ready_20260913/setup/qwen8b_data/codealpaca_train.json': '7b5afa4e66b52c73adcbe5bb610ba15dde5b05e32635d0520bd9217d18b5ccd5',
}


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


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def verify():
    bad = {k: sha(ROOT / k) for k in PINNED if sha(ROOT / k) != PINNED[k]}
    if bad:
        raise RuntimeError(f'pinned paper sources changed: {bad}')


def package_hashes():
    out = {f'x5/{n}': sha(PKG / n) for n in CODE if (PKG / n).is_file()}
    out.update({f'x5/{v}': sha(ROOT / v) for v in DEV.values() if (ROOT / v).is_file()})
    return out


def policy():
    return read(PKG / 'execution_policy.json')


def guard(stage, slurm=True):
    if stage not in STAGES or policy().get(stage) is not True:
        raise RuntimeError(f'{stage} is false in {REL}/execution_policy.json')
    if slurm and not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('X5 GPU stages require a recorded Slurm allocation')


def require_release(name, contract=None):
    r = read(PKG / 'validation' / name) if (PKG / 'validation' / name).is_file() else {}
    if not (r.get('passed') and r.get('manual_audit') and (contract is None or r.get('contract') == contract)):
        raise RuntimeError(f'missing or stale X5 release validation/{name}')
    return r


def run_id(aid, d):
    """= fit_lora.py size_identity: size + '_' + identity(domain, seed, kind) with identity -> + '_lr<tag>'."""
    a = ARMS[aid]
    return f"8b_{d}_subset{SUBSET}_{a['kind']}_lr{a['tag']}"


def export_rel(aid, d):
    return f'{REL}/fits/{run_id(aid, d)}/export/model.safetensors'


def manifest_rel(d):
    return f'{REL}/s1/bind_root/manifests/{SCOPES[d]}_subset{SUBSET}.json'
