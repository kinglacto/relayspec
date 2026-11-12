"""A8 constants (README section 1-3). No torch import at module level."""
import hashlib
import json
import os
from pathlib import Path

NODE_ROOT = Path('/tmp/yashas.kotre/spec_decode')
NODE_PKG = NODE_ROOT / 'rebuttal/runs/a8_lowrank_truncation_20261111'   # outputs (node08 local scratch)
HOME_PKG = Path('/home/yashas.kotre/spec_decode/rebuttal/a8')           # scripts + policy + small JSON on Turing
L1_REL = 'rebuttal/runs/l1_lora_sweep_20261107'
BASE_DRAFT = 'model_staging/dflash_qwen3_4b/draft/model.safetensors'
DOMAINS = ['math', 'kicad', 'nanocoder']
ARMS = ['maps', 'direct']
RUNS = {('maps', 'math'): '4b_math_subset43_maps_full_lr1e-4',
        ('maps', 'kicad'): '4b_kicad_subset43_maps_full_lr3e-3',
        ('maps', 'nanocoder'): '4b_nanocoder_subset43_maps_full_lr1e-4',
        ('direct', 'math'): '4b_math_subset43_fusion_delta_lr1e-3',
        ('direct', 'kicad'): '4b_kicad_subset43_fusion_delta_lr3e-3',
        ('direct', 'nanocoder'): '4b_nanocoder_subset43_fusion_delta_lr3e-4'}
# audited export_sha256 (l1 validation/a3_dev_plan.json)
ORIGINAL_SHA = {'4b_math_subset43_maps_full_lr1e-4': '564c358261a3be7a6584b29fd61dc38f0f1043841ec1e45af6bdf8daabb9b556',
                '4b_kicad_subset43_maps_full_lr3e-3': '4718cbbe6afa7da074fffa530fa7322c215b238c893b59df737e027d161dd6fd',
                '4b_nanocoder_subset43_maps_full_lr1e-4': '433c59efda209b35969525f917ff82dfffe72a2d6d740b2cc0cba7f85b277ee8',
                '4b_math_subset43_fusion_delta_lr1e-3': 'ca9cc41e6c780c2dbd3009c6dabb9a653ea021f773b21e5b31c44a9484b7ad57',
                '4b_kicad_subset43_fusion_delta_lr3e-3': 'b4ec06ec80a97e93ed49a60e0147142c166e5ba52158100f2cc93a4e82dcf5a7',
                '4b_nanocoder_subset43_fusion_delta_lr3e-4': '754603d862466f9a6a0f457c91d7e11f40eb0259347487c59ad9d6b2be4168be'}
RANKS = [8, 16, 32, 64, 128, 256, 512]
EVAL_ORDER = ['native_p0', 'full', 512, 256, 128, 64, 32, 16, 8, 'native_p1']
D_OUT, D_IN = 2560, 12800
FULL_PARAMS = D_OUT * D_IN


def original_export(run):
    return NODE_ROOT / L1_REL / 'fits' / run / 'export/model.safetensors'


def truncated_export(run, k):
    return NODE_PKG / 'exports' / f'{run}_k{k}' / 'model.safetensors'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    """Write JSON; never overwrite an existing different file."""
    path = Path(path)
    text = json.dumps(value, indent=1) + '\n'
    if path.exists():
        if path.read_text() != text:
            raise SystemExit(f'{path} exists with different content; refusing to overwrite')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:   # exclusive create: fails if the file appeared meanwhile
        f.write(text)


def guard(flag):
    policy = read(HOME_PKG / 'execution_policy.json')
    if not policy.get(flag, False):
        raise SystemExit(f'{flag} is false in {HOME_PKG}/execution_policy.json')
    if not os.environ.get('SLURM_JOB_ID'):
        raise SystemExit('A8 work requires a Slurm allocation')
