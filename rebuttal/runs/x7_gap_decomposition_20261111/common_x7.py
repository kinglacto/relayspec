"""X7 constants, policy gate and small helpers (no torch at import)."""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
REL = 'rebuttal/runs/x7_gap_decomposition_20261111'
NODE_ROOT = '/tmp/yashas.kotre/spec_decode'
PY = '/home/yashas.kotre/.venv/bin/python'
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/x7/code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs/x7'
T1O = ROOT / 'rebuttal/runs/t1_objectives_20261107'
L1 = ROOT / 'rebuttal/runs/l1_lora_sweep_20261107'
UPSTREAM = ROOT / 'experiments/dflash_transformers_20260912/upstream'
PHASE2 = ROOT / 'experiments/dflash_phase2_20260913'

M8 = 'model_staging/dflash_qwen3_8b/target'
M4 = 'model_staging/dflash_qwen3_4b/target'
D4 = 'model_staging/dflash_qwen3_4b/draft'
LAYERS = [1, 9, 17, 25, 33]           # T1 target_layers = native_layers = the Qwen3-4B drafter's own target_layer_ids
ADAPTERS = {'math': 'model_staging/qwen3_4b_math_lora_20260906/math_grpo',
            'kicad': 'experiments/dflash_kicad_mechanism_20260908/adapter',
            'nanocoder': 'experiments/dflash_nanocoder_20260909/adapter'}
T1_TASKS = ('math', 'gsm', 'code', 'chat')
LORA = ('math', 'kicad', 'nanocoder')
LORA_NAMES = {'math': 'GSM8K', 'kicad': 'KiCad', 'nanocoder': 'NanoCoder'}
CANONICAL = 'rebuttal/runs/t1_objectives_20261107/runs/T1_mse25_n16384_e3_lr0.001/export/overrides.safetensors'
CANONICAL_SHA = '0a910656d5ca125531873b85cf3a2fdd5f15b484a1e481f40409e0e526a8f005'
T1_AUF = 'rebuttal/runs/t1_objectives_20261107/runs/T1_sweep_auf_n8192_a32_e3/export/overrides.safetensors'   # Table 22 AUF row
MAPS_LR = {'math': '1e-4', 'kicad': '3e-3', 'nanocoder': '1e-4'}   # selection_a3.json chosen_extended maps_full


def maps_full(domain):
    return f'rebuttal/runs/l1_lora_sweep_20261107/fits/4b_{domain}_subset43_maps_full_lr{MAPS_LR[domain]}/export/model.safetensors'


# Part B
B_ARMS = {  # T1o arm -> (T1o cell, original export sha256)
    'e5_hybrid_l0.1': ('T1_e5_hybrid_l0.1_n8192_a32_e3_lr0.001', '49119c7a7256baa97d8b9cf56a58e425c8899b74054b18a2aea85afb4f1d2c39'),
    'e5_hybrid_l1': ('T1_e5_hybrid_l1_n8192_a32_e3_lr0.001', '213fff8ae152941d08753f6afdeeb00163f4858d09f9a3f7edbd3f1bbaae32be'),
    'e10_mse25_lr1e-3': ('T1_mse25_n8192_e3_lr0.001', 'c57cea12ee070a94fc7e44524475aab9c0488155d18e51b6b7d58284bf002e47'),
}
CKPTS = (0, 64, 192, 384, 768, 1152, 1536, 1920, 2304, 2688, 3072)
CKPTS_PREFLIGHT = (0, 1, 2, 3)

STAGES = ('preflight_authorized', 'gaps_authorized', 'fit_preflight_authorized', 'fit_authorized', 'ckpt_gaps_authorized')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def guard(stage):
    assert stage in STAGES, stage
    if read(PKG / 'execution_policy.json').get(stage) is not True:
        raise RuntimeError(f'{stage} is false in {REL}/execution_policy.json')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('X7 GPU stages require a Slurm allocation')


def run_dir(arm, preflight=False):
    return PKG / ('validation_fits' if preflight else 'runs') / B_ARMS[arm][0]
