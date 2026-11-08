"""E7 package constants and helpers (no torch import at module level).

Single source of truth for the pre-registered design (README section 2). Changing this file after any E7 output exists
violates the pre-registration; later changes go to a dated README amendment.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REL = 'rebuttal/runs/e7_source_choice_20261107'
NODE_ROOT = '/tmp/yashas.kotre/spec_decode'
EXPANSION = ROOT / 'experiments/paper_expansion_20260919'          # canonical cross-model pipeline (collect/capture/fit/eval)
T2T4 = ROOT / 'experiments/dflash_matched_domain_t2_t4_20260923'   # canonical T4 collection + alignment memo
PHASE2 = ROOT / 'experiments/dflash_phase2_20260913'               # pair configs, interfaces, T4 bridge, Llama workloads
P2R = ROOT / 'experiments/dflash_phase2_remaining_20260915'        # the paper's T3 pipeline (reference only) + prompts.json

PY = '/home/yashas.kotre/.venv/bin/python'
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/e7_code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs_e7'
LOCK = f'{NODE_ROOT}/.rebuttal-extract.lock'

# ---- pre-registered design (README 2) ----
PAIRS = ['T3', 'T5']             # T3 = Llama-3.2-3B <- Llama-3.1-8B DFlash (paper); T5 = Llama-3.2-3B <- Qwen3-4B DFlash (new)
BRIDGE = ('T4', 'T5')            # pairs that use the paper's T4 tokenizer bridge (alignment + cross_generate)
GEN_PAIR = 'T3'                  # label of the shared target-rollout collection (target-only; identical for both pairs)
DOMAIN = 'math'
COUNT = 16384
PROMPTS_SHA = '042af5b36a9a5b62a31e14b299e56707ce9be05394c34701916571b661ac7862'
LLAMA_DATE = '11 Sep 2026'       # rendering of the paper's T3 generator (rollout_vllm/runner_t3.py)
SUBSET = 'e7_20261107'           # fit_cross run id = <pair>_subset<SUBSET>_fivew
TASKS = ('math', 'gsm', 'code', 'chat')
PROXY_STEPS = (256, 512)         # resume.pt snapshots taken by snapshot_watch.py (fit_cross saves every 128 updates)
PROXY_STEP = 512                 # primary proxy: context error of the step-512 maps (8.3% of the 6,144 updates)
LOSS_WINDOW = tuple(range(420, 511, 10))   # secondary proxy: mean logged objective at these steps (10 logs before 512)
PROBE = 256                      # probe: first 256 manifest records NOT presented in updates 1..512 (seed-42 epoch-0 order)
TIE = 0.03                       # |TPS_T3/TPS_T5 - 1| <= 3% -> tie for that workload (O2: two more passes)
STEPS = 6144

PINS = {   # node-side reused files (unchanged), verified by every job
    'experiments/paper_expansion_20260919/collect_missing.py': 'b4284de45e9d9b37778ec49e3438e5c64103fa9e3995805fe70f26e2e71127d5',
    'experiments/paper_expansion_20260919/fit_cross.py': '14d87939e4aef9e366de0a17d60fa1f4a4f1a836e44780fb7205c481b4671881',
    'experiments/paper_expansion_20260919/cross_data.py': 'bbf190941848e8ac7ed75ce3548947750925681077ea5148d2ccdfdf9d412148',
    'experiments/paper_expansion_20260919/evaluate.py': 'ddc05c57591967afa4ae5e38a8746997a2e0c4305cdf4bf59464b717630c5c0f',
    'experiments/paper_expansion_20260919/common.py': '65187d9d9a3777ed43e17f92b115c3e461e0a79e1781f205b3a58ccdf42aca20',
    'experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py': '597ef943172c558a61bd9e7b69aebe630f18108fb6d1171cb36652cef5d281d7',
    'experiments/dflash_matched_domain_t2_t4_20260923/t4_alignment_cache.py': 'b00f1760191c279eeb17e1ae3e7277e80ca02dd79d400eb57bd77adeb2c8ce3c',
    'experiments/dflash_matched_domain_t2_t4_20260923/build_t4_alignment_cache.py': '4bfffd117152d546bfc97428683e2991a4a20ab9a2581bd8fab9b1bc2c0cebfa',
    'experiments/dflash_phase2_20260913/configs/T3.json': '2e719bff36beb59e2469e1269bb15bff5d0c1a0097c2d9382ea8a9678343cb4a',
    'experiments/dflash_phase2_20260913/configs/T4.json': 'b590bea58a9a282e4c3584918c7f6d26537d50a82eaa2acd3c4e03f48ee84509',
    'experiments/dflash_phase2_20260913/interfaces.py': '92a297ad646f2e9ab76d17032229787ae2a6970c66b2a01b67ac841f29d54e4e',
    'experiments/dflash_phase2_20260913/common.py': '1f9e3d858df9aca82e170d87bf0d44b867d6d359d6fb63c8c0cf3dce7b56f719',
    'experiments/dflash_phase2_20260913/runtime.py': 'e2b769be77ec424d8ab6fd0302420193c54e91168b7a973247e05aca8acef4f4',
    'experiments/dflash_phase2_20260913/assets.py': '6693d0aaccf826ac1aade1d33aaba469e7f28d41dadcb9b6effcc5d6649f56a5',
    'experiments/dflash_phase2_20260913/t4/generation.py': '1d636fa9b0d992c3c10e57e56d2c683cb4266e439263b9c311d47653e911b366',
    'experiments/dflash_phase2_20260913/t4/upstream/experiments/handoff_transfer/cross/alignment.py': '284bd83b35bc192645111e6eabe3aeb6ef2ee5debf26fe297d973f36e80d0941',
    'experiments/dflash_phase2_20260913/t4/upstream/experiments/handoff_transfer/cross/bridge.py': '890d3bfb75237ac0b7f9224d7a5e719d07864fc17b9278f76807cc6ccca76331',
    'experiments/dflash_mse25_20260914/sampling.py': '49f079cb1393bc498e52ef415faefc46dd29f3e778221a2c82bf897c6ff6d049',
    'experiments/dflash_mse50_20260914/sampling.py': '33bebd6328c96a94af79337b5657a51004f6fff2150538b705c3279dfa48941b',
    'experiments/dflash_transformers_20260912/upstream/dflash/model.py': 'f55b7fe0a4c0b3073e0f9cdce547cce29f4b8e2168c4d2818760007c43b7651e',
    'experiments/dflash_phase2_20260913/data/workloads/llama/math_confirmation.json': 'b78434c0b337931b66628095dbbab29d38ab1e94ec9c600158afb771a3971809',
    'experiments/dflash_phase2_20260913/data/workloads/llama/gsm_confirmation.json': 'e8ccb7904aaa78de47707b7ae81d760b06757f5f4ad2a4bfbd90098b6797a546',
    'experiments/dflash_phase2_20260913/data/workloads/llama/code_confirmation.json': '1877f44dafc4f00fd4afd3bc8e509d3496eb4a5b7e18fe002aa9d0c5828af616',
    'experiments/dflash_phase2_20260913/data/workloads/llama/chat_confirmation.json': '5fc799f7971d77594071f8b87fb834fffc1612cad0b4e7062b037e8448d5470f',
    'experiments/dflash_phase2_20260913/data/workloads/llama/warmup.json': '0aaa756484c46a4f767dfce1ac061c0a312e3be16a6c38a00c86c6d2238979d8',
}
# Staged models (model_staging/...): Llama-3.2-3B pins from configs/T3.json; the rest from node_stage expected_model_hashes.
LLAMA3B = 'model_staging/phase2_llama/llama3-target'
LLAMA3B_PINS = {
    'config.json': 'eadff796b79b82cefa0537004668d70a1dd099fd4986b91ef88398ed91b26311',
    'model-00001-of-00002.safetensors': '13cbd6d16e927a0c5bad54102514e6e18b4a47b3a6eb911e39d678d328d19f55',
    'model-00002-of-00002.safetensors': '7b770216613ac5c34d7c54bdff1fa616bc4e338a9d0b20af6303e48c295ee23c',
}
LLAMA3B_REPO, LLAMA3B_REVISION = 'unsloth/Llama-3.2-3B-Instruct', '006f5dcd1393c3add266de40994ba96225e9689d'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1) + '\n')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_pins(root=ROOT):
    bad = {p: 'missing' if not (Path(root) / p).exists() else sha(Path(root) / p) for p, w in PINS.items()
           if not (Path(root) / p).exists() or sha(Path(root) / p) != w}
    if bad:
        raise RuntimeError(f'Pinned paper files differ: {bad}')


def guard(flag):
    policy = read(HERE / 'execution_policy.json')
    if not policy.get(flag, False):
        raise RuntimeError(f'{flag} is false in {HERE.name}/execution_policy.json; stage not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('E7 stage work requires a recorded Slurm allocation')


def require_release(name, **fields):
    path = HERE / 'validation' / name
    release = read(path) if path.exists() else {}
    if not (release.get('passed') and release.get('manual_audit')):
        raise RuntimeError(f'Missing or unapproved release: {path}')
    for k, v in fields.items():
        if release.get(k) != v:
            raise RuntimeError(f'Stale release {path}: {k}={release.get(k)!r}, expected {v!r}')
    return release


def config(pair):
    """The pair config exactly as the canonical scripts read it (T3: paper file; T5: this package)."""
    return read(PHASE2 / 'configs/T3.json') if pair == 'T3' else read(HERE / 'data/configs/T5.json')


def run_id(pair):
    return f'{pair}_subset{SUBSET}_fivew'


def export_rel(pair):
    return f'{REL}/fits/{run_id(pair)}/export/overrides.safetensors'


def stem(rid):
    return digest(rid)


def node_report(rel, value):
    write(HERE / 'node_reports' / rel, value)
    return HERE / 'node_reports' / rel
