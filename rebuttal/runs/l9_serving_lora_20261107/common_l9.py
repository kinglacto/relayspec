"""L9 package constants and helpers (no torch/vLLM import at module level).

Single source of truth for the pre-registered design (README section 2). Changing this file after any L9 output exists
violates the pre-registration; later changes go to a dated README amendment.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
REL = 'rebuttal/runs/l9_serving_lora_20261107'
NODE_ROOT = '/tmp/yashas.kotre/spec_decode'

PEAK = ROOT / 'experiments/dflash_peak_deployment_20260912'        # the paper's Figure 4 serving harness
PILOT = ROOT / 'experiments/dflash_lora_pilot_20260906'            # inherited worker/runtime modules (imported by PEAK)
BODY_MIX = ROOT / 'experiments/dflash_body_mixture_20260911'       # validated rank-16 Punica body-LoRA runtime (Sep 11)
FIVEW = ROOT / 'experiments/dflash_fivew_deployment_20260912'      # prepared (never launched) rank-128 variant
L1 = ROOT / 'rebuttal/runs/l1_lora_sweep_20261107'
L1_REL = 'rebuttal/runs/l1_lora_sweep_20261107'

# Python: the paper's serving jobs used the opsd venv (run.sh); the rebuttal venv has the same pinned versions per the
# brief. Which one is used is fixed by the Pending Turing check P-L9-3 BEFORE G2 and recorded in validation/python.json.
PY_PAPER = '/home/yashas.kotre/opsd/.venv/bin/python'
PY_REBUTTAL = '/home/yashas.kotre/.venv/bin/python'
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/l9_code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs_l9'
LOCK = f'{NODE_ROOT}/.rebuttal-extract.lock'

DOMAINS = ['math', 'kicad', 'nanocoder']            # target LoRA ids 1/2/3 in the paper's server.py ADAPTERS
CLIENTS = [1, 4, 8, 16, 32]
MAX_NUM_SEQS = 32                                    # paper client sweep: server capacity 32 for every cell
REQUESTS = 384                                       # 128 per target; caps 2,048 / 8,192 / 2,048
SPEC_TOKENS = 15                                     # DFlash proposals per block -> 16 query tokens per request

# Arms (README 2.1). 'mode' is the paper's SD_BATCH_MODE label understood by benchmark.py/batch_worker.py.
ARMS = {
    'native': dict(mode='native', clients=[4, 8, 16, 32], desc='unadapted drafter (paper control); c1 = paper record'),
    'mapped': dict(mode='mapped', clients=CLIENTS, desc='per-request RelaySpec maps, merged per target (paper Figure 4 arm)'),
    'body': dict(mode='body', clients=CLIENTS, rank=128, desc='per-request drafter LoRA r128 (Punica, all adapters resident)'),
}
OPTIONAL_ARMS = {   # O1, decided before any L9 full output exists
    'body_r16': dict(mode='body', clients=CLIENTS, rank=16, desc='per-request drafter LoRA r16 (cheapest L1 rank)'),
}
EQUIV_MODES = ['pooled']   # paper server.py mode that serves ONE exported drafter for every request (merged weights)

L1_KIND = {'mapped': 'maps_full', 'body': 'body_r128', 'body_r16': 'body_r16'}
L1_SUBSET = 44                                       # L1 final fits (README L1 section 2.3), selected LR per (kind, target)
LORA_SCALE = 2.0                                     # alpha = 2r for every L1 body rank (paper body_r128: alpha 256)

# Decision thresholds fixed now (README 2.4)
TIE = 0.03            # aggregate-TPS ratios within +-3% are reported as parity
EQUIV_TOL = 0.03      # |tau(body Punica) - tau(merged export)| / tau(merged) at the KiCad c1 gate
MIX_TOL = 0.03        # |tau(c32 gate) - tau(c1 gate)| / tau(c1 gate), same 8 gate requests, per arm
NATIVE_DRIFT = 0.05   # native c4..c32 vs paper record; > 5% median drift triggers O2 (native c1 re-measure)

# Paper serving harness files (sha256). The paper's client sweep ran these (benchmark.py: see BENCHMARK_ARCHIVED).
PAPER_FILES = {
    'experiments/dflash_peak_deployment_20260912/server.py': 'bd49db3252e555e340822a318957c9bc7e1688872b13f13b94ed3ea99051b245',
    'experiments/dflash_peak_deployment_20260912/benchmark.py': 'b6abcd64b481884f04a12334f68d2c77a2ee3c9726f94f3175c28037881b03a3',
    'experiments/dflash_peak_deployment_20260912/batch_runtime.py': '824c72c25ac6e93cf45e0490527489ab8a4f7704c4ebca6c3f90875c7c85cc9f',
    'experiments/dflash_peak_deployment_20260912/batch_worker.py': 'a5d205e34f2cd51cfbb3ac98479d728dc811c63429a70702f2bbcb4ca18dcaca',
    'experiments/dflash_peak_deployment_20260912/fusion_kernel.py': '3469ffb9235152912b942c44e6f1e7b589ace5b01296761ae7e157e6caa9e2d9',
    'experiments/dflash_peak_deployment_20260912/counters.py': 'e20ca891b4aff930ba76a19e011643831c6004fc181d29b45421772845ce3413',
    'experiments/dflash_peak_deployment_20260912/contract.py': '0c4faf7ebb4595ef4341898eb66d6ad04b00fceaa3c3c794c88b18333ca63a4b',
    'experiments/dflash_peak_deployment_20260912/router.py': '90b8ffdc030b23110ad80dbfce18dd12e39b87dcf3f26fd6cebf65b510212999',
    'experiments/dflash_peak_deployment_20260912/snapshot_runtime.py': '0db3a3df0e372ead94926cbffc79fe10e2382618f32dc4699d0d53e6c12892f3',
    'experiments/dflash_peak_deployment_20260912/report.py': 'cbbdf98c97afbbde833111a0cbcc4c35833d9d340d158ba48ce45765a81dd4fa',
    'experiments/dflash_peak_deployment_20260912/setup/runtime/sitecustomize.py': 'f0c610b26dd2dd7a46b7cd75ee47890883046d61aefafe56583c88f50564975c',
    'experiments/dflash_lora_pilot_20260906/lora_draft_sharing.py': '8cc86f1538e5b0a9e4fcb176440b4ebe090fc295fa5f5bdd8af41e61629c27ce',
    'experiments/dflash_lora_pilot_20260906/safe_benchmark_worker.py': 'cfd9aa73665da61016c9e871b0049d21ccfd9790f01abb1dc96a36e4247fe2ea',
    'experiments/dflash_lora_pilot_20260906/math_metrics.py': '60617582c850c4c5c2598bc312b3d812a45a291a14309411d0b8f36bb22c8d39',
    'experiments/dflash_lora_pilot_20260906/verifier_audit.py': '0a7451fa5c92e02883620512ecc45b02fa574b3dff3ddb42dc48c7b5952b6e66',
}
# The client-sweep benchmark as archived at launch (setup/clients_code.tar.gz member). The repo file above adds two
# statements that are inert unless SD_WARMUP_ALL_PREFILLS=1 (AR c1 only) or SD_STOP_ON_COLD=1; test_cpu.py T2 proves it.
BENCHMARK_ARCHIVED = '31eb8333e1931bcd8687ddbffcc443dd4221caa29e6aa0a7526182c9081f8163'
# Reference (not executed): the Punica body-LoRA runtimes l9_body_runtime.py is derived from.
DERIVED_FROM = {
    'experiments/dflash_body_mixture_20260911/body_runtime.py': '0b10f1aecdc74f7165ef6a1206ab13617c2724e378552e4265eeb5ac50d5f745',
    'experiments/dflash_fivew_deployment_20260912/body_runtime.py': 'b978290a49d04e7f4871b1146e321b67d7bb6a7134a4cbc5d1639ae4e5f5778b',
    'experiments/dflash_fivew_deployment_20260912/prepare_banks.py': None,   # filled by stage_reference.py
}
# vLLM 0.28.0 sources (installed snapshot of the paper's serving jobs = GitHub tag v0.28.0, verified 2026-11-07).
VLLM_SOURCES = {
    'lora/request.py': 'b90138a585a7eec65c2e9339bd8a070593b5bb523755ac410eab32fa34695c84',
    'lora/punica_wrapper/punica_gpu.py': '7ddedad89b6721751012af6f72bd85d0f8e2f6e9b288fc1909b08a732c360919',
    'v1/worker/lora_model_runner_mixin.py': 'bf601219dd812a3bb8d3020fe264328611e617f87d4ab8b5605d330a578d3e1d',
    'model_executor/models/qwen3_dflash.py': '4bfb4dbf5687c7f2fe3fc599951bc958375d974c199ef12b4d9e73ae00c66d95',
    'v1/spec_decode/llm_base_proposer.py': '5f8ec3139413bac8a5694c2c8a535e29b665e5496f0abc70eea5628bf4b68164',
    'v1/spec_decode/dflash.py': 'bfade48ec7c8e945d78741feaf66bb26d497ba454d4635c296656dada5b0eb8a',
    'v1/worker/gpu_model_runner.py': '7f2890eefca1efe25565bf1c7e5906a87948ae922610a7aaac620b28b46f26aa',
}
VERSIONS = {'vllm': '0.28.0+cu129', 'torch': '2.13.0+cu129', 'transformers': '5.16.1'}

# Paper setup inputs copied byte-identically into data/paper_setup (read by server.py/benchmark.py through R).
SETUP_FILES = {
    'requests_oracle_trial0.json': '02512ba06492374394ce734ae0f404153501a4e2dc36d27d8c78dd7cee01674c',
    'systems.json': 'de366d66ac29771d08231a92bbf04c93c86f237fab3982aae0a37cc89505590d',
    'router/router.npz': '22e3f2d1f663d6ec842c7ff0c0fdb320569442dfd4208d2b65e084f510d48218',
    'router/vocabulary.json': '8c9d0127d27fac9e538e0fd16cd1fe9af826ec2dd099b108a1dbc3c99034852d',
}
RESULT_FILES = {   # read by the paper's report.py (router accuracy / fit columns)
    'workload.json': None, 'router.json': '8ad08be62a3c785166c273833925efb5944ec940aaaaefb8bf43cafcbc1da445',
}

# Staged models used by server.py (ROOT-relative, unchanged paths).
TARGET = 'model_staging/dflash_qwen3_4b/target'
DRAFT = 'model_staging/dflash_qwen3_4b/draft'
ADAPTERS = ['model_staging/qwen3_4b_math_lora_20260906/math_grpo', 'experiments/dflash_kicad_mechanism_20260908/adapter',
            'experiments/dflash_nanocoder_20260909/adapter']


# Amendments A1/A2 (2026-11-08, README section 11). A1: body runtime fix (graph capture + compile-cache isolation) and
# the merged-export/graph oracle. G3b gate cells re-run after A1 write a new trial folder; the failed 2026-11-07 cells
# stay in runs/l9_main/ as evidence. A2: the G3 tau comparisons (mixing, negative control, equivalence) are evaluated
# per request on the output tokens both cells generated identically (per-request engine-step records, gate cells only).
REVISION = {('main', 'gate'): 'a1'}
MIN_MATCHED_DRAFTS = 100      # A2: fewer matched decode steps on either side -> inconclusive (fail)


def trial(bankset, tag, profile='paper'):
    rev = REVISION.get((bankset, tag))
    return f'l9_{bankset}' + (f'_{rev}' if rev else '') + ('' if profile == 'paper' else '_f2')


def ids_digest(ids):
    """sha256 of an output token-id sequence (A2 per-request records <-> benchmark rows)."""
    return hashlib.sha256(','.join(str(int(t)) for t in ids).encode()).hexdigest()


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


def all_arms(optional=False):
    return dict(ARMS, **(OPTIONAL_ARMS if optional else {}))


def verify_pins(root=ROOT):
    bad = {p: (sha(Path(root) / p) if (Path(root) / p).exists() else 'missing') for p, want in PAPER_FILES.items()
           if not (Path(root) / p).exists() or sha(Path(root) / p) != want}
    if bad:
        raise RuntimeError(f'Pinned paper serving files differ: {bad}')


def guard(flag):
    policy = read(PKG / 'execution_policy.json')
    if not policy.get(flag, False):
        raise RuntimeError(f'{flag} is false in {PKG.name}/execution_policy.json; stage not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('L9 stage work requires a recorded Slurm allocation')


def require_release(name, **fields):
    path = PKG / 'validation' / name
    release = read(path) if path.exists() else {}
    if not (release.get('passed') and release.get('manual_audit')):
        raise RuntimeError(f'Missing or unapproved release: {path}')
    for k, v in fields.items():
        if release.get(k) != v:
            raise RuntimeError(f'Stale release {path}: {k}={release.get(k)!r}, expected {v!r}')
    return release


def bankset_dir(bankset):
    assert bankset in ('dry', 'main')
    return PKG / 'banks' / bankset


def cell_dir(trial, arm, tag, clients, requests='full384'):
    name = f'{arm}_{tag}_c{clients}' + ('' if requests == 'full384' else f'_{requests}')
    return PKG / 'runs' / trial / name
