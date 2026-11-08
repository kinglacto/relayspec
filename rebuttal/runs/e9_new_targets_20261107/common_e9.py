"""E9/L8 package constants and small helpers (no torch import at module level).

Single source of truth for the pre-registered design (README section 2). Changing this file after any output exists
violates the pre-registration; later changes go in a dated README amendment.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # never leave .pyc files in the historical experiment directories

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
PKG_REL = 'rebuttal/runs/e9_new_targets_20261107'
X = ROOT / 'experiments/paper_expansion_20260919'          # canonical E2 code (collect_missing, fit_lora, evaluate, ...)
NODE_ROOT = '/tmp/yashas.kotre/spec_decode'
PAIR = 'model_staging/dflash_qwen3_4b'

# ---- pre-registered targets (select_targets.py; data/selection/candidates.json) --------------------------------------
TARGETS = {
    'nacha': dict(
        repo='paawandesai/qwen3-4b-nacha-writer', revision='c8cb97379818f7d2d7eaa3cb25a66b2124657f97', rank=33, downloads=64,
        licence='apache-2.0', base_declared='Qwen/Qwen3-4B', r=32, alpha=64,
        dataset='paawandesai/nacha-ach-writer', dataset_revision='d2c8dcab206d5151c70c346564b27c795f814963', dataset_licence='mit',
        subset=None, eval_from='heldout',
        domain='payments file generation (NACHA ACH fixed-width bank files from a plain-language payment spec)',
        files={'adapter_config.json': '5458e1a31bedbefe3e241195bccd93468df48563b0bd810598d61a48aabe0fd4',
               'adapter_model.safetensors': '5678784945e5ec1c37d3b9ca38f5ef1165153caa75514838f0c20f5ead978600'}),
    'medical': dict(
        repo='KingLLM/medical-finetuned', revision='11864ae4f7f27998220d6c0a5b05388496d7414f', rank=353, downloads=8,
        licence='apache-2.0', base_declared='unsloth/qwen3-4b-unsloth-bnb-4bit', r=16, alpha=32,
        dataset='Malikeh1375/medical-question-answering-datasets', dataset_revision='29833779cb5921f474d9f469aa85c115277bf489',
        dataset_licence='mit', subset='chatdoctor_healthcaremagic', eval_from='pool',
        domain='medical consultation QA (patient question -> doctor answer)',
        files={'adapter_config.json': '653113eae5c3244751eafa375b7a9618aadb7faba00c8c06ad3711a8b34ba523',
               'adapter_model.safetensors': '3a479caaec2ce12cabf2cb65ae95623325854dc8b262af9a4af1d3238f2113c2'}),
}
DOMAINS = list(TARGETS)
SCOPE = {d: f'4b_{d}' for d in DOMAINS}
ADAPTER = {d: f'model_staging/e9_new_targets_20261107/{d}' for d in DOMAINS}   # node path relative to the spec_decode root
EVAL = {d: f'{PKG_REL}/data/eval/4b_{d}_eval.json' for d in DOMAINS}
WARMUP = {d: f'{PKG_REL}/data/eval/4b_{d}_warmup.json' for d in DOMAINS}
EVAL_SEED = 20261107          # Random(EVAL_SEED).sample(sorted(candidates, key=question_key), 128)
EVAL_N = 128
SUBSETS = [43, 44]            # prepare_prompt_pools.store_scope seeds (paper)
FIT_EXAMPLES = 4096

# ---- arms (README 2.4) -------------------------------------------------------------------------------------------------
PAPER_LR = 1e-4               # the paper's literal in fit_lora.py; no LR transformation in this package
PRIMARY_KINDS = ['maps_full', 'body_r128']            # E9 (maps_full) and L8 (body_r128), paper kinds
OPTIONAL_KINDS = ['fusion_delta', 'mapsfull_body_r128']   # O2, only if optional_arms_authorized before any full output
JOINT = 'mapsfull_body_r128'
BODY_PER_RANK = 286_720
KIND_PARAMS = {'maps_full': 32_768_000, 'fusion_delta': 32_768_000, 'body_r128': 128 * BODY_PER_RANK,
               JOINT: 32_768_000 + 128 * BODY_PER_RANK}
# Timing passes = the paper's / L1's placement convention: maps_full 3 per checkpoint, other arms 1, native 3.
TEST_PASSES = {'maps_full': [0, 1, 2], 'body_r128': [0], 'fusion_delta': [0], JOINT: [0]}
NATIVE_PASSES = [0, 1, 2]
O1_BODY_PASSES = [1, 2]       # optional O1: two extra body_r128 passes (plan ground rule 4), decided before test outputs

# ---- headroom (README 2.6) ---------------------------------------------------------------------------------------------
# H_tau: base-target native evaluations (no adapter) of the released drafter on each target's 128 evaluation prompts.
HEADROOM_TARGETS = {   # name -> evaluate.py arguments (size/domain) of the LoRA target whose prompts are used
    '4b_math': ('4b', 'math'), '4b_kicad': ('4b', 'kicad'), '4b_nanocoder': ('4b', 'nanocoder'),
    '8b_math': ('8b', 'math'), '8b_codealpaca': ('8b', 'codealpaca'),
    '4b_nacha': ('4b', 'nacha'), '4b_medical': ('4b', 'medical'),
}


def run_id(domain, subset, kind):
    """Fit directory name = the canonical size_identity() (fit_lora.py: size + '_' + identity(domain, seed, kind))."""
    return f'4b_{domain}_subset{subset}_{kind}'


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


def policy():
    return read(PKG / 'execution_policy.json')


def guard(key, slurm=True):
    """Package execution policy (+ Slurm allocation check); every node entry point calls this."""
    if not policy().get(key, False):
        raise RuntimeError(f'{key} is false in {PKG.name}/execution_policy.json; not released')
    if slurm and not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('node stage work requires a recorded Slurm allocation')


def require_release(name, contract):
    """Package-local audited release (written only by the audit_*.py scripts after the manual review)."""
    path = PKG / 'validation' / name
    release = read(path) if path.exists() else {}
    if not (release.get('passed') and release.get('manual_audit') and release.get('contract') == contract):
        raise RuntimeError(f'Missing or stale audited release: {path}')


def e9_case(d):
    """The evaluation/collection case of a new target: the canonical 4B case layout (evaluate.resolve_case) with only
    adapter, eval and warmup rebound. Tokenizer = the base target's (as for the paper's math and KiCad targets)."""
    assert d in TARGETS, d
    return dict(target=PAIR + '/target', draft=PAIR + '/draft', adapter=ADAPTER[d], tokenizer=PAIR + '/target',
                eval=EVAL[d], warmup=WARMUP[d])
