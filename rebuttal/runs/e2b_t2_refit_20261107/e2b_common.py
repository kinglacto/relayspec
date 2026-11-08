"""E2b shared constants and helpers. Importing this module has no side effects besides disabling bytecode writes.

Every digest/sha helper here is byte-for-byte the formula used by the reused paper code
(experiments/paper_expansion_20260919/common.py: digest = sha256(json.dumps(v, sort_keys=True))).
"""
import hashlib
import importlib.util
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # never drop __pycache__ into the reused (paper) source trees

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[2]
PKG_REL = 'rebuttal/runs/e2b_t2_refit_20261107'

# Reused paper trees (never written by E2b)
T24 = ROOT / 'experiments/dflash_matched_domain_t2_t4_20260923'      # T2/T4 matched-domain package (collection, fit, eval)
BASE = ROOT / 'experiments/dflash_matched_domain_20260922'          # frozen matched-domain cohorts (selection seed 20260922)
EXPANSION = ROOT / 'experiments/paper_expansion_20260919'           # canonical evaluator / fitter / capture
OLD = ROOT / 'experiments/dflash_phase2_20260913'                   # pair configs, interfaces, runtime facade
P1 = ROOT / 'experiments/p1_code_pairing_20260925'                  # paper CodeAlpaca->LiveCodeBench cells (local records)
E2A = ROOT / 'rebuttal/runs/e2a_fresh_transfer_20261106'            # frozen fresh cohorts (copied byte-identically)

PAIR, DOMAIN = 'T2', 'codealpaca'
RUN_ID = 'T2_subsetmatched_codealpaca_20260922_fivew'               # fit_cross run id for subset_seed matched_codealpaca_20260922
MANIFEST_REL = f'{PKG_REL}/manifests/T2_matched_codealpaca.json'
CHECKPOINT_REL = f'{PKG_REL}/fits/{RUN_ID}/export/overrides.safetensors'

# Paper identities (all verified from local records by prepare_package.py; see reference/)
PAPER_COLLECTION_CONTRACT = '61575f88914df6863f2431aecb719c31e443a5f35d6bba2d21631d69841c760f'
PAPER_COLLECTION_ROOT = '/tmp/yashas.kotre/spec_decode/experiments/dflash_matched_domain_t2_t4_20260923'
PAPER_MANIFEST_DIGEST = '63d6d55988aa528a571b4515c1d773a18f71a0d57d19677a84136fb9fadd16bf'
PAPER_E3_CONTRACT = 'a8bbdc32e851db25e6ffa9b1eae91a5f85931d0e79f6ed7529e938142abe5073'
PAPER_FIT_CONTRACT = '1f46ba366e2b49cdd1bd744a0c8b56361e0b1511a6104c737ca1bf7b2e6c47e0'
PAPER_CHECKPOINT_SHA = 'b315bae2949076871298a25c801b17c9a7c238228b5148f1733aef50945d842b'
PAPER_SELECTED_POSITIONS = 1447062  # ICLR_v2/audit/sources/e3/T2_matched_codealpaca_summary.json (same 16,384 records)

# Cohorts evaluated (pre-registered, README.md)
COHORTS = {
    'codealpaca_fresh':    dict(harness='matched',   prompts='fresh',    file=f'{PKG_REL}/fresh_matched/data/frozen/codealpaca_confirmation.json'),
    'codealpaca_original': dict(harness='matched',   prompts='original', file='experiments/dflash_matched_domain_20260922/data/frozen/codealpaca_confirmation.json'),
    'code_fresh':          dict(harness='canonical', prompts='fresh',    file=f'{PKG_REL}/fresh/qwen/code_fresh.json'),
    'code_original':       dict(harness='canonical', prompts='original', file='experiments/dflash_phase2_20260913/data/workloads/qwen/code_confirmation.json'),
}
ORIGINAL_HARNESS = T24 / 'evaluate_matched.py'
ORIGINAL_HARNESS_SHA = 'b9c7e39c65db3456e2ba527e2e5008e73d21141db992cc9a95cfbc2fb4dc326f'
ORIGINAL_WARMUP_SHA = '3d59b5f10e02797cddf204720864f113b5314ea9224279cf5403ed309b61bc3e'   # codealpaca_warmup.json
CANONICAL_WARMUP_SHA = '0ac2272b43dd89238c02a4fffc2e4837098d3cc60a14b0e517fe7fcfb9327401'  # data/workloads/qwen/warmup.json
PREFLIGHT_CAPS = [1, 16, 64, 64, 64, 64, 64, 2048]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_original(path, name):
    """Execute an unmodified paper module from its ORIGINAL path (its __file__/code hash stay the paper's)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def policy():
    return read(PKG / 'execution_policy.json')


def require_policy(key):
    """E2b gate: the flag must be true in THIS package's execution_policy.json and a Slurm allocation must exist."""
    value = policy()
    if key not in value:
        raise RuntimeError(f'unknown policy key {key}')
    if value[key] is not True:
        raise RuntimeError(f'{key} is false in {PKG.name}/execution_policy.json; this prepared E2b job is not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('E2b GPU/CPU stages require a recorded Slurm allocation')


def provenance(stage, original=None, argv=None, rebinds=None):
    """Per-job receipt: wrapper + original module hashes, argv, node, job (written only after the gate passed)."""
    job = os.environ.get('SLURM_JOB_ID', 'nojob')
    rank = os.environ.get('LOCAL_RANK')
    if rank not in (None, '0'):
        return
    caller = Path(sys.argv[0]).resolve()
    value = dict(stage=stage, job_id=job, node=socket.gethostname(), time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                 wrapper=str(caller.relative_to(ROOT)) if caller.is_relative_to(ROOT) else str(caller),
                 wrapper_sha256=sha(caller), common_sha256=sha(PKG / 'e2b_common.py'),
                 original=str(Path(original).relative_to(ROOT)) if original else None,
                 original_sha256=sha(original) if original else None,
                 argv=list(argv if argv is not None else sys.argv), rebinds=rebinds or [],
                 bundle_sha256=os.environ.get('E2B_BUNDLE_SHA256'), supplement_sha256=os.environ.get('E2B_SUPPLEMENT_SHA256'))
    write(PKG / 'provenance' / f'{stage}_{job}.json', value)


NODE_ROOT = '/tmp/yashas.kotre/spec_decode'
QUALIFICATION = ('Same-domain 16,384-example control using the released T1 cohort; '
                 'fixed heldout confirmation IDs are disjoint from fitting IDs. ')  # build_fit_manifest.py, non-T4-chat branch


def frozen_train_rows():
    return read(BASE / 'data/frozen/codealpaca_train.json')['rows']


def manifest_for(collection_folder, rows=None, key=PAPER_COLLECTION_CONTRACT):
    """The manifest build_fit_manifest.py writes for T2/CodeAlpaca, for a given collection folder (string)."""
    rows = frozen_train_rows() if rows is None else rows
    items = []
    for row in rows:
        stem = digest(row['id'])
        items.append({'id': row['id'], 'target_path': f'{collection_folder}/features/{stem}_target.pt',
                      'source_path': f'{collection_folder}/features/{stem}_source.pt', 'fraction': 0.25,
                      'segment': 'prompt_response'})
    return {'pair': 'T2', 'cohort': 'matched_codealpaca_20260922', 'fraction': 0.25,
            'subset_seed': 'matched_codealpaca_20260922', 'items': items, 'preflight_only': False,
            'collection_contract': key, 'qualification': QUALIFICATION}


def paper_manifest(rows=None):
    return manifest_for(f'{PAPER_COLLECTION_ROOT}/pair_collection/T2/codealpaca/{PAPER_COLLECTION_CONTRACT}', rows)


def rebase_to_paper(manifest):
    """Replace the output root of every feature path (everything before /pair_collection/) by the paper's root."""
    out = json.loads(json.dumps(manifest))
    for item in out['items']:
        for field in ('target_path', 'source_path'):
            head, sep, tail = item[field].partition('/pair_collection/')
            if not sep:
                raise RuntimeError(f'unexpected feature path {item[field]}')
            item[field] = f'{PAPER_COLLECTION_ROOT}/pair_collection/{tail}'
    return out


def paper_fit_sources():
    """fit_matched.sources() of the paper (relative paths -> sha256 of the ORIGINAL files)."""
    paths = [EXPANSION / 'fit_cross.py', EXPANSION / 'cross_data.py', EXPANSION / 'common.py',
             T24 / 'fit_matched.py', T24 / 'build_fit_manifest.py', T24 / 'run_pair_collection.py']
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def fit_contract(manifest):
    """fit_cross.py: digest(dict(manifest, config, sources, interface_sha))."""
    return digest(dict(manifest=manifest, config=read(OLD / 'configs/T2.json'), sources=paper_fit_sources(),
                       interface_sha=sha(OLD / 'interfaces.py')))


def flat(d, prefix=''):
    out = {}
    for k, v in d.items():
        key = f'{prefix}{k}'
        if isinstance(v, dict) and k not in ('artifact_sha256', 'artifacts'):
            out.update(flat(v, key + '.'))
        else:
            out[key] = v
    return out


def field_diff(new, ref):
    a, b = flat(new), flat(ref)
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
