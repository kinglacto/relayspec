#!/usr/bin/env python3
"""L1 evaluation wrapper: runs the UNCHANGED canonical evaluator experiments/paper_expansion_20260919/evaluate.py
(the code that produced every Table 21 / Table 2 4B cell) via its own main(). Same pattern as
rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval.py.

  python rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split {test,dev} --domain {math,kicad,nanocoder} \
      --method {mapped,native} [--checkpoint .../fits/<run>/export/model.safetensors] --temperature 0 \
      --timing-pass P [--workers 2 --worker 0 (dev only, required)] [--preflight]

Rebound module-level names only:
  resolve_case    -> canonical 4B case; for --split dev the 'eval' file is data/dev/<d>_dev.json and the case gains
                     'l1_split': 'dev' (target, adapter, tokenizer, draft, warmup unchanged). --split test: unchanged.
  HERE            -> this package (evaluations/, preflight_eval/, validation/eval_<key>_release.json)
  execution_guard -> this package's execution_policy.json (eval_preflight / eval_dev / eval_test) + Slurm check
  source_hashes   -> canonical hashes plus this wrapper and the three dev files
Dev evaluation is the 64-prompt dev split = rows[0::2] of the 128-row dev file (evaluate.py --workers 2 --worker 0);
the odd rows are a sealed reserve and are never evaluated (hence no bounded --preflight on the dev file: the
evaluator's preflight samples the whole file by length; the dev contract is derived from the audited test preflight). Cap 2,048, greedy, BF16 SDPA, seed 0: the evaluator's own.

Amendment A3 (2026-11-08, README): optional --campaign a3 (popped before the canonical main, like --split). It adds
case['l1_campaign'] = 'a3' (so every A3 contract key is new, even for a re-measured existing export) and selects the
a3_eval_* policy flags. Without --campaign the case and guard are exactly as before.
Amendment A5 (2026-11-09, README): --campaign a5 is accepted the same way (case['l1_campaign'] = 'a5', guard flag
a5_eval_test_authorized); the a3 path and the no-campaign path are unchanged.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'experiments/paper_expansion_20260919'))
import evaluate as canonical  # noqa: E402
from common import read, sha  # noqa: E402

PKG_REL = 'rebuttal/runs/l1_lora_sweep_20261107'
DOMAINS = ['math', 'kicad', 'nanocoder']


def _pop_split():
    if '--split' not in sys.argv:
        raise SystemExit('--split {test,dev} is required')
    i = sys.argv.index('--split'); split = sys.argv[i + 1]; del sys.argv[i:i + 2]
    if split not in ('test', 'dev'):
        raise SystemExit(f'unknown split {split}')
    workers = sys.argv[sys.argv.index('--workers') + 1] if '--workers' in sys.argv else '1'
    worker = sys.argv[sys.argv.index('--worker') + 1] if '--worker' in sys.argv else '0'
    if split == 'dev' and (workers, worker) != ('2', '0'):
        raise SystemExit('dev split = rows[0::2]: use --workers 2 --worker 0')
    if split == 'dev' and '--preflight' in sys.argv:
        # the evaluator's bounded preflight picks 8 rows of the whole 128-row file by length and would touch sealed
        # reserve rows; the dev contract is instead derived from the audited test preflight (audit_evals.py)
        raise SystemExit('no bounded preflight on the dev file')
    if split == 'test' and workers != '1':
        raise SystemExit('test split uses all 128 Table-2 prompts in one worker')
    return split


def _pop_campaign(argv=None):
    argv = sys.argv if argv is None else argv
    if '--campaign' not in argv:
        return None
    i = argv.index('--campaign'); campaign = argv[i + 1]; del argv[i:i + 2]
    if campaign not in ('a3', 'a5'):   # Amendment A5 (2026-11-09, README): 'a5' = same-GPU re-measurement campaign
        raise SystemExit(f'unknown campaign {campaign}')
    return campaign


SPLIT = _pop_split() if __name__ == '__main__' else None
CAMPAIGN = _pop_campaign() if __name__ == '__main__' else None
_canonical_case = canonical.resolve_case
_canonical_hashes = canonical.source_hashes


def dev_file(domain):
    return f'{PKG_REL}/data/dev/{domain}_dev.json'


def resolve_case(a):
    if a.pair or a.size != '4b' or a.domain not in DOMAINS:
        raise RuntimeError('L1 evaluates the three Qwen3-4B LoRA targets only')
    if a.temperature != 0:
        raise RuntimeError('L1 is greedy (temperature 0)')
    case = _canonical_case(a)
    if SPLIT == 'dev':
        case['eval'] = dev_file(a.domain)
        case['l1_split'] = 'dev'
    if CAMPAIGN:
        case['l1_campaign'] = CAMPAIGN
    return case


def execution_guard(preflight=False):
    policy = read(HERE / 'execution_policy.json')
    key = 'eval_preflight_authorized' if preflight else f'eval_{SPLIT}_authorized'
    if CAMPAIGN:
        key = f'{CAMPAIGN}_{key}'
    if not policy.get(key, False):
        raise RuntimeError(f'{key} is false in {HERE.name}/execution_policy.json; not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU work requires a recorded Slurm allocation.')


def source_hashes():
    extra = {'l1/l1_eval.py': sha(__file__)}
    for d in DOMAINS:
        extra[f'l1/data/dev/{d}_dev.json'] = sha(HERE / f'data/dev/{d}_dev.json')
    return dict(_canonical_hashes(), **extra)


canonical.resolve_case = resolve_case
canonical.HERE = HERE
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes

if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
    import pinned
    pinned.verify('eval')
    canonical.main()
