#!/usr/bin/env python3
"""E2a wrapper: run the UNCHANGED canonical evaluator (experiments/paper_expansion_20260919/evaluate.py)
on the fresh cohorts. Same pattern as experiments/fresh_cohort_20260925/fresh_eval.py.

Rebound module-level names only:
  resolve_case    -> canonical case for --pair/--task with 'eval' swapped to
                     data/{qwen|llama}/<cohort>_fresh.json (target, drafts, layers, tokenizer, warmup unchanged)
  HERE            -> this folder (outputs: preflight_eval/, evaluations/, validation/eval_<key>_release.json)
  execution_guard -> this folder's execution_policy.json plus a Slurm allocation check
  source_hashes   -> canonical hashes plus this wrapper and the cohort files
Extra CLI flag (consumed here, not passed on): --cohort {math,gsm,code}.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'experiments/paper_expansion_20260919'))
import evaluate as canonical  # noqa: E402
from common import read, sha  # noqa: E402

# Only cohorts whose paper cells were produced by the canonical evaluator (NuminaMath->MATH/GSM8K,
# CodeAlpaca->LiveCodeBench as in experiments/p1_code_pairing_20260925). Chat and CodeAlpaca same-dataset
# cells use the original matched-domain harnesses through e2a_eval_matched.py.
TASK_OF = {'math': 'math', 'gsm': 'gsm', 'code': 'code'}
FAMILY = {'T1': 'qwen', 'T2': 'qwen', 'T4': 'llama'}


def _pop_cohort():
    if '--cohort' not in sys.argv:
        raise SystemExit('--cohort is required')
    i = sys.argv.index('--cohort')
    cohort = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    if cohort not in TASK_OF:
        raise SystemExit(f'unknown cohort {cohort}')
    return cohort


COHORT = _pop_cohort() if __name__ == '__main__' else None
_canonical_case = canonical.resolve_case
_canonical_hashes = canonical.source_hashes


def cohort_file(pair, cohort):
    return f'rebuttal/runs/e2a_fresh_transfer_20261106/data/{FAMILY[pair]}/{cohort}_fresh.json'


def resolve_case(a):
    if a.pair not in FAMILY:
        raise RuntimeError('E2a covers cross-model pairs only')
    if TASK_OF[COHORT] != a.task:
        raise RuntimeError(f'cohort {COHORT} must be run with --task {TASK_OF[COHORT]}')
    case = _canonical_case(a)
    case['eval'] = cohort_file(a.pair, COHORT)
    case['fresh_cohort'] = COHORT
    return case


def execution_guard(preflight=False):
    policy = read(HERE / 'execution_policy.json')
    key = 'evaluation_preflight_authorized' if preflight else 'evaluation_authorized'
    if not policy.get(key, False):
        raise RuntimeError(f'{key} is false in {HERE.name}/execution_policy.json; not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU work requires a recorded Slurm allocation.')


def source_hashes():
    extra = {'e2a/e2a_eval.py': sha(__file__)}
    for p in sorted((HERE / 'data').rglob('*_fresh.json')):
        extra['e2a/' + str(p.relative_to(HERE))] = sha(p)
    return dict(_canonical_hashes(), **extra)


canonical.resolve_case = resolve_case
canonical.HERE = HERE
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes

if __name__ == '__main__':
    canonical.main()
