#!/usr/bin/env python3
"""Thin wrapper: run the UNCHANGED canonical evaluator on the fresh T1 cohort.

experiments/paper_expansion_20260919/evaluate.py is imported and its main() is executed as is.
Only four module-level names are rebound before main() runs:
  resolve_case     -> the canonical T1 case with 'eval' swapped to the fresh cohort file
                      (target, drafts, layers, tokenizer and warmup file are unchanged)
  HERE             -> this folder, so outputs/releases live here, never in paper_expansion
                      (preflight_eval/<key>/part0.json, evaluations/<key>/part0.json,
                       validation/eval_<key>_release.json)
  execution_guard  -> reads this folder's execution_policy.json (+ Slurm allocation check)
  source_hashes    -> canonical hashes plus the sha256 of this wrapper (recorded in contract)
Generation, seeds, warmup, timer boundary, cap (2048), BF16 SDPA, source E/H facade for the
mapped arm and the pass-in-contract rule are therefore identical to the canonical rows.
Usage is the canonical CLI restricted to --pair T1 --task {math,chat}.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPANSION = ROOT / 'experiments/paper_expansion_20260919'
sys.path.insert(0, str(EXPANSION))
import evaluate as canonical  # noqa: E402  (performs `from common import *`)
from common import read, sha  # noqa: E402

COHORT = read(HERE / 'cohort_selection.json')  # {"math": "<repo-relative file>", "chat": "<...>"}
_canonical_case = canonical.resolve_case
_canonical_hashes = canonical.source_hashes


def resolve_case(a):
    if a.pair != 'T1' or a.task not in ('math', 'chat'):
        raise RuntimeError('fresh cohort exists only for T1 math/chat')
    case = _canonical_case(a)
    case['eval'] = COHORT[a.task]
    return case


def execution_guard(preflight=False):
    policy = read(HERE / 'execution_policy.json')
    key = 'evaluation_preflight_authorized' if preflight else 'evaluation_authorized'
    if not policy.get(key, False):
        raise RuntimeError(f'{key} is false in {HERE.name}/execution_policy.json; not released')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU work requires a recorded Slurm allocation.')


def source_hashes():
    return dict(_canonical_hashes(), **{'fresh_cohort_20260925/fresh_eval.py': sha(__file__),
                                        'fresh_cohort_20260925/cohort_selection.json': sha(HERE / 'cohort_selection.json')})


canonical.resolve_case = resolve_case
canonical.HERE = HERE
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes

if __name__ == '__main__':
    canonical.main()
