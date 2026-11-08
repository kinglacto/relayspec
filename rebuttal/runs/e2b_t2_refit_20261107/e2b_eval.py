#!/usr/bin/env python3
"""E2b wrapper for the LiveCodeBench cells: the UNCHANGED canonical evaluator
experiments/paper_expansion_20260919/evaluate.py (sha ddc05c57...), exactly as the paper's CodeAlpaca-fit -> LiveCodeBench
cells were produced (experiments/p1_code_pairing_20260925/plan.json: --method M --temperature 0 --timing-pass R --pair T2
--task code [--checkpoint C]). Same pattern as rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval.py.

Rebound module-level names only:
  HERE            -> this package (outputs preflight_eval/, evaluations/<key>/part0.json; releases validation/eval_<key>_release.json)
  execution_guard -> this package's execution_policy.json (evaluation_preflight_authorized / evaluation_authorized) + Slurm
  resolve_case    -> --cohort code_fresh:    canonical T2/code case with 'eval' swapped to fresh/qwen/code_fresh.json
                     (byte-identical copy of the E2a frozen LiveCodeBench cohort) and 'fresh_cohort'='code' (E2a convention)
                     --cohort code_original: the canonical case, untouched (the paper's Table LiveCodeBench prompts)
  source_hashes   -> NOT rebound (canonical code hashes, as in the paper's contracts)
Extra CLI flag consumed here: --cohort {code_fresh,code_original}. --pair must be T2 and --task code.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import COHORTS, EXPANSION, PKG, provenance, require_policy  # noqa: E402

sys.path.insert(0, str(EXPANSION))
import evaluate as canonical  # noqa: E402

_canonical_case = canonical.resolve_case
COHORT = None


def resolve_case(a):
    if a.pair != 'T2' or a.task != 'code':
        raise RuntimeError('E2b canonical cells are T2 / --task code only')
    case = _canonical_case(a)
    if COHORT == 'code_fresh':
        case['eval'] = COHORTS['code_fresh']['file']
        case['fresh_cohort'] = 'code'
    elif COHORT != 'code_original':
        raise RuntimeError('cohort not selected')
    return case


def execution_guard(preflight=False):
    require_policy('evaluation_preflight_authorized' if preflight else 'evaluation_authorized')


canonical.resolve_case = resolve_case
canonical.HERE = PKG
canonical.execution_guard = execution_guard
REBINDS = ['HERE -> package', 'execution_guard -> package policy', 'resolve_case -> eval swapped for code_fresh only']


def main():
    global COHORT
    if '--cohort' not in sys.argv:
        raise SystemExit('--cohort is required')
    i = sys.argv.index('--cohort')
    COHORT = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    if COHORT not in ('code_fresh', 'code_original'):
        raise SystemExit('--cohort must be code_fresh or code_original')
    preflight = '--preflight' in sys.argv
    execution_guard(preflight)
    method = sys.argv[sys.argv.index('--method') + 1] if '--method' in sys.argv else '?'
    rpass = sys.argv[sys.argv.index('--timing-pass') + 1] if '--timing-pass' in sys.argv else '0'
    provenance(f"eval_canonical_{COHORT}_{method}_{'pf' if preflight else 'p' + rpass}",
               EXPANSION / 'evaluate.py', [str(EXPANSION / 'evaluate.py')] + sys.argv[1:], REBINDS + [f'cohort={COHORT}'])
    canonical.main()


if __name__ == '__main__':
    main()
