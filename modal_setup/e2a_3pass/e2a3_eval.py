#!/usr/bin/env python3
"""E2a 3-pass Modal campaign: canonical-evaluator cells (CodeAlpaca->LiveCodeBench, NuminaMath->MATH/GSM8K).

Imports the UNCHANGED E2a wrapper rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval.py, which imports the UNCHANGED
canonical evaluator experiments/paper_expansion_20260919/evaluate.py and installs E2a's bindings (fresh-cohort
resolve_case, E2a execution_guard, E2a source_hashes). canonical.main() then runs as is. On top, this file rebinds ONLY:
  HERE             -> $E2A3_OUT (container-local output dir; evaluations/<key>/part0.json)
  execution_guard  -> e2a3_gate.allocation_guard() (SLURM_JOB_ID == modal-<task id>), then E2a's own execution_guard
  require_release  -> e2a3_gate.release_gate (contract diffed against the Turing E2a contract of the same run tag)
  source_hashes    -> E2a's source_hashes plus this file's sha256 (key 'modal_setup/e2a_3pass/e2a3_eval.py')
Arguments are E2a make_jobs.py's canonical() arguments (incl. --cohort), unchanged.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'rebuttal/runs/e2a_fresh_transfer_20261106'))
import e2a3_gate  # noqa: E402
import e2a_eval  # noqa: E402

canonical = e2a_eval.canonical
WRAPPER_KEY = 'modal_setup/e2a_3pass/e2a3_eval.py'


def execution_guard(preflight=False):
    e2a3_gate.allocation_guard()
    if preflight:
        raise RuntimeError('Modal gate: full runs only')
    e2a_eval.execution_guard(preflight=False)


def require_release(path, key):
    contract = sys._getframe(1).f_locals['contract']  # canonical main()'s contract (read only)
    e2a3_gate.release_gate(contract, key, extra_code_key=WRAPPER_KEY)


def source_hashes():
    return dict(e2a_eval.source_hashes(), **{WRAPPER_KEY: e2a3_gate.sha(__file__)})


if __name__ == '__main__':
    import os
    canonical.HERE = Path(os.environ['E2A3_OUT'])
    canonical.execution_guard = execution_guard
    canonical.require_release = require_release
    canonical.source_hashes = source_hashes
    i = sys.argv.index('--cohort')
    e2a_eval.COHORT = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    if e2a_eval.COHORT not in e2a_eval.TASK_OF:
        raise SystemExit(f'unknown cohort {e2a_eval.COHORT}')
    canonical.main()
