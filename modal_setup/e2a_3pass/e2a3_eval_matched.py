#!/usr/bin/env python3
"""E2a 3-pass Modal campaign: same-dataset CodeAlpaca cells on the ORIGINAL matched-domain harnesses.

Runs the UNCHANGED E2a wrapper rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval_matched.py main() (which loads the
unmodified harness from its original path, rebinds HERE/BASE/checkpoint/guard exactly as on Turing and calls the
harness main()). Before that, this file changes ONLY:
  common.require_release -> e2a3_gate.release_gate (the harness binds require_release from the already-imported
                            experiments/paper_expansion_20260919/common module; contract diffed against the Turing
                            E2a contract of the same run tag)
  e2a_eval_matched.policy_guard -> e2a3_gate.allocation_guard() (SLURM_JOB_ID == modal-<task id>), then E2a's own
                            policy_guard (execution_policy.json flags + Slurm-id presence)
Outputs land where the E2a wrapper puts them (rebuttal/runs/e2a_fresh_transfer_20261106/matched/evaluations/...);
the container driver moves them to $E2A3_OUT after each run.
Arguments are E2a make_jobs.py's matched() arguments (incl. --harness), unchanged.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'experiments/paper_expansion_20260919'))
sys.path.insert(0, str(ROOT / 'rebuttal/runs/e2a_fresh_transfer_20261106'))
import common  # noqa: E402  (the module the harnesses import require_release from)
import e2a3_gate  # noqa: E402
import e2a_eval_matched  # noqa: E402

_e2a_policy_guard = e2a_eval_matched.policy_guard


def policy_guard(preflight):
    e2a3_gate.allocation_guard()
    if preflight:
        raise RuntimeError('Modal gate: full runs only')
    _e2a_policy_guard(preflight)


def require_release(path, base_key):
    f = sys._getframe(1).f_locals  # harness main()'s locals (read only)
    e2a3_gate.release_gate(f['contract'], f['key'], allowed_top=('validated_parent_contract',),
                           actual_pass=f['args'].timing_pass)


if __name__ == '__main__':
    common.require_release = require_release
    e2a_eval_matched.policy_guard = policy_guard
    e2a_eval_matched.main()
