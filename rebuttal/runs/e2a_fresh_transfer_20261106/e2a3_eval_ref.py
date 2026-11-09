#!/usr/bin/env python3
"""E2a Amendment A2: canonical native session reference.

Imports the UNCHANGED e2a_eval.py (which installs its fresh-cohort resolve_case, execution_guard and source_hashes on
the unchanged canonical evaluator) and rebinds only canonical.HERE -> <package>/rep/p<r>, so an already measured
native contract (pass r of 2026-11-06/07) can be re-measured in the same Slurm job as the new mapped passes. The
contract (and key) is identical to the original native pass r; the release is a byte-identical copy staged in
rep/p<r>/validation by audit_3pass.py --stage release. Diagnostic only (not in x native).

Usage: e2a3_eval_ref.py --root rep/p<r> <e2a_eval.py arguments, incl. --cohort>
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import e2a_eval  # noqa: E402

canonical = e2a_eval.canonical


def _pop(flag):
    i = sys.argv.index(flag); v = sys.argv[i + 1]; del sys.argv[i:i + 2]
    return v


if __name__ == '__main__':
    root = PKG / _pop('--root')
    assert root.is_dir() and root.parent.name == 'rep', root
    cohort = _pop('--cohort')
    if cohort not in e2a_eval.TASK_OF:
        raise SystemExit(f'unknown cohort {cohort}')
    if '--method' not in sys.argv or sys.argv[sys.argv.index('--method') + 1] != 'native':
        raise SystemExit('session reference runs are native only')
    e2a_eval.COHORT = cohort
    canonical.HERE = root
    print('E2A3 REF root', root.relative_to(PKG), flush=True)
    canonical.main()
