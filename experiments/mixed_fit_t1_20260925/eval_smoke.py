#!/usr/bin/env python3
"""Stage (c), GPU part 2: bounded loadability decode of the mixed export (NOT an evaluation).

Thin wrapper: runs the UNCHANGED experiments/paper_expansion_20260919/evaluate.py
main(), rebinding only HERE (outputs land in this package's preflight_eval/),
execution_guard (this package's export_validation flag) and source_hashes (adds
this wrapper's sha256 to the contract), exactly like fresh_cohort_20260925/fresh_eval.py.
Only the canonical bounded mode is allowed: --preflight --timing-smoke (four
saved prompts capped at 1/16/32/64 new tokens) so no headline number is produced.

  eval_smoke.py --pair T1 --task math --method mapped --checkpoint <export> --preflight --timing-smoke
  eval_smoke.py --pair T1 --task math --method ar --preflight --timing-smoke
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_mixed as mx  # noqa: E402

mx.verify_pins()
sys.path.insert(0, str(mx.EXPANSION))
import evaluate as canonical  # noqa: E402  (performs `from common import *`)

_canonical_hashes = canonical.source_hashes


def execution_guard(preflight: bool = False) -> None:
    if not preflight:
        raise RuntimeError("This package only runs the bounded --preflight --timing-smoke decode")
    mx.guard("export_validation_authorized")


def source_hashes():
    return dict(_canonical_hashes(), **{f"{mx.REL}/eval_smoke.py": mx.sha(__file__),
                                        f"{mx.REL}/common_mixed.py": mx.sha(HERE / "common_mixed.py")})


canonical.HERE = HERE
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes

if __name__ == "__main__":
    if not {"--preflight", "--timing-smoke"} <= set(sys.argv):
        raise SystemExit("eval_smoke.py requires --preflight --timing-smoke")
    canonical.main()
