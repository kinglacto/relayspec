#!/usr/bin/env python3
"""Canonical five-map MSE fitter with extension-local artifacts and gates."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CANONICAL = ROOT / "experiments/paper_expansion_20260919"
sys.path.insert(0, str(CANONICAL))
import fit_cross  # noqa: E402


def sha(path: Path) -> str:
    import hashlib
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def execution_guard(preflight: bool = False) -> None:
    policy = json.loads((HERE / "execution_policy.json").read_text())
    key = "fit_preflight_authorized" if preflight else "fit_authorized"
    if not policy.get(key, False):
        raise RuntimeError(f"{key} is false")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Fitting requires a recorded Slurm allocation")


def sources() -> dict[str, str]:
    paths = [CANONICAL / "fit_cross.py", CANONICAL / "cross_data.py", CANONICAL / "common.py", HERE / "fit_matched.py", HERE / "build_manifests.py", HERE / "run_seed_extension.py"]
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


fit_cross.HERE = HERE
fit_cross.execution_guard = execution_guard
fit_cross.source_hashes = sources

if __name__ == "__main__":
    fit_cross.main()
