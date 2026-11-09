#!/usr/bin/env python3
"""W2D stage B: the canonical five-map MSE cross-transfer fit, UNCHANGED (experiments/paper_expansion_20260919/fit_cross.py),
exactly as E3b's e3b_fit.py: only fit_cross.HERE (outputs/releases), fit_cross.execution_guard (this package's policy) and
fit_cross.source_hashes (recorded in the fit contract) are rebound. Recipe = E3b's / every canonical T2 fit (README 2.3).

  torchrun --standalone --nproc_per_node=2 w2d_fit.py --manifest <repo-relative manifest> [--preflight]
Outputs: preflight/<run_id>/ (2 updates) or fits/<run_id>/{export/overrides.safetensors, export/export.json, interface.pt,
summary.json}; the full run requires validation/<run_id>_release.json (fit_cross's own gate).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_w2d as c  # noqa: E402

sys.path.insert(0, str(c.EXPANSION))
import fit_cross  # noqa: E402

SOURCES = [c.EXPANSION / "fit_cross.py", c.EXPANSION / "cross_data.py", c.EXPANSION / "common.py",
           HERE / "w2d_fit.py", HERE / "build_manifest_w2d.py", HERE / "w2d_collect.py",
           c.T2T4 / "run_pair_collection.py", c.EXPANSION / "collect_missing.py"]


def execution_guard(preflight: bool = False) -> None:
    c.guard("fit_preflight_authorized" if preflight else "fit_authorized")
    c.verify_pins()


def sources() -> dict[str, str]:
    return {str(path.relative_to(c.ROOT)): c.sha(path) for path in SOURCES}


fit_cross.HERE = HERE
fit_cross.execution_guard = execution_guard
fit_cross.source_hashes = sources

if __name__ == "__main__":
    fit_cross.main()
