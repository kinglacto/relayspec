#!/usr/bin/env python3
"""E3 stage B: the canonical five-map MSE cross-transfer fit, UNCHANGED, with package-local outputs and gates.

Thin wrapper around experiments/paper_expansion_20260919/fit_cross.py exactly like
dflash_matched_domain_t2_t4_20260923/fit_matched.py and mixed_fit_t1_20260925/fit_mixed.py: only fit_cross.HERE
(output/release location), fit_cross.execution_guard (this package's policy) and fit_cross.source_hashes (recorded
in the fit contract) are rebound. Recipe = every canonical T4 fit: five independent seeded Xavier 2560x4096 maps
before the frozen Qwen3-4B DFlash fusion, normalized per-stream feature MSE + fused-context MSE on the fixed 25%
prompt/response positions, 3 epochs = 6,144 updates, AdamW LR 1e-3, 5% warmup + cosine, weight decay 0, clip 1,
global batch 8 = 2 GPUs x 2 microbatches x 2 accumulation, seed 42, final checkpoint.

  torchrun --standalone --nproc_per_node=2 e3_fit.py --manifest <repo-relative manifest> [--preflight]
Outputs: preflight/T4_subsetmixed_20261107_fivew/ (2 updates) or fits/T4_subsetmixed_20261107_fivew/
         {export/overrides.safetensors, export/export.json, interface.pt, summary.json}.
The full run requires validation/T4_subsetmixed_20261107_fivew_release.json (fit_cross's own gate).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

e3.verify_pins()
sys.path.insert(0, str(e3.EXPANSION))
import fit_cross  # noqa: E402


def execution_guard(preflight: bool = False) -> None:
    e3.guard("fit_preflight_authorized" if preflight else "fit_authorized")


def sources() -> dict[str, str]:
    paths = [e3.EXPANSION / "fit_cross.py", e3.EXPANSION / "cross_data.py", e3.EXPANSION / "common.py",
             HERE / "e3_fit.py", HERE / "build_manifest.py", HERE / "common_e3.py", HERE / "e3_collect.py",
             e3.T2T4 / "run_pair_collection.py", e3.EXPANSION / "collect_missing.py"]
    return {str(path.relative_to(e3.ROOT)): e3.sha(path) for path in paths}


fit_cross.HERE = HERE
fit_cross.execution_guard = execution_guard
fit_cross.source_hashes = sources

if __name__ == "__main__":
    fit_cross.main()
