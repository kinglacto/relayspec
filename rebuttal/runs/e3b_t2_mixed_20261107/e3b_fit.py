#!/usr/bin/env python3
"""E3b stage B: the canonical five-map MSE cross-transfer fit, UNCHANGED, with package-local outputs and gates.

Thin wrapper around experiments/paper_expansion_20260919/fit_cross.py exactly like
dflash_matched_domain_t2_t4_20260923/fit_matched.py (the paper's T2 fits), mixed_fit_t1_20260925/fit_mixed.py (Table 5)
and E3's e3_fit.py: only fit_cross.HERE (output/release location), fit_cross.execution_guard (this package's policy) and
fit_cross.source_hashes (recorded in the fit contract) are rebound. Recipe = every canonical T2 fit: five independent
seeded Xavier 4096x2560 maps before the frozen Qwen3-8B DFlash fusion (configs/T2.json source_draft), normalized
per-stream feature MSE + fused-context MSE on the fixed 25% prompt/response positions, 3 epochs = 6,144 updates, AdamW
LR 1e-3, 5% warmup + cosine, weight decay 0, clip 1, global batch 8 = 2 GPUs x 2 microbatches x 2 accumulation, seed 42,
final checkpoint, one folded BF16 fc.weight 4096x12800.

  torchrun --standalone --nproc_per_node=2 e3b_fit.py --manifest <repo-relative manifest> [--preflight]
Outputs: preflight/T2_subsetmixed_20261107_fivew/ (2 updates) or fits/T2_subsetmixed_20261107_fivew/
         {export/overrides.safetensors, export/export.json, interface.pt, summary.json}.
The full run requires validation/T2_subsetmixed_20261107_fivew_release.json (fit_cross's own gate).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402

sys.path.insert(0, str(c.EXPANSION))
import fit_cross  # noqa: E402

SOURCES = [c.EXPANSION / "fit_cross.py", c.EXPANSION / "cross_data.py", c.EXPANSION / "common.py",
           HERE / "e3b_fit.py", HERE / "build_manifest.py", HERE / "common_e3b.py", HERE / "e3b_collect.py",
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
