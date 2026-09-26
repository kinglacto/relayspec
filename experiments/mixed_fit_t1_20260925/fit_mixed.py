#!/usr/bin/env python3
"""Stage (b): canonical five-map MSE fitter with package-local artifacts and gates.

Thin wrapper around the UNCHANGED experiments/paper_expansion_20260919/fit_cross.py,
exactly like dflash_matched_domain_seed_extension_t2_t4_20260924/fit_matched.py:
only fit_cross.HERE (output/release location), fit_cross.execution_guard (this
package's policy) and fit_cross.source_hashes (recorded in the fit contract) are
rebound. Recipe therefore identical to every canonical cross-transfer fit:
seeded Xavier maps, normalized per-stream feature MSE + fused-context MSE,
25% prompt/response positions, 3 epochs = 6,144 updates, AdamW LR 1e-3 with 5%
warmup + cosine, weight decay 0, clip 1, global batch 8 = 2 GPUs x 2 x 2 accum.

  torchrun --standalone --nproc_per_node=2 fit_mixed.py --manifest <m> [--preflight]
Outputs: preflight/T1_subsetmixed_20260925_fivew/ (2 updates) or
fits/T1_subsetmixed_20260925_fivew/{export/overrides.safetensors,export/export.json,interface.pt,summary.json}.
The full run requires validation/T1_subsetmixed_20260925_fivew_release.json (fit_cross's own gate).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_mixed as mx  # noqa: E402

mx.verify_pins()
ROOT = mx.ROOT
CANONICAL = mx.EXPANSION
sys.path.insert(0, str(CANONICAL))
import fit_cross  # noqa: E402


def execution_guard(preflight: bool = False) -> None:
    mx.guard("fit_preflight_authorized" if preflight else "fit_authorized")


def sources() -> dict[str, str]:
    paths = [CANONICAL / "fit_cross.py", CANONICAL / "cross_data.py", CANONICAL / "common.py",
             HERE / "fit_mixed.py", HERE / "build_manifest.py", HERE / "common_mixed.py", HERE / "capture_math.py"]
    return {str(path.relative_to(ROOT)): mx.sha(path) for path in paths}


fit_cross.HERE = HERE
fit_cross.execution_guard = execution_guard
fit_cross.source_hashes = sources

if __name__ == "__main__":
    fit_cross.main()
