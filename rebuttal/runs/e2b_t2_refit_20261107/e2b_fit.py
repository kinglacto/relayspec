#!/usr/bin/env python3
"""E2b fit wrapper (torchrun entry point, 2 ranks): the canonical five-map MSE fit for T2 / CodeAlpaca.

Loads the ORIGINAL experiments/dflash_matched_domain_t2_t4_20260923/fit_matched.py from its original path; that module
imports the unchanged canonical experiments/paper_expansion_20260919/fit_cross.py and binds fit_cross.source_hashes to
its own sources() (fit_cross.py, cross_data.py, common.py, fit_matched.py, build_fit_manifest.py, run_pair_collection.py,
hashed at their ORIGINAL paths). fit_cross.main() then runs unchanged: five Xavier-initialized maps (seed 42), loss =
mean per-stream normalized MSE + fused-context normalized MSE, 25% prompt+response positions, 3 epochs, 6,144 updates,
global batch 8 (2 ranks x 2 micro x 2), AdamW lr 1e-3 wd 0, 5% warmup + cosine, grad clip 1, final checkpoint.

Rebound (after fit_matched's own rebinding):
  fit_cross.HERE            -> this package (preflight/<run_id>/, fits/<run_id>/, validation/<run_id>_release.json)
  fit_cross.execution_guard -> this package's execution_policy.json fit_preflight_authorized / fit_authorized (+ Slurm)
  fit_cross.source_hashes   -> left as fit_matched.sources (paper's source list and hashes -> paper contract formula)

Usage: python -m torch.distributed.run --standalone --nproc_per_node=2 e2b_fit.py --manifest <MANIFEST_REL> [--preflight]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import PKG, T24, load_original, provenance, require_policy  # noqa: E402

ORIGINAL = T24 / 'fit_matched.py'
fit_matched = load_original(ORIGINAL, 'e2b_fit_matched')
fit_cross = fit_matched.fit_cross


def execution_guard(preflight=False):
    require_policy('fit_preflight_authorized' if preflight else 'fit_authorized')


fit_cross.HERE = PKG
fit_cross.execution_guard = execution_guard
assert fit_cross.source_hashes is fit_matched.sources
REBINDS = ['fit_cross.HERE -> package', 'fit_cross.execution_guard -> package policy',
           'fit_cross.source_hashes = fit_matched.sources (unchanged, original paths)']


def main():
    preflight = '--preflight' in sys.argv[1:]
    execution_guard(preflight)
    provenance(f"fit{'_preflight' if preflight else ''}", ORIGINAL, sys.argv, REBINDS)
    fit_cross.main()


if __name__ == '__main__':
    main()
