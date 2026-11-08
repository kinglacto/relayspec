#!/usr/bin/env python3
"""E7 stage B: the canonical five-map MSE cross-transfer fit, UNCHANGED, for one candidate pair.

Thin wrapper around experiments/paper_expansion_20260919/fit_cross.py exactly like E3's e3_fit.py / the paper's
fit_matched.py: rebound module-level names only --
  fit_cross.HERE            -> this package (preflight/ and fits/<pair>_subsete7_20261107_fivew/, releases in validation/)
  fit_cross.execution_guard -> this package's execution_policy.json + Slurm allocation check
  fit_cross.source_hashes   -> canonical + wrapper hashes (recorded in the fit contract)
  fit_cross.read            -> T5 only: configs/T5.json resolves to data/configs/T5.json (paper_bridge.redirect_read);
                               for T3 the paper's configs/T3.json is read unchanged.
Recipe = every canonical cross-model fit (and the paper's T3 fit, dflash_phase2_remaining_20260915/fit.py, same
Interface/Reconstruction, order, batching and schedule): five independent seeded Xavier maps (T3 4096x3072,
T5 2560x3072) before the frozen source-drafter fusion; normalized per-stream feature MSE + normalized fused-context MSE
on the fixed 25% positions; 16,384 examples x 3 epochs = 6,144 updates; AdamW LR 1e-3, 5% warmup + cosine, weight decay
0, clip 1; global batch 8 = 2 GPUs x 2 microbatches x 2 accumulation; seed 42; final checkpoint; folded BF16 export.
snapshot_watch.py runs beside the fit (same job) and copies the step-256/512 maps out of the paper's own resume.pt.

  torchrun --standalone --nproc_per_node=2 e7_fit.py --manifest <repo-relative manifest> [--preflight]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

E.verify_pins()
sys.path.insert(0, str(E.EXPANSION))
import fit_cross  # noqa: E402
import paper_bridge  # noqa: E402


def execution_guard(preflight=False):
    E.guard('fit_preflight_authorized' if preflight else 'fit_authorized')


def sources():
    paths = [E.EXPANSION / 'fit_cross.py', E.EXPANSION / 'cross_data.py', E.EXPANSION / 'common.py', HERE / 'e7_fit.py',
             HERE / 'build_manifest.py', HERE / 'common_e7.py', HERE / 'e7_collect.py', HERE / 'paper_bridge.py',
             HERE / 'data/configs/T5.json', E.T2T4 / 'run_pair_collection.py', E.EXPANSION / 'collect_missing.py']
    return {str(p.relative_to(E.ROOT)): E.sha(p) for p in paths}


fit_cross.HERE = HERE
fit_cross.execution_guard = execution_guard
fit_cross.source_hashes = sources
fit_cross.read = paper_bridge.redirect_read(fit_cross.read)

if __name__ == '__main__':
    fit_cross.main()
