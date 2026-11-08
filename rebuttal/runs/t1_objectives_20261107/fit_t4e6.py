#!/usr/bin/env python3
"""OPTIONAL E6 on T4 (Llama-3.1-8B-Instruct target <- Qwen3-4B DFlash drafter): the two single-term Eq. 5 arms on E3's
released mixed-domain T4 data. E3's own fit (T4_subsetmixed_20261107_fivew, unchanged fit_cross) is the 'both' arm.

torchrun entry point, 2 ranks, exactly as e3_fit.py / fit_matched.py run the UNCHANGED canonical
experiments/paper_expansion_20260919/fit_cross.py. Rebound module-level names only:
  fit_cross.HERE            -> this package (preflight/<run_id>/, fits/<run_id>/, validation/<run_id>_release.json)
  fit_cross.execution_guard -> this package's policy (fit_[preflight_]authorized + optional_t4_e6_authorized)
  fit_cross.source_hashes   -> canonical hashes + this package's loss code + the Eq. 5 mode (bound into the contract)
  interfaces.Reconstruction.forward -> t1o_losses Eq. 5 variant ('per_stream' or 'fused')
The manifest is a package copy of E3's manifest (items byte-identical, read-only E3 feature paths) whose only change is
subset_seed (so each arm gets its own run directory); build_t4_manifests.py writes and verifies it.

  python -m torch.distributed.run --standalone --nproc_per_node=2 .../fit_t4e6.py --arm t4e6_perstream|t4e6_fused [--preflight]
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402


def main():
    argv = sys.argv[1:]
    arm = argv[argv.index('--arm') + 1] if '--arm' in argv else None
    preflight = '--preflight' in argv
    if arm not in T.T4_ARMS or any(a not in ('--arm', arm, '--preflight') for a in argv):
        raise SystemExit('usage: fit_t4e6.py --arm t4e6_perstream|t4e6_fused [--preflight]')
    a = T.ARMS[arm]
    T.verify_pins('fit_cross')

    def execution_guard(preflight=False):
        T.guard('fit_preflight_authorized' if preflight else 'fit_authorized', a['optional'])

    execution_guard(preflight)
    sys.path.insert(0, str(T.EXPANSION))
    import fit_cross  # noqa: E402  (paper_expansion common via `from common import *`)
    sys.path.insert(0, str(T.OLD))
    import t1o_losses as L
    L.install_eq5(a['eq5'])
    L.install_gradnorm()
    canonical_hashes = fit_cross.source_hashes

    def source_hashes():
        return dict(canonical_hashes(), **T.package_hashes(('common_t1o.py', 't1o_losses.py', 'fit_t4e6.py',
                                                            'build_t4_manifests.py')), **{'t1o/eq5_mode': a['eq5']})

    fit_cross.HERE = PKG
    fit_cross.execution_guard = execution_guard
    fit_cross.source_hashes = source_hashes
    manifest = f"{T.REL}/manifests/T4_e6_{a['eq5']}.json"
    run_argv = [str(T.EXPANSION / 'fit_cross.py'), '--manifest', manifest] + (['--preflight'] if preflight else [])
    T.provenance(f"fit{'_preflight' if preflight else ''}_{arm}", T.EXPANSION / 'fit_cross.py', run_argv,
                 ['fit_cross.HERE -> package', 'fit_cross.execution_guard -> package policy',
                  'fit_cross.source_hashes -> canonical + package loss code + eq5 mode',
                  f"interfaces.Reconstruction.forward -> eq5={a['eq5']}", 'clip_grad_norm_ -> recording wrapper'])
    sys.argv = run_argv
    with L.dumped(T.run_dir(arm, preflight), extra=dict(arm=arm, preflight=preflight)):
        fit_cross.main()


if __name__ == '__main__':
    main()
