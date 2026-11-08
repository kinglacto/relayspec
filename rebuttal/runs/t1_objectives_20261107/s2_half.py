#!/usr/bin/env python3
"""S2 stage 2: half-coverage paired capture with the paper's own experiments/dflash_mse50_20260914/capture_phase2.py
(unchanged, executed from its original path). It reads the S2 dense records (target features are reused, never
recomputed), replays each saved token sequence through the Qwen3-4B source, and persists the 50% prompt+response
positions (sampling.py: ceil(n/2) per segment, seeded by the token hash), plus a check that the 32 positions captured
densely are reproduced (previous_source_relative_error; the paper's T1 run recorded 0.0 for all 16,384). The canonical
25% positions are a nested subset selected at fit time by dflash_mse25_20260914/cache_view.py.

Rebound (module-level names of capture_phase2.py only):
  capture_phase2.HERE  -> <pkg>/s2/half    (outputs cache/prompt_response/T1/ or, preflight, validation/prompt_response/T1/;
                                            the script's own gate validation/T1_prompt_response_approved.json is this
                                            package's receipt, written by release.py at gate G1)
  capture_phase2.Cache -> the original phase2 data.Cache with root = <pkg>/s2/dense/T1 (preflight: its preflight/ dir)

  s2_half.py --preflight                      # 8 records against the dense preflight (capture_phase2's own preflight rule)
  s2_half.py --worker K --workers 2           # full 16,384, sharded exactly as capture_phase2's --worker/--workers
"""
import functools
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402


def main():
    argv = sys.argv[1:]
    preflight = '--preflight' in argv
    worker = int(argv[argv.index('--worker') + 1]) if '--worker' in argv else 0
    workers = int(argv[argv.index('--workers') + 1]) if '--workers' in argv else 1
    allowed = {'--preflight', '--worker', '--workers', str(worker), str(workers)}
    if any(a not in allowed for a in argv) or (preflight and workers != 1) or (not preflight and workers != T.HALF_WORKERS):
        raise SystemExit('usage: s2_half.py --preflight | --worker K --workers 2')
    T.verify_pins('s2')
    T.guard('s2_preflight_authorized' if preflight else 's2_capture_authorized')
    if not preflight:
        gate = T.read(T.HALF_GATE)
        dense = T.require_release('s2_dense_release.json')
        if not (gate.get('passed') and gate.get('manual_audit') and gate.get('dense_release') == dense['contract']):
            raise RuntimeError('S2 half capture gate is not released for the released dense capture')
        full = T.DENSE / 'summary.json'
        if not full.is_file() or not (T.read(full).get('complete') and T.read(full).get('examples') == T.N_ALL):
            raise RuntimeError('S2 dense capture incomplete')
    original = T.MSE50 / 'capture_phase2.py'
    cp = T.load_original(original, 't1o_mse50_capture_phase2')
    cp.HERE = T.HALF_HERE
    cp.Cache = functools.partial(cp.Cache, root=T.DENSE_PF if preflight else T.DENSE)
    examples = 8 if preflight else T.N_ALL
    run_argv = [str(original), '--pair', 'T1', '--segment', 'prompt_response', '--examples', str(examples),
                '--worker', str(worker), '--workers', str(workers)] + (['--preflight'] if preflight else [])
    T.provenance(f"s2_half{'_preflight' if preflight else ''}_w{worker}", original, run_argv,
                 ['capture_phase2.HERE -> <pkg>/s2/half', 'capture_phase2.Cache -> data.Cache(root=<pkg>/s2/dense/T1[/preflight])'])
    sys.argv = run_argv
    cp.main()
    print('S2_HALF_COMPLETE', worker, workers, flush=True)


if __name__ == '__main__':
    main()
