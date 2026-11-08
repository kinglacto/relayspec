#!/usr/bin/env python3
"""S2 stage 1: dense T1 feature capture with the paper's own experiments/dflash_phase2_20260913/capture.py (unchanged,
executed from its original path). This is the capture that produced the T1 cache behind T1_mse25_n16384_e3_lr0.001 and
Table 22's token-objective rows (paper record: results/node08/cache/T1/summary.json, 16,384 examples, contract
d24623bd...).

No generation: capture.py replays the 16,384 saved Qwen3-8B trajectories (phase2_shared_audit/T1/cohort.json ->
tokens/<id>.json on shared home, all 16,384 files re-hashed read-only on 2026-11-07 = the 2026-09-25 pins) through the
Qwen3-8B target (dense target context, layers 1/9/17/25/33) and the Qwen3-4B source (32 response positions), Transformers
BF16 SDPA, batch 1. Record = {id, full_ids, prompt_length, positions, target_context, native_context, paired_target,
paired_source, token_hash, contract_sha256, backend, hidden_state_offset}.

Rebound (module-level names of capture.py only):
  capture.path     -> the original path(); only c['cache_root'] maps to <pkg>/s2/dense/T1 (so the config, and hence
                      the records' contract_sha256 = revision(T1.json) = d24623bd..., stays the paper's)
  capture.release  -> this package's receipt validation/s2_dense_release.json with the same semantics as the phase2
                      release(): passed + manual_audit + contract_sha256 == revision(c) + code_sha256 == code_hashes()

  s2_dense.py [--preflight]      # --preflight: first 8 cohort rows into <pkg>/s2/dense/T1/preflight (capture.py's own)
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402


def main():
    extra = [a for a in sys.argv[1:] if a != '--preflight']
    if extra:
        raise SystemExit(f'unexpected arguments {extra}')
    preflight = '--preflight' in sys.argv[1:]
    T.verify_pins('s2')
    T.guard('s2_preflight_authorized' if preflight else 's2_capture_authorized')
    if T.sha(T.COHORT) != T.COHORT_SHA256:
        raise RuntimeError('T1 cohort manifest changed')
    sys.path.insert(0, str(T.OLD))  # capture.py imports common/data from its own directory (as run.py arranged)
    original = T.OLD / 'capture.py'
    capture = T.load_original(original, 't1o_phase2_capture')
    config = capture.config(str(T.CONFIG))
    if capture.revision(config) != T.CONFIG_REVISION:
        raise RuntimeError('T1 config revision differs from the paper records')
    original_path = capture.path

    def path(x):
        return T.DENSE if x == config['cache_root'] else original_path(x)

    def release(c, stage):
        r = T.require_release('s2_dense_release.json')
        if stage != 'capture' or r.get('contract_sha256') != capture.revision(c) or r.get('code_sha256') != capture.code_hashes():
            raise RuntimeError('Stale or unapproved S2 dense capture release')

    capture.path = path
    capture.release = release
    argv = [str(original), '--config', str(T.CONFIG), '--examples', str(T.N_ALL)] + (['--preflight'] if preflight else [])
    T.provenance(f"s2_dense{'_preflight' if preflight else ''}", original, argv,
                 ['capture.path: cache_root -> <pkg>/s2/dense/T1', 'capture.release -> validation/s2_dense_release.json'])
    sys.argv = argv
    capture.main()
    print('S2_DENSE_COMPLETE', T.DENSE_PF if preflight else T.DENSE, flush=True)


if __name__ == '__main__':
    main()
