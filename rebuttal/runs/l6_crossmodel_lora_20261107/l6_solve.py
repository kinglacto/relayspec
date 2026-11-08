#!/usr/bin/env python3
"""Fixed least-squares projection for arm (b): the paper's UNCHANGED closed-form solver
experiments/dflash_matched_domain_closed_form_20260924/regression.py (record-balanced, normalized, five-stream weighted
least squares W_i = C_i A_i^+, FP64 statistics and eigensolve, TF32 off; the solver behind the paper's closed-form
column), run on the canonical 25% prompt+response positions of the first 8,192 T1 NuminaMath trajectories (the L6
training records).

  python rebuttal/runs/l6_crossmodel_lora_20261107/l6_solve.py [--preflight]      (1 GPU, inside Slurm)

regression.py is read from its original path (SHA-256 pinned) and executed with __file__ = that path, so its contract
'code' map is the paper's (regression.py / common.py / build_manifest.py hashes = the paper's closed-form contracts).
Changes, all location/IO/guard only (proved and printed by verify_contracts.py / test_cpu.py):
  1 source substitution (exactly once)  destination = HERE / ... / run_id(pair, domain)
                                     -> destination = L6_OUT / ... / run_id(pair, domain)    (outputs -> this package)
  rebound name  guard        -> this package's policy (solve_preflight_authorized / solve_authorized) + Slurm check
  rebound name  pair_record  -> the paper's cross_data.pair_record (the reader fit_cross.py uses for the canonical T1
                                manifest: half-cache record -> the canonical 25% positions via mse25 sampling.py),
                                followed by regression.pair_record's own shape/finiteness checks. The closed-form reader
                                only knows target_path/source_path pairs; the canonical T1 data exist only as half-cache
                                records (README deviation D3). Same positions, same features, same order.
Manifest: manifests/T1_numina8192_ls.json (l6_manifest.py; preflight: the first 16 records). Data: the t1_objectives S2
half cache (read-only), bound through t1o's released data contract. The full solve also requires this package's audited
release (validation/solve_release.json) whose contract is common_l6.solve_contract().
Outputs: solve/{preflight,fits}/T1_matched_numina8192_weighted_feature_ls/{contract,summary}.json, stream_<i>.pt,
interface.pt (maps 5 x 2560 x 4096, FP64), export/overrides.safetensors (folded fc.weight, BF16 = the lsq_only checkpoint).
"""
import sys
import types
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402

SOURCE = C.CF / 'regression.py'
SUBSTITUTIONS = [
    ('destination = HERE / ("preflight" if args.preflight else "fits") / run_id(pair, domain)',
     'destination = L6_OUT / ("preflight" if args.preflight else "fits") / run_id(pair, domain)'),
]


def substituted_source(text=None):
    text = SOURCE.read_text() if text is None else text
    for old, new in SUBSTITUTIONS:
        if text.count(old) != 1:
            raise RuntimeError(f'substitution target must occur exactly once: {old}')
        text = text.replace(old, new)
    return text


def canonical_reader():
    """Import paper_expansion's cross_data with ITS common module, keep pair_record, then release the name 'common'."""
    saved = sys.modules.pop('common', None)
    sys.path.insert(0, str(C.EXPANSION))
    try:
        sys.modules.pop('cross_data', None)
        import cross_data
        assert Path(cross_data.__file__).resolve() == (C.EXPANSION / 'cross_data.py').resolve()
        assert Path(sys.modules['common'].__file__).resolve() == (C.EXPANSION / 'common.py').resolve()
        return cross_data.pair_record
    finally:
        sys.path.remove(str(C.EXPANSION))
        sys.modules.pop('common', None)
        if saved is not None:
            sys.modules['common'] = saved


def build_module(preflight):
    """Compile the substituted solver as module 'l6_regression' with the closed-form common.py under the name 'common'."""
    C.verify_pins('solve')
    reader = canonical_reader()
    sys.path.insert(0, str(C.CF))
    mod = types.ModuleType('l6_regression')
    mod.__file__ = str(SOURCE)
    mod.L6_OUT = PKG / 'solve'
    exec(compile(substituted_source(), str(SOURCE), 'exec'), mod.__dict__)
    assert Path(sys.modules['common'].__file__).resolve() == (C.CF / 'common.py').resolve()
    import torch

    def guard(stage, flag):
        assert stage == 'solve' and flag == preflight
        C.guard('solve_preflight_authorized' if preflight else 'solve_authorized')

    def pair_record(row):
        x, y = reader(dict(id=row['id'], paired_path=row['paired_path']))   # canonical 25% positions of the T1 record
        if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not len(x):     # = regression.pair_record's own checks
            raise RuntimeError('Invalid paired feature tensors')
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise RuntimeError('Nonfinite paired feature tensor')
        return x, y

    mod.guard = guard
    mod.pair_record = pair_record
    return mod


def main():
    preflight = '--preflight' in sys.argv[1:]
    if [a for a in sys.argv[1:] if a != '--preflight']:
        raise SystemExit('usage: l6_solve.py [--preflight]')
    data_key = C.t1o_data_contract()
    if not preflight:
        C.require_release('solve_release.json', C.solve_contract(False, data_key))
    mod = build_module(preflight)
    C.provenance('solve_preflight' if preflight else 'solve', extra=dict(data=data_key, source=str(SOURCE),
                 substitutions=SUBSTITUTIONS, rebinds=['guard', 'pair_record -> cross_data.pair_record']))
    sys.argv = [str(SOURCE), '--manifest', C.SOLVE_PF_MANIFEST if preflight else C.SOLVE_MANIFEST] + (
        ['--preflight'] if preflight else [])
    mod.main()
    out = C.solve_dir(preflight)
    C.write(out / 'l6_solve.json', dict(data=data_key, manifest=C.read(C.ROOT / sys.argv[2])['contract'],
                                        solve_contract=C.solve_contract(preflight, data_key),
                                        wrapper_sha256=C.sha(__file__), regression_sha256=C.sha(SOURCE)))
    print('L6_SOLVE_DONE', out)


if __name__ == '__main__':
    main()
