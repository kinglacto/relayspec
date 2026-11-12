#!/usr/bin/env python3
"""E7 closed-form proxy CF (README Amendment A1, 2026-11-11, recorded before any E7 output existed).

W3's original claim was that a closed-form fit ranks candidate drafters. CF is computed with the paper's OWN closed-form
code, unchanged (experiments/dflash_matched_domain_closed_form_20260924, sha256 pinned in common_e7.CF_PINS; the code
behind Appendix "closed form" and Table tab:theory-residual):
  1. regression.py: per-stream record-balanced weighted least squares, the per-stream (feature) term of Eq. 5:
     W_i = C_i A_i^+, A_i = sum a x x^T, C_i = sum a y x^T, a = 1/(|S_b| (||y||^2 + 1e-6)); FP64 statistics,
     symmetric-eigendecomposition pseudo-inverse with rtol 1e-10, TF32 off; maps folded into the frozen fusion.
  2. diagnose.py: the normalized fused-context error of those maps (RMS-normed F z vs F y with the source drafter's
     hidden_norm gain, mean over a record's positions, then over records) on the SAME fitting features.
  CF = diagnose.py 'fused_context_loss' (the quantity tabulated in tab:theory-residual).
Fitting features = the pair's full fit manifest (manifests/<pair>_e7_20261107.json: 16,384 records, canonical 25%
positions, identical records and order for both pairs). Preflight: the 5 G1 capture-preflight records of the pair.

Only module-level names are rebound (as in E2a/E3/E7 wrappers):
  regression.guard / diagnose.guard -> E7 policy flags closed_form_[preflight_]authorized + Slurm check
  regression.read  / diagnose.read  -> configs/T5.json resolves to this package's data/configs/T5.json (paper_bridge)
  regression.run_id / diagnose.run_id -> an absolute folder under this package's closed_form/ (HERE / x / abs = abs)
Inputs are an explicit manifest written under closed_form/manifests/ (= the fit manifest items + domain 'math', the field
the paper's solver requires). Outputs: closed_form/{preflight,fits}/<run>/{contract,summary,objective_diagnostics}.json,
stream_*.pt, interface.pt, export/. A run folder is never reused (--attempt N names a new one).

  e7_closed_form.py --pair {T3,T5} [--preflight] [--attempt N]
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402
import paper_bridge  # noqa: E402

CF = HERE / 'closed_form'


def folder(pair, preflight, attempt):
    return CF / ('preflight' if preflight else 'fits') / E.cf_run(pair, preflight, attempt)


def preflight_items(pair):
    """The pair's G1 capture-preflight features (released preflight collection key)."""
    rel = sorted((HERE / 'validation').glob(f'pair_collection_{E.GEN_PAIR}_{E.DOMAIN}_*_release.json'))
    assert len(rel) == 1, rel
    key = E.read(rel[0])['contract']
    feats = HERE / 'preflight_pair_collection' / E.GEN_PAIR / E.DOMAIN / key / f'capture_{pair}' / 'features'
    items = []
    for t in sorted(feats.glob('*_target.pt')):
        s = t.name[:-len('_target.pt')]
        src = feats / f'{s}_source.pt'
        import torch
        rid = torch.load(t, weights_only=True, map_location='cpu', mmap=True)['id']
        assert src.is_file() and E.stem(rid) == s
        items.append({'id': rid, 'target_path': str(t), 'source_path': str(src), 'fraction': 0.25, 'segment': 'prompt_response'})
    if len(items) != E.CF_PREFLIGHT_RECORDS:
        raise RuntimeError(f'{len(items)} preflight feature records for {pair}, expected {E.CF_PREFLIGHT_RECORDS}')
    return items, key


def write_manifest(pair, preflight, attempt):
    if preflight:
        items, key = preflight_items(pair)
        source = dict(preflight_collection_contract=key)
    else:
        fit_manifest = HERE / 'manifests' / f'{pair}_{E.SUBSET}.json'
        m = E.read(fit_manifest)
        assert m['pair'] == pair and len(m['items']) == E.COUNT and not m.get('preflight_only')
        items = m['items']
        source = dict(fit_manifest_sha256=E.sha(fit_manifest), collection_contract=m['collection_contract'])
    man = dict(pair=pair, domain=E.DOMAIN, fraction=0.25, segment='prompt_response', preflight_only=preflight, items=items,
               cohort='numinamath_t3_prompts_e7', purpose='E7 closed-form proxy CF (README Amendment A1)', **source)
    path = CF / 'manifests' / f'{E.cf_run(pair, preflight, attempt)}.json'
    if path.exists():
        raise RuntimeError(f'{path} exists; use a new --attempt')
    E.write(path, man)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', choices=E.ALL_PAIRS, required=True)
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--attempt', type=int, default=1)
    a = ap.parse_args()
    E.verify_pins()
    E.verify_pins(pins=E.CF_PINS)
    flag = 'closed_form_preflight_authorized' if a.preflight else 'closed_form_authorized'
    E.guard(flag)
    if not a.preflight:
        E.require_release('closed_form_preflight_release.json')
    out = folder(a.pair, a.preflight, a.attempt)
    if out.exists():
        raise RuntimeError(f'{out} exists; refusing to reuse a run folder (use a new --attempt)')
    manifest = write_manifest(a.pair, a.preflight, a.attempt)

    sys.path.insert(0, str(E.CF_ROOT))
    for name in ('common', 'regression', 'diagnose'):
        if name in sys.modules:
            raise RuntimeError(f'module {name} already imported')
    import regression
    import diagnose
    assert Path(regression.__file__).resolve() == (E.CF_ROOT / 'regression.py').resolve()
    assert Path(sys.modules['common'].__file__).resolve() == (E.CF_ROOT / 'common.py').resolve()

    def guard(stage, preflight):
        assert stage == 'solve' and preflight == a.preflight
        E.guard(flag)

    def run_id(pair, domain):
        assert pair == a.pair and domain == E.DOMAIN
        return str(out)

    for mod in (regression, diagnose):
        mod.guard = guard
        mod.read = paper_bridge.redirect_read(mod.read)
        mod.run_id = run_id

    argv = ['x', '--manifest', str(manifest)] + (['--preflight'] if a.preflight else [])
    saved = sys.argv
    try:
        sys.argv = ['regression.py'] + argv[1:]
        regression.main()
        sys.argv = ['diagnose.py'] + argv[1:]
        diagnose.main()
    finally:
        sys.argv = saved
    diag = E.read(out / 'objective_diagnostics.json')
    summ = E.read(out / 'summary.json')
    report = dict(pair=a.pair, preflight=a.preflight, run=out.name, folder=str(out.relative_to(HERE)), manifest=str(manifest.relative_to(HERE)),
                  manifest_sha256=E.sha(manifest), CF=diag['fused_context_loss'], CF_feature=diag['feature_loss'], records=diag['records'],
                  selected_positions=diag['selected_positions'], solver_contract=summ['contract'], map_shape=summ['map_shape'],
                  solve_seconds=summ['timing']['total_seconds'], diagnose_seconds=diag['seconds'],
                  objective_diagnostics_sha256=E.sha(out / 'objective_diagnostics.json'), summary_sha256=E.sha(out / 'summary.json'),
                  cf_pins=E.CF_PINS, wrapper_sha256=E.sha(__file__), job_id=os.environ.get('SLURM_JOB_ID'))
    E.node_report(f"closed_form/{out.name}.json", report)
    print('E7_CLOSED_FORM_DONE', a.pair, 'preflight' if a.preflight else 'full', 'CF', report['CF'], 'feature', report['CF_feature'], flush=True)


if __name__ == '__main__':
    main()
