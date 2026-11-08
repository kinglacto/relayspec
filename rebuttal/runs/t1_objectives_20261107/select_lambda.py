#!/usr/bin/env python3
"""E5 lambda selection on the development split (CPU, local). Pre-registered rule (README section 3.4):

  metric   pooled acceptance length tau (emitted tokens per verification step, incl. bonus) of each hybrid checkpoint on the
           32-prompt dev subset (rows[0::4] of each Table-1 T1 development file; disjoint from the confirmation cohorts
           and from the fitting data), per task; summary = geometric mean of the four task taus.
  choose   the lambda in {0.1, 1} with the larger summary; if the two summaries differ by < 1% (relative), the smaller
           lambda (closer to pure reconstruction). Confirmation prompts are never used for this choice.
Writes data/e5_selection.json (refuses to overwrite) - the bundle then carries it, and t1o_eval.py refuses E5
confirmation runs of the other lambda unless optional_e5_second_lambda_authorized is true.

  select_lambda.py <copy of node package dir> --reviewer NAME [--dry-run]
"""
import argparse
import datetime
import math
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402


def dev_taus(src):
    shas = {T.read(p)['export_sha256']: p.name[len('fit_'):-len('_receipt.json')]
            for p in (PKG / 'validation').glob('fit_*_receipt.json')}
    out = {arm: {} for arm in T.E5_ARMS}
    for f in sorted((src / 'evaluations').glob('*/part0.json')):
        v = T.read(f)
        c = v['contract']
        if c['case'].get('cohort') != T.DEV_MARKER or not v.get('complete'):
            continue
        arm = shas.get(c['checkpoint_sha'])
        task = next(t for t in T.TASKS if c['case']['eval'] == T.DEV_FILES[t])
        if arm not in out or v.get('workers') != T.DEV_WORKERS or v.get('worker') != 0 or len(v['rows']) != 128 // T.DEV_WORKERS:
            raise SystemExit(f'unexpected dev result {f}')
        steps = [x for r in v['rows'] for x in r['acceptance_lengths']]
        out[arm][task] = dict(tau=sum(steps) / len(steps), prompts=len(v['rows']), key=v['key'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('--reviewer', required=True)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    taus = dev_taus(a.src)
    for arm in T.E5_ARMS:
        if set(taus[arm]) != set(T.TASKS):
            raise SystemExit(f'{arm}: dev results for {sorted(taus[arm])} only')
    geo = {arm: math.exp(sum(math.log(taus[arm][t]['tau']) for t in T.TASKS) / len(T.TASKS)) for arm in T.E5_ARMS}
    small, large = sorted(T.E5_ARMS, key=lambda k: T.ARMS[k]['lam'])
    if abs(geo[large] - geo[small]) / geo[small] < T.E5_TIE:
        chosen, reason = small, f'tie (<{T.E5_TIE:.0%} relative): smaller lambda'
    else:
        chosen = max(T.E5_ARMS, key=lambda k: geo[k])
        reason = 'larger geometric-mean dev tau'
    value = dict(selected_arm=chosen, selected_lambda=T.ARMS[chosen]['lam'], reason=reason, dev_tau=taus, geomean_tau=geo,
                 rule='geomean over math/gsm/code/chat of pooled dev tau; tie band 1% -> smaller lambda',
                 dev_subset=f'rows[0::{T.DEV_WORKERS}] of {sorted(T.DEV_FILES.values())}', reviewer=a.reviewer,
                 timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat())
    print({k: round(v, 4) for k, v in geo.items()}, '->', chosen, f'({reason})')
    if a.dry_run:
        return
    path = PKG / 'data/e5_selection.json'
    if path.exists():
        raise SystemExit(f'{path} exists; the selection is frozen')
    T.write(path, value)
    print('written', path)


if __name__ == '__main__':
    main()
