#!/usr/bin/env python3
"""X1 learning-rate selection on the dev split (CPU, local), the rule fixed in README §4 (= T1o's E5 rule):
per family, the LR with the largest geometric-mean pooled dev tau over the 4 tasks wins; candidates within 1% (relative)
of the best are tied and the tie goes to the smaller LR. Writes data/x1_selection.json (never overwritten).
  x1_select.py <copy> --reviewer R
"""
import argparse
import math
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x1_common as X  # noqa: E402

T = X.T
TIE = 0.01


def dev_taus(src):
    shas = {X.read(p)['export_sha256']: p.name[len('fit_'):-len('_receipt.json')] for p in (PKG / 'validation').glob('fit_*_receipt.json')}
    out = {arm: {} for arm in X.ARMS}
    for f in sorted((src / 'evaluations').glob('*/part0.json')):
        v = X.read(f)
        c = v['contract']
        if c['case'].get('cohort') != T.DEV_MARKER or not v.get('complete'):
            continue
        arm = shas.get(c['checkpoint_sha'])
        task = next(t for t in T.TASKS if c['case']['eval'] == T.DEV_FILES[t])
        if arm not in out or v.get('workers') != T.DEV_WORKERS or len(v['rows']) != 128 // T.DEV_WORKERS:
            raise SystemExit(f'unexpected dev result {f}')
        steps = [x for r in v['rows'] for x in r['acceptance_lengths']]
        out[arm][task] = sum(steps) / len(steps)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('--reviewer', required=True)
    ap.add_argument('--a1', action='store_true', help='Amendment A1: extended grid incl. 1e-2')
    a = ap.parse_args()
    taus = dev_taus(Path(a.src))
    table, selected = {}, {}
    for fam, arms in X.FAMILIES.items():
        arms = arms if a.a1 else [x for x in arms if x.split('_lr')[1] not in X.A1_LRS]
        geo = {}
        for arm in arms:
            if set(taus[arm]) != set(T.TASKS):
                if a.a1 and arm.split('_lr')[1] in X.A1_LRS and not taus[arm]:
                    print(f'{arm}: no dev results (failed fit) -> excluded'); continue
                raise SystemExit(f'{arm}: dev results incomplete {sorted(taus[arm])}')
            geo[arm] = math.exp(sum(math.log(taus[arm][t]) for t in T.TASKS) / len(T.TASKS))
        best = max(geo.values())
        tied = [arm for arm in geo if geo[arm] >= (1 - TIE) * best]
        selected[fam] = min(tied, key=lambda arm: X.ARMS[arm]['lr'])
        table[fam] = {arm: dict(geo_tau=geo[arm], per_task=taus[arm]) for arm in geo}
        print(fam, {arm.split('_lr')[1]: round(g, 4) for arm, g in geo.items()}, '->', selected[fam])
    out = PKG / ('data/x1_selection_a1.json' if a.a1 else 'data/x1_selection.json')
    if out.exists():
        raise SystemExit(f'{out} exists; the selection is frozen')
    X.write(out, dict(rule=__doc__, selected=selected, table=table, reviewer=a.reviewer))
    print('wrote', out.relative_to(PKG))


if __name__ == '__main__':
    main()
