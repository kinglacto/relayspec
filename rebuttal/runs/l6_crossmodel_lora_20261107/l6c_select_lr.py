#!/usr/bin/env python3
"""L6c (README Amendment A4) learning-rate selection: L6's rule (select_lr.choose, dev_table, paper_metrics; unchanged)
for the xavier_map interface over LR {1e-4, 1e-3} on the 32-prompt dev subsets (pass 0). A candidate without a passed
export audit (stopped fit) is not a candidate. Writes data/l6c_lr_selection.json once (refuses to overwrite).

  python3 -B l6c_select_lr.py <copy> --reviewer NAME
"""
import argparse
import math
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
import common_l6c as X  # noqa: E402
from select_lr import choose, dev_table, paper_metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('copy'); ap.add_argument('--reviewer', required=True)
    a = ap.parse_args()
    if X.SELECTION.exists():
        raise SystemExit(f'{X.SELECTION} exists; the L6c selection is frozen')
    export_sha, failed = {}, {}
    for arm in X.ARMS:
        f = Path(a.copy) / 'audit' / f'export_{arm}.json'
        r = C.read(f) if f.is_file() else None
        if r and r.get('passed'):
            export_sha[arm] = r['export_sha256']
        else:
            failed[arm] = 'no passed export audit (fit stopped or missing)'
    table = dev_table(a.copy, export_sha, paper_metrics())
    gm = {arm: math.exp(sum(math.log(v['tau']) for v in table[arm].values()) / len(C.TASKS)) for arm in table}
    selected = {}
    for interface in X.INTERFACES:
        lo, hi = X.arm_of(interface, 1e-4), X.arm_of(interface, 1e-3)
        if lo in gm and hi in gm:
            selected[interface] = choose(gm, lo, hi)
        else:
            selected[interface] = lo if lo in gm else hi if hi in gm else None
    C.write(X.SELECTION, dict(rule='L6 rule (README 3.3): max geometric-mean dev tau over 4 tasks; within 1% -> LR 1e-4',
                              amendment=X.AMENDMENT, reviewer=a.reviewer, dev=table, geometric_mean_tau=gm, selected=selected,
                              failed=failed, export_sha256=export_sha))
    print(gm); print(selected)


if __name__ == '__main__':
    main()
