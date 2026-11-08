#!/usr/bin/env python3
"""O1 only: pre-registered learning-rate selection on the 32-prompt T1 development subsets (CPU; local node copy).

  python3 -B select_lr.py <copy> --reviewer NAME

Rule (README 3.3, fixed before any output): for each projection (xavier, lsq) and LR in {1e-4, 1e-3}, take the dev
evaluation of that fit on each task (pass 0, rows[0::4] of the development file), compute pooled tau with the paper's
aggregate.metrics (average acceptance length), and the geometric mean over the four tasks. The LR with the larger
geometric-mean tau is selected; if the two are within 1% (relative), the paper's LR 1e-4 is selected. Every dev number
is reported. Writes data/lr_selection.json once (refuses to overwrite).

  python3 -B select_lr.py <copy> --reviewer NAME --l6b

L6b (README Amendment A3): the same rule (choose()) for each L6b interface (rectid, rectid_map) over LR {1e-4, 1e-3},
on the same dev subsets; writes data/l6b_lr_selection.json once. A candidate whose fit stopped (non-finite loss: no
passed export audit) is not a candidate; the other LR is selected, and an interface with no candidate is reported as
failed (selection null). The L6 selection file is never read or written by --l6b.
"""
import argparse
import math
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402


def paper_metrics():
    C.verify_pins('aggregate')
    saved = sys.modules.pop('common', None)
    sys.path.insert(0, str(C.EXPANSION))
    try:
        sys.modules.pop('aggregate', None)
        import aggregate
        return aggregate.metrics
    finally:
        sys.path.remove(str(C.EXPANSION))
        if saved is not None:
            sys.modules['common'] = saved


def load_cells(folder):
    """All complete evaluation records under <folder>/evaluations: key -> (contract, rows)."""
    out = {}
    for f in sorted(Path(folder, 'evaluations').glob('*/part*.json')):
        r = C.read(f)
        if not r.get('complete'):
            continue
        cur = out.setdefault(r['key'], dict(contract=r['contract'], rows=[], parts=set()))
        cur['rows'] += r['rows']; cur['parts'].add(r['worker'])
    return out


def task_of(contract):
    files = {v: k for k, v in C.CONF_FILES.items()} | {v: k for k, v in C.DEV_FILES.items()}
    return files.get(contract['case']['eval'])


def dev_table(copy, export_sha, metrics):
    cells = load_cells(copy)
    table = {}
    for arm, sha in export_sha.items():
        for t in C.TASKS:
            hit = [c for c in cells.values() if c['contract']['case'].get('cohort') == C.DEV_MARKER and task_of(c['contract']) == t
                   and c['contract']['checkpoint_sha'] == sha and c['contract']['timing_pass'] == 0]
            assert len(hit) == 1 and len(hit[0]['rows']) == 32, (arm, t, len(hit))
            m = metrics(hit[0]['rows'])
            table.setdefault(arm, {})[t] = dict(tau=m['average_acceptance'], tps=m['mean_request_tps'], cap_hits=m['cap_hits'])
    return table


def choose(gm, lo, hi):
    """README 3.3: larger geometric-mean dev tau; within 1% (relative) -> the paper LR 1e-4 (lo)."""
    rel = abs(gm[hi] - gm[lo]) / max(gm[hi], gm[lo])
    return lo if rel < C.DEV_TIE or gm[lo] >= gm[hi] else hi


def main_l6b(a):
    import common_l6b as B
    dest = B.SELECTION
    if dest.exists():
        raise SystemExit(f'{dest} exists; the L6b selection is frozen')
    export_sha, failed = {}, {}
    for arm in B.ARMS:
        f = Path(a.copy) / 'audit' / f'export_{arm}.json'
        r = C.read(f) if f.is_file() else None
        if r and r.get('passed'):
            export_sha[arm] = r['export_sha256']
        else:
            failed[arm] = 'no passed export audit (fit stopped or missing)'
    table = dev_table(a.copy, export_sha, paper_metrics())
    gm = {arm: math.exp(sum(math.log(v['tau']) for v in table[arm].values()) / len(C.TASKS)) for arm in table}
    selected = {}
    for interface in B.INTERFACES:
        lo, hi = B.arm_of(interface, 1e-4), B.arm_of(interface, 1e-3)
        if lo in gm and hi in gm:
            selected[interface] = choose(gm, lo, hi)
        else:
            selected[interface] = lo if lo in gm else hi if hi in gm else None
    C.write(dest, dict(rule='L6 rule (README 3.3): max geometric-mean dev tau over 4 tasks; within 1% -> LR 1e-4',
                       amendment=B.AMENDMENT, reviewer=a.reviewer, dev=table, geometric_mean_tau=gm, selected=selected,
                       failed=failed, export_sha256=export_sha))
    print(selected)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('copy'); ap.add_argument('--reviewer', required=True)
    ap.add_argument('--l6b', action='store_true')
    a = ap.parse_args()
    if a.l6b:
        return main_l6b(a)
    dest = PKG / 'data/lr_selection.json'
    if dest.exists():
        raise SystemExit(f'{dest} exists; the selection is frozen')
    export_sha = {arm: C.read(Path(a.copy) / 'audit' / f'export_{arm}.json')['export_sha256'] for arm in C.ARMS}
    table = dev_table(a.copy, export_sha, paper_metrics())
    gm = {arm: math.exp(sum(math.log(v['tau']) for v in table[arm].values()) / len(C.TASKS)) for arm in table}
    selected = {}
    for interface in ('xavier', 'lsq'):
        selected[interface] = choose(gm, f'{interface}_r128_lr1e-4', f'{interface}_r128_lr1e-3')
    C.write(dest, dict(rule='max geometric-mean dev tau over 4 tasks; within 1% -> LR 1e-4', reviewer=a.reviewer,
                       dev=table, geometric_mean_tau=gm, selected=selected, export_sha256=export_sha))
    print(selected)


if __name__ == '__main__':
    main()
