#!/usr/bin/env python3
"""X1 results (CPU, local): results/x1_results.md + .json. Metrics are T1o's (aggregate.run_metrics, hm, geo, imported
unchanged): x native = mapped request TPS (pass 0) / mean of T1o's 3 native passes of the same task (same node: math,
code, chat on node08; GSM8K on node09, where T1o's GSM8K natives ran); tau pooled; HM over the 4 tasks.
References: T1o's RelaySpec maps (Xavier init) on the same data setting, e10_mse25_lr1e-4 / lr1e-3.
  x1_aggregate.py <x1 copy> <t1o copy>
"""
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x1_common as X  # noqa: E402

T = X.T
import aggregate as TA  # noqa: E402  (T1o's aggregate module; only its metric helpers are used)


def runs(src, receipts):
    shas = {X.read(p)['export_sha256']: p.name[len('fit_'):-len('_receipt.json')] for p in receipts}
    cells = defaultdict(list)
    for f in sorted((src / 'evaluations').glob('*/part*.json')):
        v = X.read(f)
        c = v['contract']
        if not v.get('complete') or c['case'].get('cohort') == T.DEV_MARKER or c['case'].get('pair') != 'T1':
            continue
        files = T.read(T.OLD / 'configs/T1.json')['eval']
        task = next(t for t in T.TASKS if c['case']['eval'] == files[t])
        arm = 'native' if c['method'] == 'native' else shas.get(c['checkpoint_sha'], 'UNKNOWN')
        cells[(arm, task)].append(dict(timing_pass=c['timing_pass'], **TA.run_metrics(v)))
    return cells


def main():
    x1, t1o = Path(sys.argv[1]), Path(sys.argv[2])
    c1 = runs(x1, list((PKG / 'validation').glob('fit_*_receipt.json')))
    c0 = runs(t1o, list((X.T1O_DIR / 'validation').glob('fit_*_receipt.json')))
    natives = {t: statistics.mean(r['tps'] for r in c0[('native', t)]) for t in T.TASKS}
    sel = X.read(PKG / 'data/x1_selection.json')['selected']
    rows = [(f'Direct cross-width projection G (original grid; selected {sel["direct"].split("_lr")[1]})', c1, sel['direct']),
            (f'RelaySpec maps, same init [I|0] (original grid; selected {sel["mapsid"].split("_lr")[1]})', c1, sel['mapsid'])]
    if (PKG / 'data/x1_selection_a1.json').is_file():
        sel_a1 = X.read(PKG / 'data/x1_selection_a1.json')['selected']
        rows += [(f'Direct cross-width projection G (A1 grid incl. 1e-2; selected {sel_a1["direct"].split("_lr")[1]})', c1, sel_a1['direct']),
                 (f'RelaySpec maps, same init [I|0] (A1 grid incl. 1e-2; selected {sel_a1["mapsid"].split("_lr")[1]})', c1, sel_a1['mapsid'])]
    rows += [(f'RelaySpec maps, Xavier init (T1o {r})', c0, r) for r in X.REFERENCES]
    out, lines = {}, ['| Arm | ' + ' | '.join(f'{t} x native | {t} tau' for t in T.TASKS) + ' | HM x native | geo tau |',
                      '|---|' + '---:|' * (2 * len(T.TASKS) + 2)]
    for label, cells, arm in rows:
        rec = {}
        for t in T.TASKS:
            rs = [r for r in cells.get((arm, t), []) if r['timing_pass'] == 0]
            if rs:
                rec[t] = dict(x_native=rs[0]['tps'] / natives[t], tau=rs[0]['tau'])
        hm = TA.hm([rec[t]['x_native'] for t in T.TASKS]) if len(rec) == 4 else None
        geo = TA.geo([rec[t]['tau'] for t in T.TASKS]) if len(rec) == 4 else None
        out[arm] = dict(label=label, tasks=rec, hm_x_native=hm, geo_tau=geo)
        cells_txt = ' | '.join(f"{rec[t]['x_native']:.3f} | {rec[t]['tau']:.2f}" if t in rec else '-- | --' for t in T.TASKS)
        lines.append(f"| {label} | {cells_txt} | {hm:.3f} | {geo:.2f} |" if hm else f"| {label} | {cells_txt} | -- | -- |")
    sel_full = X.read(PKG / ('data/x1_selection_a1.json' if (PKG / 'data/x1_selection_a1.json').is_file() else 'data/x1_selection.json'))['table']
    lines += ['', '## Dev selection (geometric-mean dev tau)', '']
    for fam, arms in sel_full.items():
        lines.append(f"- {fam}: " + ', '.join(f"{arm.split('_lr')[1]} {v['geo_tau']:.3f}" for arm, v in arms.items()))
    X.write(PKG / 'results/x1_results.json', dict(arms=out, natives=natives, selection=sel))
    (PKG / 'results').mkdir(exist_ok=True)
    (PKG / 'results/x1_results.md').write_text('# X1 results\n\n' + '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
