#!/usr/bin/env python3
"""Aggregate the L1/L2/L3 test results (CPU, local). Writes results.json and results.md. Reports every run.

  python3 aggregate.py <node package copy>

Metrics are the paper's (experiments/paper_expansion_20260919/aggregate.metrics, unchanged): per pass mean request
TPS and pooled acceptance tau; a checkpoint's TPS is the mean over its timing passes (maps_full 3, others 1 = the
placement-table convention); x native = checkpoint TPS / mean same-campaign native TPS over 3 passes (Table 21
definition); per target the two subsets are averaged and both values are shown; HM = harmonic mean over the three
targets (Table 21). The dev sweep (selection.json) is reproduced as an appendix table. The paper's Table 21 values
(LR 1e-4, original E2 data) are shown beside the arms for reference only; they are not a comparison of equal data.

Amendment A3 (2026-11-08, README):  python3 aggregate.py --a3 <node package copy>  -> results_a3.json, results_a3.md
  Two tables: the original grid (identical to results.md) and the extended grid (primary). In the extended grid a cell
  whose selection changed to 3e-3 (selection_a3.json) uses its A3 test runs (both subsets) and x native against the A3
  same-campaign native (3 passes) of that target; every other cell keeps its original result. A fit that stopped on a
  non-finite loss is shown as such. The A3 dev comparison (incumbent re-measured vs 3e-3) is an appendix table.
"""
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import X, DOMAINS, ARMS, SWEEP_SUBSET, FINAL_SUBSET, A3_CAMPAIGN, run_id, read, write  # noqa: E402

sys.path.insert(0, str(X))
from aggregate import metrics  # noqa: E402

PAPER_ROWS = {'maps_full': 'Five per-stream maps', 'fusion_delta': 'Fused projection update', 'body_r128': 'Drafter-transformer LoRA',
              'maps_r128': 'Rank-128 whole maps'}


def load(src, key, campaign=None):
    j = read(src / 'evaluations' / key / 'part0.json')
    assert j['key'] == key and j['complete'] and not j['preflight'] and len(j['rows']) == 128
    assert j['contract']['case'].get('l1_campaign') == campaign, 'evaluation from another campaign'
    return metrics(j['rows'])


def native_of(src, plan, d, campaign=None):
    ps = [load(src, plan[f'native_{d}_p{p}']['keys'][0], campaign) for p in (0, 1, 2)]
    return dict(tps=st.mean(p['mean_request_tps'] for p in ps), passes=[p['mean_request_tps'] for p in ps],
                tau=st.mean(p['average_acceptance'] for p in ps))


def cell(src, plan, d, k, lr, native_tps, campaign=None):
    """One (arm, target) test cell exactly as main() computes it; a subset without a planned/completed run is None."""
    subs = {}
    for s in (SWEEP_SUBSET, FINAL_SUBSET):
        p = plan.get(run_id(d, s, k, lr), {})
        if 'keys' not in p:
            subs[s] = None; continue
        ms = [load(src, key, campaign) for key in p['keys']]
        tps = st.mean(m['mean_request_tps'] for m in ms)
        subs[s] = dict(tps=tps, tau=st.mean(m['average_acceptance'] for m in ms), passes=len(ms), x_native=tps / native_tps,
                       cap_hits=ms[0]['cap_hits'])
    ok = [v for v in subs.values() if v]
    return dict(lr=lr, campaign=campaign or 'original', subsets=subs, x_native=st.mean(v['x_native'] for v in ok) if ok else None,
                tau=st.mean(v['tau'] for v in ok) if ok else None,
                missing={s: plan.get(run_id(d, s, k, lr), {}).get('skipped', 'not planned') for s, v in subs.items() if v is None})


def main_a3(src):
    plan = read(HERE / 'validation/test_plan.json'); chosen = read(HERE / 'selection.json')['chosen']
    sa3 = read(HERE / 'selection_a3.json'); changed = {tuple(c) for c in sa3['changed']}
    plan3 = read(HERE / 'validation/a3_test_plan.json') if changed else {}
    native = {d: native_of(src, plan, d) for d in DOMAINS}
    native3 = {d: native_of(src, plan3, d, A3_CAMPAIGN) for d in DOMAINS if any(dd == d for _, dd in changed)}
    grids = {}
    for grid in ('original', 'extended'):
        res = grids[grid] = {}
        for a in ARMS:
            k = a['kind']; r = res[a['arm']] = dict(kind=k, params=a['params'], studies=a['studies'], targets={})
            for d in DOMAINS:
                if grid == 'extended' and (k, d) in changed:
                    r['targets'][d] = cell(src, plan3, d, k, '3e-3', native3[d]['tps'], A3_CAMPAIGN)
                elif chosen[k][d]:
                    r['targets'][d] = cell(src, plan, d, k, chosen[k][d], native[d]['tps'])
                else:
                    r['targets'][d] = dict(status='no selected configuration', x_native=None)
            xs = [r['targets'][d]['x_native'] for d in DOMAINS]
            r['hm'] = st.harmonic_mean(xs) if all(xs) else None
    write(HERE / 'results_a3.json', dict(native_original=native, native_a3=native3, changed=sorted(changed), grids=grids,
                                         selection_extended=sa3['chosen_extended']))
    head = '| Arm | Study | Params (M) | GSM8K | KiCad | NanoCoder | HM |'
    lines = ['# L1 Amendment A3 results (generated by aggregate.py --a3; every run reported)', '',
             f'Changed cells (3e-3 beat the re-measured incumbent on the A3 dev campaign): {sorted(changed) or "none"}.', '']
    for grid, title in (('extended', 'Extended grid {3e-5, 1e-4, 3e-4, 1e-3, 3e-3} (primary)'), ('original', 'Original grid {3e-5, 1e-4, 3e-4, 1e-3} (= results.md)')):
        lines += [f'## {title}', '', 'x native per target = mean over subsets 43/44 (both shown); HM over GSM8K, KiCad, NanoCoder.'
                  + (' * = A3 cell (A3 test runs, A3 same-campaign native).' if grid == 'extended' else ''), '', head, '|---|---|---:|---|---|---|---:|']
        for a in ARMS:
            r = grids[grid][a['arm']]; cells = []
            for d in DOMAINS:
                t = r['targets'][d]
                if 'subsets' not in t:
                    cells.append('--'); continue
                vals = [f"{v['x_native']:.3f}" if v else f"-- ({t['missing'].get(s)})" for s, v in t['subsets'].items()]
                star = '*' if t['campaign'] != 'original' else ''
                cells.append((f"{t['x_native']:.3f}{star}" if t['x_native'] else '--') + f" [{', '.join(vals)}] lr {t['lr']}"
                             + (f" tau {t['tau']:.2f}" if t['tau'] else ''))
            lines.append(f"| {a['arm']} | {'/'.join(a['studies'])} | {a['params'] / 1e6:.1f} | " + ' | '.join(cells)
                         + (f" | {r['hm']:.3f} |" if r['hm'] else ' | -- |'))
        lines.append('')
    lines += ['## Native (3 passes each)', '', '| Target | original campaign TPS | A3 campaign TPS |', '|---|---|---|']
    for d in DOMAINS:
        n, n3 = native[d], native3.get(d)
        lines.append(f"| {d} | {n['tps']:.2f} ({', '.join(f'{x:.1f}' for x in n['passes'])}) | "
                     + (f"{n3['tps']:.2f} ({', '.join(f'{x:.1f}' for x in n3['passes'])})" if n3 else 'not needed (no changed cell)') + ' |')
    lines += ['', '## A3 dev campaign (subset 43, 64 dev prompts, one pass, same campaign): TPS / tau', '',
              'Original-campaign dev values of the four grid LRs are repeated for reference; the decision uses only the A3 campaign.', '']
    for k, per in sa3['dev_table_a3'].items():
        for d, c in per.items():
            orig = sa3['dev_table_original'][k][d]
            a3 = '; '.join((f"{lr} {r['tps']:.1f}/{r['tau']:.2f}" if r['status'] == 'ok' else f"{lr} {r['status']}"
                            + (f" (last logged step {r['last_logged_step']}, loss {r['last_logged_loss']:.3f})" if 'last_logged_step' in r else ''))
                           for lr, r in c['rows'].items())
            lines.append(f"- {k} {d}: A3 [{a3}] -> {c['selected']}{' (changed)' if c['changed'] else ''}; original campaign: "
                         + '; '.join(f"{lr} {v['tps']:.1f}/{v['tau']:.2f}" if v.get('status') == 'ok' else f"{lr} {v.get('status')}" for lr, v in orig.items()))
    (HERE / 'results_a3.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:30]))


def main():
    src = Path(sys.argv[1])
    plan = read(HERE / 'validation/test_plan.json'); chosen = read(HERE / 'selection.json')['chosen']
    paper = read(HERE / 'data/reference/paper_placement.json')
    native = {}
    for d in DOMAINS:
        ps = [load(src, plan[f'native_{d}_p{p}']['keys'][0]) for p in (0, 1, 2)]
        native[d] = dict(tps=st.mean(p['mean_request_tps'] for p in ps), passes=[p['mean_request_tps'] for p in ps],
                         tau=st.mean(p['average_acceptance'] for p in ps), paper_tps=paper[d]['native_mean_request_tps'])
    res = {}
    for a in ARMS:
        k = a['kind']; r = res[a['arm']] = dict(kind=k, params=a['params'], studies=a['studies'], targets={})
        for d in DOMAINS:
            lr = chosen[k][d]
            if not lr:
                r['targets'][d] = dict(status='no selected configuration'); continue
            subs = {}
            for s in (SWEEP_SUBSET, FINAL_SUBSET):
                p = plan.get(run_id(d, s, k, lr), {})
                if 'keys' not in p:
                    subs[s] = None; continue
                ms = [load(src, key) for key in p['keys']]
                tps = st.mean(m['mean_request_tps'] for m in ms)
                subs[s] = dict(tps=tps, tau=st.mean(m['average_acceptance'] for m in ms), passes=len(ms), x_native=tps / native[d]['tps'],
                               cap_hits=ms[0]['cap_hits'])
            ok = [v for v in subs.values() if v]
            r['targets'][d] = dict(lr=lr, subsets=subs, x_native=st.mean(v['x_native'] for v in ok) if ok else None,
                                   tau=st.mean(v['tau'] for v in ok) if ok else None)
        xs = [r['targets'][d].get('x_native') for d in DOMAINS]
        r['hm'] = st.harmonic_mean(xs) if all(xs) else None
        if all(xs) and all(all(r['targets'][d]['subsets'].values()) for d in DOMAINS):
            r['hm_by_subset'] = [st.harmonic_mean([r['targets'][d]['subsets'][s]['x_native'] for d in DOMAINS]) for s in (SWEEP_SUBSET, FINAL_SUBSET)]
    write(HERE / 'results.json', dict(native=native, arms=res, selection=chosen))
    lines = ['# L1/L2/L3 results (generated by aggregate.py; every run reported)', '',
             'x native per target = mean over subsets 43/44 (both shown); HM over GSM8K, KiCad, NanoCoder. LR = dev-selected.', '',
             '| Arm | Study | Params (M) | GSM8K | KiCad | NanoCoder | HM | Table 21 HM (LR 1e-4, E2 data) |', '|---|---|---:|---|---|---|---:|---:|']
    for a in ARMS:
        r = res[a['arm']]
        cells = []
        for d in DOMAINS:
            t = r['targets'][d]
            if 'subsets' not in t:
                cells.append('--'); continue
            vals = [f"{v['x_native']:.3f}" if v else '--' for v in t['subsets'].values()]
            cells.append(f"{t['x_native']:.3f} [{', '.join(vals)}] lr {t['lr']} tau {t['tau']:.2f}")
        ph = ''
        if a['kind'] in PAPER_ROWS:
            ratios = [st.mean(paper[d]['rows'][f'4b_{d}_subset{s}_{a["kind"]}']['speedup'] for s in (43, 44)) for d in DOMAINS]
            ph = f'{st.harmonic_mean(ratios):.3f}'
        lines.append(f"| {a['arm']} | {'/'.join(a['studies'])} | {a['params'] / 1e6:.1f} | " + ' | '.join(cells) +
                     f" | {r['hm']:.3f} | {ph} |" if r['hm'] else f"| {a['arm']} | {'/'.join(a['studies'])} | {a['params'] / 1e6:.1f} | " + ' | '.join(cells) + f' | -- | {ph} |')
    lines += ['', '## Native (same campaign, 3 passes)', '', '| Target | TPS (passes) | tau | paper native TPS |', '|---|---|---:|---:|']
    for d in DOMAINS:
        n = native[d]
        lines.append(f"| {d} | {n['tps']:.2f} ({', '.join(f'{x:.1f}' for x in n['passes'])}) | {n['tau']:.3f} | {n['paper_tps']:.2f} |")
    sel = read(HERE / 'selection.json')
    lines += ['', '## Dev sweep (subset 43, 64 dev prompts, one pass): TPS / tau', '']
    for a in ARMS:
        for d in DOMAINS:
            row = sel['dev_table'][a['kind']][d]
            lines.append(f"- {a['arm']} {d}: " + '; '.join(f"{lr} {v['tps']:.1f}/{v['tau']:.2f}" if v.get('status') == 'ok' else f"{lr} {v['status']}"
                                                         for lr, v in row.items()) + f" -> {sel['chosen'][a['kind']][d]}")
    (HERE / 'results.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:16]))


if __name__ == '__main__':
    if sys.argv[1] == '--a3':
        main_a3(Path(sys.argv[2]))
    else:
        main()
