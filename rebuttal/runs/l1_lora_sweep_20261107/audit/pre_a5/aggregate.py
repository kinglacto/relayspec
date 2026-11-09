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

Amendment A4 (2026-11-09, README): a fusion_delta test checkpoint listed in validation/a4_test_plan.json averages its
pass 0 with every completed A4 pass (1, 2) of the same campaign, in main() and in --a3 (both grids). A missing or
incomplete A4 pass is left out and listed by --a4. With no A4 output available, both outputs are exactly the pre-A4
ones.
  python3 aggregate.py --a4 <node package copy>  -> results_a4.json, results_a4.md: per-pass values, the day split
  (pass 0 vs passes 1-2) and the fusion_delta HM three ways (pass 0 only / passes 1-2 only / all), beside maps_full.
"""
import datetime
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


def a4_plan():
    f = HERE / 'validation/a4_test_plan.json'
    return read(f) if f.exists() else {}


def a4_keys(src, rid, campaign=None):
    """Amendment A4: keys of the completed extra timing passes of this checkpoint (same campaign), in pass order."""
    v = a4_plan().get(rid)
    if not v or v['campaign'] != (campaign or 'original'):
        return []
    done = []
    for key in v['keys']:
        f = src / 'evaluations' / key / 'part0.json'
        if f.exists() and read(f).get('complete'):
            done.append(key)
    return done


def a4_note(src, res):
    """One line under a results table (res: arm -> targets) when any A4 pass was averaged into one of its checkpoints;
    nothing before A4 outputs exist."""
    used = {run_id(d, s, r['kind'], t['lr']) for r in res.values() for d, t in r['targets'].items() if t.get('lr') for s in (SWEEP_SUBSET, FINAL_SUBSET)}
    n = {rid: 1 + len(a4_keys(src, rid, A3_CAMPAIGN if v['campaign'] == 'a3' else None)) for rid, v in a4_plan().items() if rid in used}
    if not any(x > 1 for x in n.values()):
        return []
    return ['', f"Amendment A4: each fusion_delta test checkpoint is the mean of its timing passes ({min(n.values())}-{max(n.values())} "
                'per checkpoint; pass 0 from its campaign, passes 1-2 on a later day; natives reused). Per-pass values and the day '
                'split: results_a4.md.']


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
        ms = [load(src, key, campaign) for key in p['keys'] + a4_keys(src, run_id(d, s, k, lr), campaign)]   # + Amendment A4 passes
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
        lines += a4_note(src, grids[grid]) + ['']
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
                ms = [load(src, key) for key in p['keys'] + a4_keys(src, run_id(d, s, k, lr))]   # + Amendment A4 passes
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
    lines += a4_note(src, res)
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


def main_a4(src):
    """Amendment A4 report: every timing pass of the 8 fusion_delta checkpoints, the day split (pass 0 vs passes 1-2)
    and the fusion_delta HM three ways beside the maps_full HM (3 passes), for both grids."""
    a4 = a4_plan()
    assert a4, 'validation/a4_test_plan.json missing (audit_evals.py --stage a4)'
    plans = {'original': read(HERE / 'validation/test_plan.json'), 'a3': read(HERE / 'validation/a3_test_plan.json')}
    camp = lambda c: A3_CAMPAIGN if c == 'a3' else None  # noqa: E731
    mean = lambda xs, f: st.mean(x[f] for x in xs) if xs else None  # noqa: E731
    natives, rows = {c: {} for c in plans}, {}
    for rid, v in sorted(a4.items()):
        c, d = v['campaign'], v['domain']
        if d not in natives[c]:
            natives[c][d] = native_of(src, plans[c], d, camp(c))
        nat = natives[c][d]['tps']; passes = []
        for p, key in [(0, v['pass0_key'])] + list(zip(v['passes'], v['keys'])):
            x = dict(timing_pass=p, key=key); passes.append(x)
            f = src / 'evaluations' / key / 'part0.json'
            if not f.exists():
                x['status'] = 'missing'; continue
            j = read(f)
            if not j.get('complete'):
                x.update(status='incomplete', rows_done=len(j['rows'])); continue
            m = load(src, key, camp(c))
            x.update(status='ok', tps=m['mean_request_tps'], tau=m['average_acceptance'], x_native=m['mean_request_tps'] / nat,
                     cap_hits=m['cap_hits'], job_id=j.get('job_id'), file_day=datetime.date.fromtimestamp(f.stat().st_mtime).isoformat())
        ok = [x for x in passes if x['status'] == 'ok']
        day1, day2 = [x for x in ok if x['timing_pass'] == 0], [x for x in ok if x['timing_pass'] != 0]
        rows[rid] = dict(campaign=c, domain=d, lr=v['lr'], native_tps=nat, passes=passes, passes_ok=len(ok),
                         **{f'{name}_{f}': mean(xs, f) for name, xs in (('pass0', day1), ('passes12', day2), ('all', ok)) for f in ('tps', 'x_native')},
                         day_change=(mean(day2, 'tps') / mean(day1, 'tps') - 1) if day1 and day2 else None)
    # fusion_delta per grid, three ways; maps_full (3 passes, unchanged) for reference
    chosen = read(HERE / 'selection.json')['chosen']; changed = {tuple(x) for x in read(HERE / 'selection_a3.json')['changed']}
    hm = {}
    for grid in ('original', 'extended'):
        g = hm[grid] = dict(fusion_delta={}, maps_full={})
        for way in ('pass0', 'passes12', 'all'):
            per = {}
            for d in DOMAINS:
                lr = '3e-3' if grid == 'extended' and ('fusion_delta', d) in changed else chosen['fusion_delta'][d]
                xs = [rows.get(run_id(d, s, 'fusion_delta', lr), {}).get(f'{way}_x_native') for s in (SWEEP_SUBSET, FINAL_SUBSET)]
                per[d] = st.mean(xs) if all(xs) else None
            g['fusion_delta'][way] = dict(targets=per, hm=st.harmonic_mean(list(per.values())) if all(per.values()) else None)
        per = {}
        for d in DOMAINS:
            if grid == 'extended' and ('maps_full', d) in changed:
                per[d] = cell(src, plans['a3'], d, 'maps_full', '3e-3', native_of(src, plans['a3'], d, A3_CAMPAIGN)['tps'], A3_CAMPAIGN)['x_native']
            else:
                per[d] = cell(src, plans['original'], d, 'maps_full', chosen['maps_full'][d], native_of(src, plans['original'], d)['tps'])['x_native']
        g['maps_full'] = dict(targets=per, hm=st.harmonic_mean(list(per.values())) if all(per.values()) else None)
    write(HERE / 'results_a4.json', dict(checkpoints=rows, natives=natives, hm=hm))
    f3 = lambda v: f'{v:.3f}' if v is not None else '--'  # noqa: E731
    f1 = lambda v: f'{v:.1f}' if v is not None else '--'  # noqa: E731
    lines = ['# L1 Amendment A4: fusion_delta timing passes (generated by aggregate.py --a4; every pass reported)', '',
             'Pass 0 ran in its campaign (original 2026-11-07, A3 2026-11-08) together with the natives and the maps_full passes; '
             'passes 1-2 are the A4 passes, run on a later day. x native uses the 3 reused native passes of the same campaign. '
             'Day change = mean TPS of passes 1-2 / TPS of pass 0 - 1. File day = mtime of part0.json in the copy (rsync -a keeps the node time).', '',
             '## Every pass', '', '| Checkpoint | Campaign | Pass | Status | TPS | tau | x native | Slurm job | File day |', '|---|---|---:|---|---:|---:|---:|---|---|']
    for rid, r in rows.items():
        for x in r['passes']:
            lines.append(f"| {rid[3:]} | {r['campaign']} | {x['timing_pass']} | {x['status']}" + (f" ({x['rows_done']}/128)" if 'rows_done' in x else '')
                         + f" | {f1(x.get('tps'))} | {f3(x.get('tau'))} | {f3(x.get('x_native'))} | {x.get('job_id', '--')} | {x.get('file_day', '--')} |")
    lines += ['', '## Day split per checkpoint', '', '| Checkpoint | Campaign | Pass 0 TPS (x native) | Passes 1-2 TPS (x native) | Day change | All passes TPS (x native) | Passes |',
              '|---|---|---|---|---:|---|---:|']
    for rid, r in rows.items():
        dc = f"{100 * r['day_change']:+.2f}%" if r['day_change'] is not None else '--'
        lines.append(f"| {rid[3:]} | {r['campaign']} | {f1(r['pass0_tps'])} ({f3(r['pass0_x_native'])}) | {f1(r['passes12_tps'])} ({f3(r['passes12_x_native'])}) "
                     f"| {dc} | {f1(r['all_tps'])} ({f3(r['all_x_native'])}) | {r['passes_ok']} |")
    lines += ['', '## fusion_delta vs maps_full (x native per target = mean over subsets 43/44; HM over GSM8K, KiCad, NanoCoder)', '',
              '| Grid | Arm / passes | GSM8K | KiCad | NanoCoder | HM |', '|---|---|---:|---:|---:|---:|']
    for grid in ('extended', 'original'):
        g = hm[grid]
        for way, label in (('pass0', 'fusion_delta, pass 0 only (pre-A4 value)'), ('passes12', 'fusion_delta, passes 1-2 only'),
                           ('all', 'fusion_delta, all passes (reported)')):
            t = g['fusion_delta'][way]
            lines.append(f"| {grid} | {label} | " + ' | '.join(f3(t['targets'][d]) for d in DOMAINS) + f" | {f3(t['hm'])} |")
        lines.append(f"| {grid} | maps_full, 3 passes | " + ' | '.join(f3(g['maps_full']['targets'][d]) for d in DOMAINS) + f" | {f3(g['maps_full']['hm'])} |")
    missing = [(rid[3:], x['timing_pass'], x['status']) for rid, r in rows.items() for x in r['passes'] if x['status'] != 'ok']
    lines += ['', f'Missing or incomplete passes: {missing or "none"}.']
    (HERE / 'results_a4.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    if sys.argv[1] == '--a3':
        main_a3(Path(sys.argv[2]))
    elif sys.argv[1] == '--a4':
        main_a4(Path(sys.argv[2]))
    else:
        main()
