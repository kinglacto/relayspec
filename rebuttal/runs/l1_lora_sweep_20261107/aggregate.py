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

Amendment A5 (2026-11-09, README):  python3 aggregate.py --a5 <node package copy>  -> results_a5.json, results_a5.md
  Same-GPU re-measurement (validation/a5_test_plan.json): every evaluation (TPS, tau, x native against the native of the
  same pass in the same job, GPU UUID from a5_gpu/*.log, job id); per checkpoint the 3-pass mean of the per-pass
  x native; per target the mean over subsets 43/44; HM over the three targets for maps_full and fusion_delta; tau parity
  against every earlier evaluation of the same checkpoint/native; beside the current rebuttal and A4 numbers
  (results_a4.json). main(), --a3 and --a4 never read A5 evaluations (campaign 'a5').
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


def a5_gpu_logs(src):
    """Parse a5_gpu/<job name>_<job id>.log: per job, the UUIDs of the CUDA_VISIBLE_DEVICES GPU at every checkpoint of the
    log (start, before each evaluation, end), the UUIDs torch saw, all GPUs nvidia-smi listed, and the evaluation rcs."""
    import re
    jobs = {}
    for f in sorted((src / 'a5_gpu').glob('*.log')):
        m = re.match(r'(a5test_\w+?)_(\d+)\.log$', f.name)
        if not m:
            continue
        j = jobs.setdefault(m.group(2), dict(job_name=m.group(1), log=f.name, marks=[], torch=[], listed=set(), names=set(), max_sm=set(),
                                             cvd=set(), host=set(), rcs={}, finished=None))
        mark, section = None, None
        for line in f.read_text().splitlines():
            if line.startswith('### torch'):
                section = 'torch'; continue
            if line.startswith('### done'):
                t = line.split()[2]; j['rcs'][t] = int(line.rsplit('rc=', 1)[1]); continue
            if line.startswith('### A5 job finished'):
                j['finished'] = line.rsplit('FAILED=', 1)[1]; continue
            if line.startswith('### '):
                mark = line[4:].split(' 20')[0]; section = 'all'
                cv = re.search(r'CUDA_VISIBLE_DEVICES=(\S+)', line); h = re.search(r'host=(\S+)', line)
                j['cvd'].add(cv.group(1) if cv else None); j['host'].add(h.group(1) if h else None); continue
            if line.startswith('# -i'):
                section = 'one'; continue
            if line.startswith('TORCH_DEVICE'):
                j['torch'].append(line.split(' uuid ', 1)[1].strip().removeprefix('GPU-')); continue
            parts = [x.strip() for x in line.split(',')]
            if len(parts) == 4 and parts[1].startswith('GPU-'):
                if section == 'one':
                    j['marks'].append((mark, parts[1].removeprefix('GPU-'))); j['names'].add(parts[2]); j['max_sm'].add(parts[3])
                elif section == 'all':
                    j['listed'].add(parts[1].removeprefix('GPU-'))
    for j in jobs.values():
        u = {x for _, x in j['marks']}
        j['uuid'] = u.pop() if len(u) == 1 else None
        j['same_gpu'] = bool(j['uuid']) and set(j['torch']) <= {j['uuid']} and len(j['torch']) >= 1 and \
            [m for m, _ in j['marks']][:1] == ['start'] and [m for m, _ in j['marks']][-1:] == ['end']
        j['listed'] = sorted(j['listed']); j['names'] = sorted(j['names']); j['max_sm'] = sorted(j['max_sm'])
        j['cvd'] = sorted(map(str, j['cvd'])); j['host'] = sorted(map(str, j['host']))
    return jobs


def main_a5(src):
    """Amendment A5 report (README A5 'Analysis', fixed before any output)."""
    plan = read(HERE / 'validation/a5_test_plan.json')
    A5_LR = {k: {v['domain']: v['lr'] for v in plan.values() if v.get('kind') == k} for k in ('maps_full', 'fusion_delta')}
    gpus = a5_gpu_logs(src)
    f3 = lambda v: f'{v:.3f}' if v is not None else '--'  # noqa: E731
    f1 = lambda v: f'{v:.1f}' if v is not None else '--'  # noqa: E731
    ev, missing = {}, []
    for name, v in plan.items():
        for p, key in zip(v['passes'], v['keys']):
            f = src / 'evaluations' / key / 'part0.json'
            x = dict(source=name, domain=v['domain'], method=v['method'], kind=v.get('kind'), subset=v.get('subset'), timing_pass=p, key=key)
            ev[(name, p)] = x
            if not f.exists():
                x['status'] = 'missing'; missing.append((name, p, 'missing')); continue
            j = read(f)
            if not j.get('complete'):
                x.update(status='incomplete', rows_done=len(j['rows'])); missing.append((name, p, f"incomplete {len(j['rows'])}/128")); continue
            m = load(src, key, 'a5')
            g = gpus.get(str(j.get('job_id')), {})
            x.update(status='ok', tps=m['mean_request_tps'], tau=m['average_acceptance'], cap_hits=m['cap_hits'], job_id=j.get('job_id'),
                     gpu_name=j.get('gpu_name'), gpu_uuid=g.get('uuid'))
    # x native: same pass, same job
    for (name, p), x in ev.items():
        if x['status'] != 'ok' or x['method'] == 'native':
            continue
        n = ev.get((f"native_{x['domain']}", p), {})
        if n.get('status') == 'ok':
            x['x_native'] = x['tps'] / n['tps']; x['native_same_job'] = n['job_id'] == x['job_id']
    # tau parity against every earlier evaluation of the same checkpoint/native
    parity, mismatches = {}, []
    for name, v in plan.items():
        ref = []
        for e in v['earlier_keys']:
            f = src / 'evaluations' / e['key'] / 'part0.json'
            if f.exists() and read(f).get('complete'):
                ref.append(dict(e, tau=metrics(read(f)['rows'])['average_acceptance']))
        taus = {r['tau'] for r in ref}
        a5t = [ev[(name, p)].get('tau') for p in v['passes']]
        ok = len(taus) == 1 and all(t is not None and t == next(iter(taus)) for t in a5t)
        parity[name] = dict(earlier=ref, earlier_taus=sorted(taus), a5_taus=a5t, identical=ok)
        if not ok:
            mismatches.append(name)
    # per checkpoint, per target/arm, HM
    ck = {}
    for name, v in plan.items():
        if v['method'] != 'mapped':
            continue
        xs = [ev[(name, p)] for p in v['passes']]
        good = [x for x in xs if x.get('x_native') is not None]
        nat = [ev.get((f"native_{v['domain']}", x['timing_pass']), {}) for x in good]
        ck[name] = dict(domain=v['domain'], kind=v['kind'], subset=v['subset'], lr=v['lr'], passes_ok=len(good),
                        x_native=st.mean(x['x_native'] for x in good) if len(good) == 3 else None,
                        per_pass=[x.get('x_native') for x in xs], tps=st.mean(x['tps'] for x in good) if good else None,
                        tau=st.mean(x['tau'] for x in good) if good else None,
                        ratio_of_means=(st.mean(x['tps'] for x in good) / st.mean(n['tps'] for n in nat)) if len(good) == 3 else None)
    arms = {}
    for k in ('maps_full', 'fusion_delta'):
        per = {}
        for d in DOMAINS:
            subs = {s: next((c for c in ck.values() if c['kind'] == k and c['domain'] == d and c['subset'] == s), None) for s in (SWEEP_SUBSET, FINAL_SUBSET)}
            xs = [c['x_native'] if c else None for c in subs.values()]
            rm = [c['ratio_of_means'] if c else None for c in subs.values()]
            per[d] = dict(lr=next(iter(subs.values()))['lr'] if subs[SWEEP_SUBSET] else None, subsets=xs,
                          x_native=st.mean(xs) if all(x is not None for x in xs) else None,
                          ratio_of_means=st.mean(rm) if all(x is not None for x in rm) else None,
                          per_pass=[st.mean(c['per_pass'][i] for c in subs.values()) if all(c and c['per_pass'][i] is not None for c in subs.values()) else None
                                    for i in range(3)])
        vals = [per[d]['x_native'] for d in DOMAINS]
        arms[k] = dict(targets=per, hm=st.harmonic_mean(vals) if all(x is not None for x in vals) else None,
                       hm_ratio_of_means=st.harmonic_mean([per[d]['ratio_of_means'] for d in DOMAINS]) if all(per[d]['ratio_of_means'] for d in DOMAINS) else None,
                       hm_per_pass=[st.harmonic_mean([per[d]['per_pass'][i] for d in DOMAINS]) if all(per[d]['per_pass'][i] for d in DOMAINS) else None for i in range(3)])
    # post-hoc (added after the math job, labelled as such in the report): head-to-head fusion_delta TPS / maps_full TPS of
    # the same subset, same pass, same job -- independent of the native's run-to-run spread
    h2h = {}
    for d in DOMAINS:
        rows = []
        for s_ in (SWEEP_SUBSET, FINAL_SUBSET):
            for p in (0, 1, 2):
                a = ev.get((run_id(d, s_, 'maps_full', A5_LR['maps_full'][d]), p), {}); b = ev.get((run_id(d, s_, 'fusion_delta', A5_LR['fusion_delta'][d]), p), {})
                rows.append(b['tps'] / a['tps'] if a.get('status') == b.get('status') == 'ok' else None)
        nat = [ev.get((f'native_{d}', p), {}).get('tps') for p in (0, 1, 2)]
        h2h[d] = dict(per_subset_pass=rows, mean=st.mean(rows) if all(r is not None for r in rows) else None,
                      native_tps=nat, native_spread=(max(nat) / min(nat) - 1) if all(nat) else None)
    a4 = read(HERE / 'results_a4.json')['hm']['extended']
    ref = {'Current rebuttal: maps_full (3 passes, 2026-11-07/08)': a4['maps_full'],
           'Current rebuttal: fusion_delta (pass 0, 2026-11-07/08)': a4['fusion_delta']['pass0'],
           'A4: fusion_delta (3 passes: pass 0 + A4 passes 1-2 on 2026-11-09)': a4['fusion_delta']['all']}
    jobs_by_domain = {}
    for x in ev.values():
        if x['status'] == 'ok':
            jobs_by_domain.setdefault(x['domain'], set()).add(str(x['job_id']))
    write(HERE / 'results_a5.json', dict(evaluations=[dict(x) for x in ev.values()], checkpoints=ck, arms=arms, tau_parity=parity,
                                         tau_mismatches=mismatches, gpu_jobs=gpus, jobs_by_domain={d: sorted(v) for d, v in jobs_by_domain.items()},
                                         missing=missing, reference=ref, head_to_head_posthoc=h2h))
    L = ['# L1 Amendment A5: same-GPU re-measurement of maps_full vs fusion_delta (generated by aggregate.py --a5; every evaluation reported)', '',
         'One Slurm job per target on node08, 1 GPU; inside the job, per pass: native, maps_full s43, maps_full s44, fusion_delta s43, '
         'fusion_delta s44 (passes 0, 1, 2). x native = TPS / native TPS of the same pass in the same job. Per checkpoint: 3-pass mean of '
         'the per-pass x native; per target: mean over subsets 43/44 [s43, s44]; HM over GSM8K, KiCad, NanoCoder.', '',
         '## Same-GPU record (a5_gpu/*.log)', '', '| Job | Target job name | Host | CUDA_VISIBLE_DEVICES | GPU UUID (every mark) | Marks | torch UUID(s) | GPU | Max SM clock | Same GPU throughout | Exit |',
         '|---|---|---|---|---|---:|---|---|---|---|---|']
    for jid, g in sorted(gpus.items()):
        L.append(f"| {jid} | {g['job_name']} | {', '.join(g['host'])} | {', '.join(g['cvd'])} | {g['uuid'] or 'SEVERAL: ' + ', '.join(sorted({u for _, u in g['marks']}))} "
                 f"| {len(g['marks'])} | {', '.join(sorted(set(g['torch']))) or '--'} | {', '.join(g['names'])} | {', '.join(g['max_sm'])} "
                 f"| {'yes' if g['same_gpu'] else 'NO'} | {'FAILED=' + str(g['finished']) if g['finished'] is not None else 'not finished'} |")
    L += ['', f"Evaluations per target ran in jobs: {', '.join(f'{d} {sorted(v)}' for d, v in sorted(jobs_by_domain.items()))}.", '',
          '## Tuned comparison (x native; mean over subsets [s43, s44])', '',
          '| Arm / measurement | GSM8K | KiCad | NanoCoder | HM |', '|---|---|---|---|---:|']
    for k in ('maps_full', 'fusion_delta'):
        a = arms[k]
        L.append(f'| **A5 {k}** (same GPU, 3 passes) | ' + ' | '.join(
            f"{f3(a['targets'][d]['x_native'])} [{', '.join(f3(x) for x in a['targets'][d]['subsets'])}] lr {a['targets'][d]['lr']}" for d in DOMAINS)
            + f" | {f3(a['hm'])} |")
    for label, r in ref.items():
        L.append(f'| {label} | ' + ' | '.join(f3(r['targets'][d]) for d in DOMAINS) + f" | {f3(r['hm'])} |")
    L += ['', '## Per pass (x native, mean over subsets; HM)', '', '| Arm | Pass | GSM8K | KiCad | NanoCoder | HM |', '|---|---:|---:|---:|---:|---:|']
    for k in ('maps_full', 'fusion_delta'):
        for i in range(3):
            L.append(f'| {k} | {i} | ' + ' | '.join(f3(arms[k]['targets'][d]['per_pass'][i]) for d in DOMAINS) + f" | {f3(arms[k]['hm_per_pass'][i])} |")
    L += ['', '## Head-to-head on the same GPU (post hoc, added after the math job: not in the A5 pre-registration)', '',
          'fusion_delta TPS / maps_full TPS of the same subset in the same pass of the same job (6 ratios per target: subsets 43/44 x passes 0-2). '
          'It does not use the native, whose TPS spread within each job is shown beside it.', '',
          '| Target | fusion_delta / maps_full TPS (mean of 6) | s43 p0 / p1 / p2 | s44 p0 / p1 / p2 | Native TPS p0 / p1 / p2 | Native spread (max/min - 1) |',
          '|---|---:|---|---|---|---:|']
    for d in DOMAINS:
        h = h2h[d]; r = h['per_subset_pass']
        spread = f"{100 * h['native_spread']:.1f}%" if h['native_spread'] is not None else '--'
        L.append(f"| {d} | {f3(h['mean'])} | {' / '.join(f3(x) for x in r[:3])} | {' / '.join(f3(x) for x in r[3:])} "
                 f"| {' / '.join(f1(x) for x in h['native_tps'])} | {spread} |")
    L += ['', '## Per checkpoint', '', '| Checkpoint | 3-pass x native | Pass 0 / 1 / 2 | Mean TPS | tau |', '|---|---:|---|---:|---:|']
    for name, c in ck.items():
        L.append(f"| {name[3:]} | {f3(c['x_native'])} | {' / '.join(f3(x) for x in c['per_pass'])} | {f1(c['tps'])} | {f3(c['tau'])} |")
    L += ['', '## Every evaluation', '', '| Target | Source | Pass | Status | TPS | tau | x native | tau parity | Slurm job | GPU UUID |', '|---|---|---:|---|---:|---:|---:|---|---|---|']
    for name, v in plan.items():
        for p in v['passes']:
            x = ev[(name, p)]
            L.append(f"| {v['domain']} | {name if v['method'] == 'native' else name[3:]} | {p} | {x['status']}" + (f" ({x['rows_done']}/128)" if 'rows_done' in x else '')
                     + f" | {f1(x.get('tps'))} | {f3(x.get('tau'))} | {f3(x.get('x_native')) if v['method'] == 'mapped' else '(native)'} "
                     f"| {'identical' if parity[name]['identical'] else 'MISMATCH'} | {x.get('job_id', '--')} | {x.get('gpu_uuid') or '--'} |")
    L += ['', '## tau parity (deterministic greedy: A5 tau must equal every earlier tau of the same checkpoint/native)', '',
          '| Source | Earlier evaluations found | Earlier tau(s) | A5 tau (p0, p1, p2) | Verdict |', '|---|---:|---|---|---|']
    for name, r in parity.items():
        L.append(f"| {name} | {len(r['earlier'])} | {', '.join(f'{t:.6f}' for t in r['earlier_taus'])} | {', '.join(f'{t:.6f}' if t is not None else '--' for t in r['a5_taus'])} "
                 f"| {'identical' if r['identical'] else '**MISMATCH**'} |")
    L += ['', f"tau mismatches: {mismatches or 'none'}.", f"Missing, incomplete or failed evaluations: {missing or 'none'}."]
    (HERE / 'results_a5.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L[:40]))


if __name__ == '__main__':
    if sys.argv[1] == '--a5':
        main_a5(Path(sys.argv[2]))
    elif sys.argv[1] == '--a3':
        main_a3(Path(sys.argv[2]))
    elif sys.argv[1] == '--a4':
        main_a4(Path(sys.argv[2]))
    else:
        main()
