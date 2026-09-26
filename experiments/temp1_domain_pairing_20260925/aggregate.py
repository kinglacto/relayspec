#!/usr/bin/env python3
"""Summarize the temperature-1 domain-pairing runs (CPU only). Writes summary.json and prints both tables.

Usage: aggregate.py <evaluations dir> [<dir> ...]     (node08 and node09 copies; */part0.json below them)
Per arm and pass: mean request TPS (returned tokens / request seconds, averaged over the 128 requests, the
paper's TPS), pooled TPS, pooled acceptance length (sum of per-step accepted lengths incl. bonus / steps).
Per arm: mean and sample SD over its three passes.  Native reference per (pair, cohort): the three-pass mean of
this package's native arm, or of the reused Table-1 T=1 native passes (reused_natives.json).
Per fit: ratio = fit 3-pass mean TPS / native 3-pass mean TPS.  Per (pair, cohort, fit family): mean and sample
SD of the three per-fit ratios (as ICLR_v2 Table 2 / build_expansion.py do), mean fit TPS, mean acceptance.
Table 2 (T=1): Chat math fit and LiveCodeBench math fit are the existing Table 1 T=1 values
(paper_expansion_20260919/results/cross_checkpoint_progress.json); the other four columns come from this package.
Arms that fail full_audit*.json are reported but flagged (and excluded from the group means unless --include-flagged).
"""
import argparse, json, statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CROSS = ROOT / 'experiments/paper_expansion_20260919/results/cross_checkpoint_progress.json'


def stats(rows):
    acc = [x for r in rows for x in r['acceptance_lengths']]
    return dict(mean_tps=st.mean(len(r['output_ids']) / r['seconds'] for r in rows),
                pooled_tps=sum(len(r['output_ids']) for r in rows) / sum(r['seconds'] for r in rows),
                acceptance=sum(acc) / len(acc), output_tokens=sum(len(r['output_ids']) for r in rows),
                seconds=sum(r['seconds'] for r in rows))


def combine(passes):
    v = [p['mean_tps'] for p in passes.values()]
    return dict(n_passes=len(v), mean_tps=st.mean(v) if v else None, mean_tps_pass_sd=st.stdev(v) if len(v) > 1 else None,
                pooled_tps=st.mean(p['pooled_tps'] for p in passes.values()) if v else None,
                acceptance=st.mean(p['acceptance'] for p in passes.values()) if v else None, per_pass=passes)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dirs', nargs='+'); ap.add_argument('--include-flagged', action='store_true')
    ap.add_argument('--out', default=str(HERE / 'summary.json'))
    ap.add_argument('--passes', type=int, default=3, help='timing passes required per fit (2026-09-26: 1, pass 0 only)')
    a = ap.parse_args()
    plan = json.loads((HERE / 'plan.json').read_text())
    reused = json.loads((HERE / 'reused_natives.json').read_text())['references']
    audits = [json.loads(f.read_text()) for f in sorted(HERE.glob('full_audit*.json'))]
    audit_ok = {c['tag']: c['passed'] for x in audits for c in x['cases']}
    results = {}
    for d in a.dirs:
        for f in sorted(Path(d).rglob('part0.json')):
            j = json.loads(f.read_text()); c = j['contract']
            if j.get('preflight') or not j.get('complete') or len(j['rows']) != 128: continue
            if c['timing_pass'] >= a.passes: continue  # only the first --passes timing passes (pass 0 when --passes 1)
            for p in plan:
                if c['case'].get('pair') == p['pair'] and c['case']['eval'] == p['eval'] and c['method'] == p['method'] \
                        and c['checkpoint_sha'] == p['checkpoint_sha256_node'] and c['temperature'] == 1.0:
                    results.setdefault(p['tag'], {})[c['timing_pass']] = (j, stats(j['rows']))
    arms = {}
    for p in plan:
        got = results.get(p['tag'], {})
        s = combine({r: v[1] for r, v in sorted(got.items())})
        s.update(tag=p['tag'], pair=p['pair'], cohort=p['cohort'], kind=p['kind'], label=p['label'], group=p['group'],
                 checkpoint_sha=p['checkpoint_sha256_node'], audit_passed=audit_ok.get(p['tag']),
                 job_ids={r: v[0].get('job_id') for r, v in got.items()})
        s['outputs'] = {x['id']: x['output_ids'] for x in got[min(got)][0]['rows']} if got else None
        arms[p['tag']] = s
    natives = {}
    for p in plan:
        if p['method'] == 'native': natives[(p['pair'], p['cohort'])] = dict(arms[p['tag']], source='this package (3 new passes)')
    for k, v in reused.items():
        pair, cohort = k.split('/')
        if (pair, cohort) in natives or not v['reusable']: continue
        passes, outs = {}, None
        for r, info in v['passes'].items():
            rows = json.loads((ROOT / info['file']).read_text())['rows']; passes[int(r)] = stats(rows)
            outs = outs or {x['id']: x['output_ids'] for x in rows}
        natives[(pair, cohort)] = dict(combine(passes), outputs=outs, audit_passed=True,
                                       source='Table 1 T=1 native passes (reused; jobs ' + ','.join(str(i['job_id']) for i in v['passes'].values()) + ')')
    fams = {('codealpaca', 'indomain'): 'CodeAlpaca in-domain (A)', ('chat', 'indomain'): 'Chat in-domain (A)',
            ('codealpaca', 'numina'): 'CodeAlpaca NuminaMath fit (B)', ('lcb', 'codefit'): 'LiveCodeBench CodeAlpaca fit (B)'}
    groups = []
    for pair in ('T1', 'T2', 'T4'):
        for (cohort, kind), name in fams.items():
            nat = natives.get((pair, cohort), {})
            fits = []
            for p in plan:
                if p['pair'] == pair and p['cohort'] == cohort and p['kind'] == kind:
                    s = arms[p['tag']]
                    ratio = s['mean_tps'] / nat['mean_tps'] if s['mean_tps'] and nat.get('mean_tps') else None
                    same = sum(nat['outputs'][i] == o for i, o in s['outputs'].items()) if s['outputs'] and nat.get('outputs') else None
                    fits.append(dict(tag=p['tag'], fit=p['label'], checkpoint_sha=p['checkpoint_sha256_node'], n_passes=s['n_passes'],
                                     tps=s['mean_tps'], tps_pass_sd=s['mean_tps_pass_sd'], ratio=ratio, acceptance=s['acceptance'],
                                     outputs_equal_native=same, audit_passed=s['audit_passed']))
            use = [x for x in fits if x['ratio'] is not None and x['n_passes'] == a.passes and (x['audit_passed'] or a.include_flagged)]
            r = [x['ratio'] for x in use]
            groups.append(dict(pair=pair, cohort=cohort, family=kind, name=name, native_source=nat.get('source'),
                               native_tps=nat.get('mean_tps'), native_tps_pass_sd=nat.get('mean_tps_pass_sd'),
                               native_passes=nat.get('n_passes'), native_acceptance=nat.get('acceptance'), native_audit_passed=nat.get('audit_passed'),
                               n_fits_used=len(use), ratio_mean=st.mean(r) if r else None, ratio_sd=st.stdev(r) if len(r) > 1 else None,
                               fit_tps_mean=st.mean(x['tps'] for x in use) if use else None,
                               acceptance_mean=st.mean(x['acceptance'] for x in use) if use else None, fits=fits))
    cross = {(c['pair'], c['task']): c for c in json.loads(CROSS.read_text())['complete_cases'] if c['temperature'] == 1}
    g = {(x['pair'], x['cohort'], x['family']): x for x in groups}
    table2 = []
    for pair in ('T1', 'T2', 'T4'):
        cc, cl = cross[(pair, 'chat')], cross[(pair, 'code')]
        table2.append(dict(pair=pair,
                           chat_math_fit=(cc['mean_speedup_vs_native'], cc['training_subset_sd_speedup']),
                           chat_in_domain=(g[(pair, 'chat', 'indomain')]['ratio_mean'], g[(pair, 'chat', 'indomain')]['ratio_sd']),
                           codealpaca_math_fit=(g[(pair, 'codealpaca', 'numina')]['ratio_mean'], g[(pair, 'codealpaca', 'numina')]['ratio_sd']),
                           codealpaca_in_domain=(g[(pair, 'codealpaca', 'indomain')]['ratio_mean'], g[(pair, 'codealpaca', 'indomain')]['ratio_sd']),
                           lcb_math_fit=(cl['mean_speedup_vs_native'], cl['training_subset_sd_speedup']),
                           lcb_code_fit=(g[(pair, 'lcb', 'codefit')]['ratio_mean'], g[(pair, 'lcb', 'codefit')]['ratio_sd']),
                           note='T4 Chat math fit (Table 1) is measured on the Table-1 Llama rendering (earlier template date); '
                                'T4 Chat in-domain on the in-domain study rendering, each against its own native.' if pair == 'T4' else ''))
    for s in arms.values(): s.pop('outputs', None)
    out = dict(temperature=1, arms=list(arms.values()), natives={f'{k[0]}/{k[1]}': {kk: vv for kk, vv in v.items() if kk != 'outputs'} for k, v in natives.items()},
               groups=groups, table2_t1=table2)
    Path(a.out).write_text(json.dumps(out, indent=1) + '\n')
    f = lambda v, d=3: '-' if v is None else f'{v:.{d}f}'
    pm = lambda t: f'{f(t[0])}±{f(t[1])}'
    print('T=1 counterpart of Table 2 (x native, mean±SD over three fits)')
    print(f"{'pair':<5}{'Chat math':>14}{'Chat in-dom':>14}{'CA math':>14}{'CA in-dom':>14}{'LCB math':>14}{'LCB code':>14}")
    for t in table2:
        print(f"{t['pair']:<5}" + ''.join(f'{pm(t[k]):>14}' for k in ['chat_math_fit', 'chat_in_domain', 'codealpaca_math_fit', 'codealpaca_in_domain', 'lcb_math_fit', 'lcb_code_fit']))
    print('\nPer pair / cohort / fit family')
    for x in groups:
        print(f"{x['pair']} {x['name']:<34} native {f(x['native_tps'], 2)} (pass SD {f(x['native_tps_pass_sd'], 2)}, tau {f(x['native_acceptance'])}; {x['native_source']})"
              f"  fits {x['n_fits_used']}/3  ratio {f(x['ratio_mean'])}±{f(x['ratio_sd'])}  tau {f(x['acceptance_mean'])}")
        for y in x['fits']:
            print(f"     {y['fit']:<18} passes {y['n_passes']}  TPS {f(y['tps'], 2)} (pass SD {f(y['tps_pass_sd'], 2)})  x native {f(y['ratio'])}"
                  f"  tau {f(y['acceptance'])}  same outputs {y['outputs_equal_native']}/128  audit {y['audit_passed']}")


if __name__ == '__main__':
    main()
