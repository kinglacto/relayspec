#!/usr/bin/env python3
"""A4 (user request): x native for X6's 3-seed dev records (local, CPU).

X6 records: evaluations/<key>/part0.json of both/fused x seeds 42/43/44 (keys: audit/eval_preflight_audit.json; seed 42 on node09,
seeds 43/44 on node08), 32 prompts per task (rows[0::4]), canonical evaluator, greedy, cap 2,048, timing pass 0.
Native: x6s_eval.py --native on the same 4 x 32 prompts, one run per node (keys: audit/x6s_keys.jsonl).
Throughput = mean over prompts of output tokens / request seconds (paper aggregate.metrics 'mean_request_tps'; the paper's
tps_ratio_vs_native); pooled tokens/seconds also reported. x native per task = mapped / native on the SAME node; HM over tasks.
Welch t-test (scipy.stats.ttest_ind, equal_var=False) both vs fused over the 3 seeds.

  x6_native.py <node_copy>   -> prints markdown + writes x6b/x6_native.json (refuses to overwrite)
"""
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

PKG = Path(__file__).resolve().parent
TASKS = ('math', 'gsm', 'code', 'chat')
TN = {'math': 'MATH', 'gsm': 'GSM8K', 'code': 'Code', 'chat': 'Chat'}


def metrics(d):
    rows = d['rows']
    if not d['complete']:
        return None   # in progress
    assert len(rows) == 32 and d['workers'] == 4 and d['worker'] == 0
    acc = [v for r in rows for v in r['acceptance_lengths']]
    return dict(tau=sum(acc) / len(acc), tps=st.mean(len(r['output_ids']) / r['seconds'] for r in rows),
                pooled_tps=sum(len(r['output_ids']) for r in rows) / sum(r['seconds'] for r in rows),
                gpu=d.get('gpu_name'), job=d.get('job_id'), ids=[r['id'] for r in rows])


def main():
    src = Path(sys.argv[1])
    keys = json.loads((PKG / 'audit/eval_preflight_audit.json').read_text())['keys']
    xk = {}
    for line in (PKG / 'audit/x6s_keys.jsonl').read_text().splitlines():
        v = json.loads(line)
        xk.setdefault(v['cell'], []).append(v['key'])   # several wrapper-code revisions (A5): any released key
    native = {}
    for node in ('node08', 'node09'):
        for t in TASKS:
            fs = [src / f'x6s_scratch_{node}' / k / 'part0.json' for k in xk[f'native:{t}']]
            fs = [f for f in fs if f.is_file()]
            ms_ = [m for m in (metrics(json.loads(f.read_text())) for f in fs) if m]
            if ms_:
                native[(node, t)] = ms_[0]
    rec = {}
    cand = [(n, k, f'x6_evals_{nd}', nd) for n, k in keys.items() for nd in ('node08', 'node09')]
    cand += [(n, k, f'x6s_scratch_{nd}', nd) for n, ks in xk.items() if n.startswith('perstream_s') for k in ks for nd in ('node08', 'node09')]
    for name, key, tree, node in cand:
        ck, t = name.split(':')
        if not any(ck == f'{a}_s{s}' for a in ('both', 'fused', 'perstream') for s in (42, 43, 44)):
            continue
        if True:
            f = src / tree / key / 'part0.json'
            if f.is_file():
                assert (ck, t) not in rec
                m = metrics(json.loads(f.read_text()))
                if m is None:
                    continue
                m['node'] = node
                n = native.get((node, t))
                if n:
                    assert n['ids'] == m['ids'], 'prompt sets differ'
                    m['x_native'] = m['tps'] / n['tps']
                    m['x_native_pooled'] = m['pooled_tps'] / n['pooled_tps']
                rec[(ck, t)] = m
    out = dict(native={f'{k[0]}:{k[1]}': {kk: vv for kk, vv in v.items() if kk != 'ids'} for k, v in native.items()},
               records={f'{k[0]}:{k[1]}': {kk: vv for kk, vv in v.items() if kk != 'ids'} for k, v in rec.items()})
    L = ['Native Qwen3-8B DFlash drafter, X6 dev prompts (32 per task):', '',
         '| Node | GPU | ' + ' | '.join(f'τ {TN[t]}' for t in TASKS) + ' | ' + ' | '.join(f'tok/s {TN[t]}' for t in TASKS) + ' |',
         '|---|---|' + '---:|' * 8]
    for node in ('node08', 'node09'):
        if all((node, t) in native for t in TASKS):
            L.append(f'| {node} | {native[(node, "math")]["gpu"]} | ' + ' | '.join(f'{native[(node, t)]["tau"]:.3f}' for t in TASKS) + ' | '
                     + ' | '.join(f'{native[(node, t)]["tps"]:.1f}' for t in TASKS) + ' |')
    L += ['', 'Per checkpoint (X6 records; × native = mean per-prompt tokens/s ratio vs native on the same node; HM over tasks):', '',
          '| Checkpoint | node | ' + ' | '.join(f'τ {TN[t]}' for t in TASKS) + ' | τ geo-mean | ' + ' | '.join(f'× native {TN[t]}' for t in TASKS)
          + ' | × native HM |', '|---|---|' + '---:|' * 10]
    per = {}
    for a in ('both', 'fused', 'perstream'):
        for s in (42, 43, 44):
            ck = f'{a}_s{s}'
            ms = [rec.get((ck, t)) for t in TASKS]
            if not all(ms):
                continue
            xs = [m.get('x_native') for m in ms]
            hm = len(xs) / sum(1 / x for x in xs) if all(xs) else None
            geo = float(np.exp(np.mean([np.log(m['tau']) for m in ms])))
            per[ck] = dict(tau={t: m['tau'] for t, m in zip(TASKS, ms)}, x={t: x for t, x in zip(TASKS, xs)}, hm=hm, geo=geo,
                           node=ms[0]['node'])
            L.append(f'| {ck} | {ms[0]["node"]} | ' + ' | '.join(f'{m["tau"]:.3f}' for m in ms) + f' | {geo:.3f} | '
                     + ' | '.join(f'{x:.3f}' if x else '—' for x in xs) + (f' | {hm:.3f} |' if hm else ' | — |'))
    L += ['', 'Mean ± SD over seeds 42/43/44 (n = seeds available) and Welch t-tests (unequal variances):', '',
          '| Metric | Eq. 5 (both) | Fused only | Per-stream only | both − fused | Welch t, p (both vs fused) | both − per-stream | Welch t, p (both vs per-stream) |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    tests = {}

    def ms(v):
        return f'{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f} (n={len(v)})' if len(v) > 1 else (f'{v[0]:.3f} (n=1)' if v else '—')

    def tt(a, b):
        if len(a) < 2 or len(b) < 2:
            return None, '—'
        r = stats.ttest_ind(a, b, equal_var=False)
        return dict(t=float(r.statistic), p=float(r.pvalue)), f'{r.statistic:.2f}, {r.pvalue:.3g}'
    metrics_ = [(f'× native {TN[t]}', (lambda t: lambda p: p['x'][t])(t)) for t in TASKS] + [('× native HM', lambda p: p['hm'])] + \
        [(f'τ {TN[t]}', (lambda t: lambda p: p['tau'][t])(t)) for t in TASKS] + [('τ geo-mean', lambda p: p['geo'])]
    for label, get in metrics_:
        v = {a: [get(per[f'{a}_s{s}']) for s in (42, 43, 44) if f'{a}_s{s}' in per and get(per[f'{a}_s{s}']) is not None]
             for a in ('both', 'fused', 'perstream')}
        t1, s1 = tt(v['both'], v['fused'])
        t2, s2 = tt(v['both'], v['perstream'])
        tests[label] = dict(values=v, both_vs_fused=t1, both_vs_perstream=t2)
        d1 = f"{np.mean(v['both']) - np.mean(v['fused']):+.3f}" if v['both'] and v['fused'] else '—'
        d2 = f"{np.mean(v['both']) - np.mean(v['perstream']):+.3f}" if v['both'] and v['perstream'] else '—'
        L.append(f"| {label} | {ms(v['both'])} | {ms(v['fused'])} | {ms(v['perstream'])} | {d1} | {s1} | {d2} | {s2} |")
    out.update(per_checkpoint=per, tests=tests, markdown=L)
    dest = PKG / 'x6b' / 'x6_native.json'
    if dest.exists():
        dest = PKG / 'x6b' / f'x6_native_{len(list((PKG / "x6b").glob("x6_native*.json")))}.json'
    dest.write_text(json.dumps(out, indent=1))
    print('\n'.join(L))
    print('wrote', dest)


if __name__ == '__main__':
    main()
