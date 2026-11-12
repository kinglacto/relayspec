#!/usr/bin/env python3
"""X6B A5 table (local, CPU): Eq. 5 objectives (both / fused / per-stream) x seeds 42/43/44 on X6's dev cohort (rows[0::4],
32 prompts x 4 tasks). tau = accepted tokens per verification step (pooled); x native = mean over prompts of tokens/s, mapped /
native, same prompts, native on the SAME node as the mapped record (s42 -> node09, s43/s44 -> node08); HM over tasks.
Spikes from the rank-0 fit instrumentation (aggregate_x6.run_stats). Only COMPLETE records (32 prompts) are used.

  aggregate_x6b_table.py   -> prints markdown + writes results/X6B_TABLE.json (refuses to overwrite: suffix with time)
Inputs (x6b/node_copy/): x6_evals_node09, x6_evals_node08 (X6 both/fused), x6s_tmp_node09, x6s_tmp_node08 (complete
records read from the nodes' /tmp evaluator folders), e6/<kind>/instrumentation.json, fits/perstream_s4{3,4}/instrumentation.json.
"""
import datetime
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
from aggregate_x6 import run_stats  # noqa: E402

C = PKG / 'x6b' / 'node_copy'
TASKS = ('math', 'gsm', 'code', 'chat')
TN = {'math': 'MATH', 'gsm': 'GSM8K', 'code': 'Code', 'chat': 'Chat'}
SEEDS = (42, 43, 44)
NODE = {42: 'node09', 43: 'node08', 44: 'node08'}
PS_SHA = {42: 'fd13bfccb9fc7932560039cf50892a066cded5bc429383594139f69eaf84b58e'}   # T1o e6_perstream export


def load(d):
    out = []
    for f in sorted(glob.glob(str(d) + '/*/part0.json')):
        x = json.loads(Path(f).read_text())
        c = x['contract']
        rows = x['rows']
        if not x.get('complete') or len(rows) != 32:
            continue
        task = next(t for t in TASKS if c['case']['eval'].endswith(f'/{t}_development.json'))
        acc = sum(sum(r['acceptance_lengths']) for r in rows)
        st = sum(len(r['acceptance_lengths']) for r in rows)
        out.append(dict(key=Path(f).parent.name, method=c['method'], task=task, sha=c.get('checkpoint_sha'), tau=acc / st,
                        tps=float(np.mean([len(r['output_ids']) / r['seconds'] for r in rows])), ids=[r['id'] for r in rows],
                        gpu=x.get('gpu_name'), job=x.get('job_id')))
    return out


def main():
    global C
    if '--copy' in sys.argv:
        C = Path(sys.argv[sys.argv.index('--copy') + 1])
    same = '--same-session' in sys.argv   # A6: every record from the x6t / x6s runs of 2026-11-11 evening on its node
    keys = json.loads((PKG / 'audit' / 'eval_preflight_audit.json').read_text())['keys']
    x6 = {r['key']: r for n in ('node09', 'node08') for r in load(C / f'x6_evals_{n}')}
    s = {n: load(C / f'x6s_tmp_{n}') for n in ('node09', 'node08')}
    xt = {n: load(C / f'x6t_tmp_{n}') for n in ('node09', 'node08')}
    if same:   # node09: native + all s42 from x6t; node08: native + per-stream from x6s (same session), both/fused from x6t
        s = {'node09': xt['node09'], 'node08': s['node08'] + xt['node08']}
    for sd in (43, 44):
        p = C / 'fits' / f'perstream_s{sd}' / 'sha256.txt'
        if p.is_file():
            PS_SHA[sd] = p.read_text().split()[0]
    native = {n: {r['task']: r for r in s[n] if r['method'] == 'native'} for n in s}
    rec = {}
    CK = json.loads((PKG / 'audit' / 'eval_preflight_audit.json').read_text())['checkpoints']
    for obj in ('both', 'fused'):
        for sd in SEEDS:
            for t in TASKS:
                if same:
                    m = [r for r in s[NODE[sd]] if r['method'] == 'mapped' and r['sha'] == CK[f'{obj}_s{sd}'] and r['task'] == t]
                    rec[(obj, sd, t)] = m[0] if m else None
                else:
                    rec[(obj, sd, t)] = x6.get(keys[f'{obj}_s{sd}:{t}'])
    for sd in SEEDS:
        for t in TASKS:
            m = [r for r in s[NODE[sd]] if r['method'] == 'mapped' and r['sha'] == PS_SHA.get(sd) and r['task'] == t]
            rec[('perstream', sd, t)] = m[0] if m else None
    inst = {}
    for obj in ('both', 'fused', 'perstream'):
        inst[(obj, 42)] = C / 'e6' / obj / 'instrumentation.json'
    s2 = json.loads((PKG / 'results' / 'X6_RESULTS.json').read_text())['s2']
    spikes = {}
    for obj in ('both', 'fused', 'perstream'):
        for sd in SEEDS:
            if obj != 'perstream' and sd != 42:
                spikes[(obj, sd)] = s2[f'{obj}_s{sd}']['spikes'] if isinstance(s2[f'{obj}_s{sd}'], dict) else None
                continue
            p = inst.get((obj, sd), C / 'fits' / f'perstream_s{sd}' / 'instrumentation.json')
            spikes[(obj, sd)] = run_stats(json.loads(p.read_text()), obj)['spikes'] if p.is_file() else None
    res = {}
    for (obj, sd, t), r in rec.items():
        n = native[NODE[sd]].get(t)
        if r is None or n is None:
            res[(obj, sd, t)] = None
            continue
        assert r['ids'] == n['ids'], (obj, sd, t)
        res[(obj, sd, t)] = dict(tau=r['tau'], x=r['tps'] / n['tps'], tps=r['tps'], native_tps=n['tps'], key=r['key'], job=r['job'],
                                 native_key=n['key'], native_job=n['job'], gpu=r['gpu'], native_gpu=n['gpu'])
    per_seed = {}
    for obj in ('both', 'fused', 'perstream'):
        for sd in SEEDS:
            v = [res[(obj, sd, t)] for t in TASKS]
            if any(x is None for x in v):
                per_seed[(obj, sd)] = None
                continue
            per_seed[(obj, sd)] = dict(tau={t: x['tau'] for t, x in zip(TASKS, v)}, x={t: x['x'] for t, x in zip(TASKS, v)},
                                       geo=math.exp(np.mean([math.log(x['tau']) for x in v])),
                                       hm=len(v) / sum(1 / x['x'] for x in v), spikes=spikes[(obj, sd)])
    L = ['| Objective | ' + ' | '.join(f'τ {TN[t]}' for t in TASKS) + ' | τ geo-mean | '
         + ' | '.join(f'× native {TN[t]}' for t in TASKS) + ' | × native HM | spikes (s42/s43/s44) |',
         '|---|' + '---:|' * 11]
    LBL = {'both': 'Eq. 5 (both terms)', 'fused': 'Fused-context term only', 'perstream': 'Per-stream term only'}
    for obj in ('both', 'fused', 'perstream'):
        ps = [per_seed[(obj, sd)] for sd in SEEDS]
        ok = [p for p in ps if p]
        sp = '/'.join('—' if spikes[(obj, sd)] is None else str(spikes[(obj, sd)]) for sd in SEEDS)

        def ms(vals):
            if len(vals) < 2:
                return f'{vals[0]:.3f} (n=1)' if vals else '—'
            return f'{np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}' + ('' if len(vals) == 3 else f' (n={len(vals)})')
        L.append(f'| {LBL[obj]} | ' + ' | '.join(ms([p['tau'][t] for p in ok]) for t in TASKS) + f" | {ms([p['geo'] for p in ok])} | "
                 + ' | '.join(ms([p['x'][t] for p in ok]) for t in TASKS) + f" | {ms([p['hm'] for p in ok])} | {sp} |")
    L += ['', 'Per seed:', '', '| Objective | seed | node | ' + ' | '.join(f'τ {TN[t]}' for t in TASKS) + ' | τ geo | '
          + ' | '.join(f'× {TN[t]}' for t in TASKS) + ' | HM | spikes |', '|---|---|---|' + '---:|' * 11]
    for obj in ('both', 'fused', 'perstream'):
        for sd in SEEDS:
            p = per_seed[(obj, sd)]
            if p is None:
                L.append(f'| {obj} | {sd} | {NODE[sd]} | ' + ' | '.join(['—'] * 11) + ' |')
                continue
            L.append(f'| {obj} | {sd} | {NODE[sd]} | ' + ' | '.join(f"{p['tau'][t]:.3f}" for t in TASKS) + f" | {p['geo']:.3f} | "
                     + ' | '.join(f"{p['x'][t]:.3f}" for t in TASKS) + f" | {p['hm']:.3f} | {p['spikes']} |")
    L += ['', '| Native tokens/s (mean over prompts) | ' + ' | '.join(TN[t] for t in TASKS) + ' |', '|---|' + '---:|' * 4]
    for n in ('node09', 'node08'):
        L.append(f'| {n} (job ' + ','.join(sorted({str(native[n][t]['job']) for t in TASKS if t in native[n]})) + ') | '
                 + ' | '.join(f"{native[n][t]['tps']:.1f}" if t in native[n] else '—' for t in TASKS) + ' |')
    print('\n'.join(L))
    stamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
    out = PKG / 'results' / f"X6B_TABLE_{'same_session' if same else 'earlier'}_{stamp}.json"
    out.write_text(json.dumps(dict(per_seed={f'{o}_s{sd}': v for (o, sd), v in per_seed.items()},
                                   cells={f'{o}_s{sd}:{t}': v for (o, sd, t), v in res.items()}, markdown=L), indent=1))


if __name__ == '__main__':
    main()
