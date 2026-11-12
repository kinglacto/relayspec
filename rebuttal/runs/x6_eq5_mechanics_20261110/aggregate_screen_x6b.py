#!/usr/bin/env python3
"""A4 LR screen aggregation (local, CPU). <copy>/screen/<arm>/{summary.json, instrumentation.json} for the 13 new screen fits
and the reused X6 S5 fits (both_n4096_lr1e-3 = X6 both_n4096, fused_n4096_lr1e-3 = X6 fused_n4096); GSM8K x6s records in
<copy>/x6s_evals_node09/<key>/part0.json (keys: audit/x6s_keys.jsonl). Errors = training-log end window (rank-0, mean of the
last 64 updates; both Eq. 5 terms are logged in every mode). Throughput = mean per-prompt tokens/s (paper convention).

  aggregate_screen_x6b.py <copy>  -> markdown on stdout + x6b/screen_summary*.json
"""
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6b as B  # noqa: E402
from aggregate_x6 import run_stats  # noqa: E402

LABEL = {'both': 'Eq. 5 (both)', 'fused': 'Fused only', 'perstream': 'Per-stream only'}


def ev(f):
    d = json.loads(f.read_text())
    rows = d['rows']
    assert d['complete'] and len(rows) == 32 and d['workers'] == 4
    acc = [v for r in rows for v in r['acceptance_lengths']]
    return dict(tau=sum(acc) / len(acc), tps=st.mean(len(r['output_ids']) / r['seconds'] for r in rows),
                pooled_tps=sum(len(r['output_ids']) for r in rows) / sum(r['seconds'] for r in rows), gpu=d.get('gpu_name'),
                ids=[r['id'] for r in rows], cap_hits=sum(r['finish_reason'] != 'stop' for r in rows))


def main():
    src = Path(sys.argv[1])
    keys = {}
    for line in (PKG / 'audit/x6s_keys.jsonl').read_text().splitlines():
        v = json.loads(line)
        keys[v['cell']] = v['key']
    nf = src / 'x6s_scratch_node09' / keys['native:gsm'] / 'part0.json'
    nat = ev(nf) if nf.is_file() else None
    res = {}
    L = ['| Arm | LR | spikes | clipped frac. | per-stream err (end) | fused err (end) | τ GSM8K | × native GSM8K | cap hits |',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for kind in ('both', 'fused', 'perstream'):
        for t in B.LRS:
            arm = f'{kind}_n4096_lr{t}'
            r = dict(kind=kind, lr=t)
            d = src / 'screen' / arm
            if (d / 'summary.json').is_file():
                s = json.loads((d / 'summary.json').read_text())
                r['complete'] = bool(s.get('complete')) and s.get('updates') == 1536
                rs = run_stats(json.loads((d / 'instrumentation.json').read_text()), kind)
                r.update(spikes=rs['spikes'], clipped=rs['clipped_fraction'], per_stream_end=rs['per_stream_10_50_end'][2],
                         fused_end=rs['fused_10_50_end'][2], largest_jump=rs['largest_jump'])
            evname = B.SCREEN_REUSED.get(arm, arm)
            k = keys.get(f'{evname}:gsm')
            f = src / 'x6s_scratch_node09' / k / 'part0.json' if k else None
            if f and f.is_file():
                e = ev(f)
                r.update(tau=e['tau'], tps=e['tps'], cap_hits=e['cap_hits'])
                if nat:
                    assert e['ids'] == nat['ids']
                    r['x_native'] = e['tps'] / nat['tps']
                    r['x_native_pooled'] = e['pooled_tps'] / nat['pooled_tps']
            res[arm] = r
            g = lambda k, fmt: (fmt.format(r[k]) if k in r else '—')  # noqa: E731
            L.append(f"| {LABEL[kind]} | {t} | {g('spikes', '{}')} | {g('clipped', '{:.3f}')} | {g('per_stream_end', '{:.3g}')} | "
                     f"{g('fused_end', '{:.3f}')} | {g('tau', '{:.3f}')} | {g('x_native', '{:.3f}')} | {g('cap_hits', '{}')} |")
    L += ['', '| Arm | best LR (GSM8K τ) | τ at best | τ at 1e-3 | Δτ vs 1e-3 | × native at best | × native at 1e-3 | Δ × native |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for kind in ('both', 'fused', 'perstream'):
        cand = [(res[f'{kind}_n4096_lr{t}'].get('tau'), t) for t in B.LRS if res[f'{kind}_n4096_lr{t}'].get('tau') is not None]
        if not cand:
            continue
        tb, best = max(cand)
        ref = res[f'{kind}_n4096_lr1e-3']
        b = res[f'{kind}_n4096_lr{best}']
        if ref.get('tau') is None:
            continue
        L.append(f"| {LABEL[kind]} | {best} | {tb:.3f} | {ref['tau']:.3f} | {tb - ref['tau']:+.3f} ({100 * (tb / ref['tau'] - 1):+.1f}%) | "
                 f"{b.get('x_native', float('nan')):.3f} | {ref.get('x_native', float('nan')):.3f} | "
                 f"{b.get('x_native', float('nan')) - ref.get('x_native', float('nan')):+.3f} |")
    if nat:
        L += ['', f"Native drafter, same 32 GSM8K prompts, node09 ({nat['gpu']}): τ {nat['tau']:.3f}, {nat['tps']:.1f} tokens/s (mean per prompt)."]
    out = PKG / 'x6b' / 'screen_summary.json'
    i = 0
    while out.exists():
        i += 1
        out = PKG / 'x6b' / f'screen_summary_{i}.json'
    out.write_text(json.dumps(dict(results=res, native_gsm={k: v for k, v in (nat or {}).items() if k != 'ids'}, markdown=L), indent=1))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
