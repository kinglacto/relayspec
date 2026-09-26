#!/usr/bin/env python3
"""Summarize the LongBench length check (CPU only).  Usage: aggregate.py <evaluations dir>

Per bucket (and bucket x dataset): native pooled acceptance (emitted tokens per verification step,
incl. bonus token), mean per-request acceptance, mean request TPS (returned tokens / request seconds,
incl. prefill), mean decode TPS (tokens / (seconds - ttft)), AR TPS, native/AR ratios, output-length
and finish-reason summaries, and native-vs-AR output agreement. Writes summary.json.
"""
import json, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
res = {}
for f in Path(sys.argv[1]).glob('*/part0.json'):
    j = json.loads(f.read_text())
    if j.get('complete') and not j.get('preflight') and len(j['rows']) == 96: res[j['contract']['method']] = {r['id']: r for r in j['rows']}
assert set(res) == {'native', 'ar'}, f'complete runs found: {sorted(res)}'


def stats(ids):
    n, a = [res['native'][i] for i in ids], [res['ar'][i] for i in ids]
    acc = [x for r in n for x in r['acceptance_lengths']]
    tps = lambda rs: statistics.mean(len(r['output_ids']) / r['seconds'] for r in rs)
    dec = lambda rs: statistics.mean(len(r['output_ids']) / max(1e-9, r['seconds'] - r['ttft']) for r in rs if len(r['output_ids']) > 1)
    return dict(n=len(ids), prompt_tokens_mean=statistics.mean(r['prompt_tokens'] for r in n),
                native_pooled_acceptance=sum(acc) / len(acc),
                native_mean_request_acceptance=statistics.mean(sum(r['acceptance_lengths']) / len(r['acceptance_lengths']) for r in n if r['acceptance_lengths']),
                native_tps=tps(n), ar_tps=tps(a), native_over_ar_tps=tps(n) / tps(a),
                native_decode_tps=dec(n), ar_decode_tps=dec(a), native_over_ar_decode_tps=dec(n) / dec(a),
                native_ttft_mean=statistics.mean(r['ttft'] for r in n), ar_ttft_mean=statistics.mean(r['ttft'] for r in a),
                output_tokens_mean=statistics.mean(len(r['output_ids']) for r in n), cap_hits=sum(r['finish_reason'] == 'length' for r in n),
                native_equals_ar=sum(res['native'][i]['output_ids'] == res['ar'][i]['output_ids'] for i in ids))


rows = list(res['native'].values())
buckets = sorted({r['bucket'] for r in rows}, key=lambda b: int(b[1:].split('k')[0]))
out = dict(by_bucket={b: stats([r['id'] for r in rows if r['bucket'] == b]) for b in buckets},
           by_bucket_dataset={f'{b}/{d}': stats([r['id'] for r in rows if r['bucket'] == b and r['dataset'] == d])
                              for b in buckets for d in sorted({r['dataset'] for r in rows})})
(HERE / 'summary.json').write_text(json.dumps(out, indent=1) + '\n')
for b, s in out['by_bucket'].items():
    print(f"{b:<8} prompt {s['prompt_tokens_mean']:.0f}  acc {s['native_pooled_acceptance']:.3f}  native/AR TPS {s['native_over_ar_tps']:.3f}"
          f"  decode {s['native_over_ar_decode_tps']:.3f}  out {s['output_tokens_mean']:.0f}  cap {s['cap_hits']}  equal {s['native_equals_ar']}/{s['n']}")
