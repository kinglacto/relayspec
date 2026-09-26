#!/usr/bin/env python3
"""Aggregate the 12 full E4 profiled cohorts.

Usage: aggregate.py <dir of <tag>.json full results>
Tokenizer seconds come from evaluate.py --profile-bridge (TokenizerProfiler): wall-clock
CPU time inside tokenizer encode/decode calls made by the T4 bridge, per request. These
calls follow a device synchronization, so they sit on the critical path. The fraction f is
pooled tokenizer seconds / pooled synchronized request seconds; 1/(1-f) is the ideal
speedup if that CPU work were removed with everything else unchanged (a counterfactual
bound, not a measurement). Instrumented throughput is compared with the uninstrumented
runs of the same checkpoint (historical for the original fit, E2 for subsets 43/44).
"""
import glob, json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
src = Path(sys.argv[1])
plan = json.loads((HERE / 'plan.json').read_text())
E2 = {}
for h in glob.glob(str(REPO / 'experiments/paper_expansion_20260919/evaluations/*/part0.json')):
    j = json.loads(Path(h).read_text()); c = j['contract']
    if c['case'].get('pair') == 'T4' and c['method'] == 'mapped' and c['temperature'] == 0 and len(j['rows']) == 128 and not c.get('profile_bridge'):
        E2.setdefault((c['checkpoint_sha'], c['case']['eval']), []).append(j['rows'])


def tps(rows):
    return st.mean(len(r['output_ids']) / r['seconds'] for r in rows)


out = {}
for p in plan:
    f = src / f"{p['tag']}.json"
    if not f.exists():
        continue
    j = json.loads(f.read_text()); rows = j['rows']; c = j['contract']
    assert j['complete'] and len(rows) == 128 and not j['preflight']
    tok = [sum(r['tokenizer_cpu']['seconds'].values()) for r in rows]
    calls = {}
    for r in rows:
        for k, v in r['tokenizer_cpu']['seconds'].items():
            calls.setdefault(k, [0.0, 0])
            calls[k][0] += v; calls[k][1] += r['tokenizer_cpu']['calls'][k]
    secs = sum(r['seconds'] for r in rows); ntok = sum(len(r['output_ids']) for r in rows)
    fpool = sum(tok) / secs
    if 'subset42' in p['fit']:
        refs = [json.loads((REPO / f"experiments/dflash_phase2_remaining_20260915/artifacts/T4/standalone/mapped_{p['workload']}.json").read_text())['rows']]
    else:
        refs = E2.get((c['checkpoint_sha'], c['case']['eval']), [])
    ref_ids = {r['id']: r['output_ids'] for r in refs[0]} if refs else {}
    out[p['tag']] = dict(
        fit=p['fit'], workload=p['workload'], request_tps=tps(rows), output_tokens=ntok, request_seconds=secs,
        tokenizer_seconds=sum(tok), tokenizer_fraction=fpool,
        tokenizer_fraction_request_mean=st.mean(t / r['seconds'] for t, r in zip(tok, rows)),
        tokenizer_ms_per_output_token=1000 * sum(tok) / ntok,
        tokenizer_ms_per_request=1000 * st.mean(tok),
        ideal_speedup_without_tokenizer=1 / (1 - fpool),
        by_call={k: dict(seconds=v[0], calls=v[1], share=v[0] / sum(tok)) for k, v in sorted(calls.items())},
        uninstrumented_request_tps=st.mean(tps(x) for x in refs) if refs else None,
        uninstrumented_passes=len(refs),
        outputs_equal_uninstrumented=sum(ref_ids.get(r['id']) == r['output_ids'] for r in rows) if ref_ids else None,
        mean_output_tokens=ntok / len(rows))
    o = out[p['tag']]
    o['instrumentation_tps_ratio'] = o['request_tps'] / o['uninstrumented_request_tps'] if o['uninstrumented_request_tps'] else None
by_work = {}
for w in ['math', 'gsm', 'code', 'chat']:
    v = [x for x in out.values() if x['workload'] == w]
    if len(v) == 3:
        by_work[w] = dict(tokenizer_fraction=st.mean(x['tokenizer_fraction'] for x in v),
                          tokenizer_fraction_range=[min(x['tokenizer_fraction'] for x in v), max(x['tokenizer_fraction'] for x in v)],
                          ideal_speedup=st.mean(x['ideal_speedup_without_tokenizer'] for x in v),
                          ms_per_output_token=st.mean(x['tokenizer_ms_per_output_token'] for x in v),
                          mean_output_tokens=st.mean(x['mean_output_tokens'] for x in v))
(HERE / 'summary.json').write_text(json.dumps(dict(cells=out, by_workload=by_work), indent=1) + '\n')
for k, o in out.items():
    print(f"{k:16s} tps={o['request_tps']:7.2f} uninstr={o['uninstrumented_request_tps'] or 0:7.2f} f={100*o['tokenizer_fraction']:5.2f}% "
          f"ms/tok={o['tokenizer_ms_per_output_token']:.3f} bound={o['ideal_speedup_without_tokenizer']:.3f} same={o['outputs_equal_uninstrumented']}")
for w, v in by_work.items():
    print(w, {k: (round(x, 4) if isinstance(x, float) else [round(y, 4) for y in x]) for k, x in v.items()})
