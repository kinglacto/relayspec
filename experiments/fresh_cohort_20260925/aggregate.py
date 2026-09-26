#!/usr/bin/env python3
"""Summarize the fresh-cohort full runs (CPU only).

Usage: aggregate.py <evaluations dir fetched from node08 scratch>
Per cell and pass: mean request TPS (returned tokens / request seconds, averaged over the 128
requests), pooled TPS, pooled acceptance (sum of emitted-per-verification lengths / steps, incl.
bonus token) and completeness. Across passes: mean and sample SD. Ratios: pass-averaged mean TPS of
the cell over the pass-averaged native and AR mean TPS on the same fresh cohort. Writes summary.json.
"""
import json, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
plan = json.loads((HERE / 'plan.json').read_text())
sel = json.loads((HERE / 'cohort_selection.json').read_text())
cells = {}
for f in sorted(Path(sys.argv[1]).glob('*/part0.json')):
    j = json.loads(f.read_text()); c = j['contract']
    if not j.get('complete') or len(j['rows']) != 128: continue
    task = next(t for t, p in sel.items() if p == c['case']['eval'])
    tag = next(p['tag'] for p in plan if p['task'] == task and p['method'] == c['method'] and
               (p['method'] != 'mapped' or c['checkpoint_sha'] == p['checkpoint_sha256_node08']))
    rows = j['rows']
    acc = [x for r in rows for x in r['acceptance_lengths']]
    cells.setdefault(tag, {})[c['timing_pass']] = dict(
        mean_tps=statistics.mean(len(r['output_ids']) / r['seconds'] for r in rows),
        pooled_tps=sum(len(r['output_ids']) for r in rows) / sum(r['seconds'] for r in rows),
        acceptance=(sum(acc) / len(acc)) if acc else None, output_tokens=sum(len(r['output_ids']) for r in rows),
        seconds=sum(r['seconds'] for r in rows), job_id=j.get('job_id'), gpu=j.get('gpu_name'))


def avg(tag, k):
    v = [p[k] for p in cells.get(tag, {}).values() if p[k] is not None]
    return (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else (None, None, 0)


summary = []
for p in plan:
    m, sd, n = avg(p['tag'], 'mean_tps'); a, asd, _ = avg(p['tag'], 'acceptance')
    nat, _, _ = avg(f"{p['task']}_native", 'mean_tps'); ar, _, _ = avg(f"{p['task']}_ar", 'mean_tps')
    summary.append(dict(tag=p['tag'], passes=n, expected_passes=len(p['passes']), mean_tps=m, mean_tps_sd=sd,
                        acceptance=a, acceptance_sd=asd, x_native=(m / nat) if m and nat else None,
                        x_ar=(m / ar) if m and ar else None, per_pass=cells.get(p['tag'], {})))
(HERE / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
for s in summary:
    f = lambda v, d=3: '-' if v is None else f'{v:.{d}f}'
    print(f"{s['tag']:<24} passes {s['passes']}/{s['expected_passes']}  TPS {f(s['mean_tps'], 2)}±{f(s['mean_tps_sd'], 2)}"
          f"  acc {f(s['acceptance'])}  x_native {f(s['x_native'], 4)}  x_AR {f(s['x_ar'], 3)}")
