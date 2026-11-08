#!/usr/bin/env python3
"""E2a: summarize the full runs (CPU only). Metric definitions identical to the paper and to
experiments/fresh_cohort_20260925/aggregate.py.

Usage: aggregate.py <node package dir copy>  (reads evaluations/*/part0.json and matched/evaluations/*/*.json)
Per run: mean request TPS (output tokens / request seconds, averaged over the 128 requests) and pooled
acceptance tau (sum of emitted-per-verification lengths / steps, incl. bonus token).
Per cell (pre-registered, README.md + amendment A1): mapped = mean over checkpoints (one pass each);
native = mean over its passes. x_native = mapped mean TPS / native mean TPS on the same fresh cohort.
Every planned run must be present and complete; missing runs are reported, never imputed.
"""
import json, re, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
plan = json.loads((HERE / 'plan.json').read_text())
ck = {l.split()[1]: l.split()[0] for l in (HERE / 'checkpoint_sha256.txt').read_text().splitlines() if l.strip()}
src = Path(sys.argv[1])


def tag_of(c):
    canonical = 'eval_sha' in c
    for p in plan:
        if canonical != (p['harness'] == 'canonical'):
            continue
        if canonical:
            if not (c['case'].get('fresh_cohort') == p['cohort'] and c['case']['pair'] == p['pair'] and c['method'] == p['method']): continue
            if p['method'] == 'mapped' and c['checkpoint_sha'] != ck[p['checkpoint']]: continue
        else:
            pair = c.get('pair') or c['case'].get('pair')
            if not (pair == p['pair'] and c['domain'] == p['cohort'] and c['method'] == p['method']): continue
            if p['method'] == 'mapped' and c['checkpoint_sha256'] != ck[p['checkpoint']]: continue
        return p['tag']
    return None


runs = {}
files = [(f, None) for f in (src / 'evaluations').glob('*/part0.json')]
files += [(f, f) for f in (src / 'matched/evaluations').glob('*/*.json')]
for f, matched in files:
    j = json.loads(f.read_text())
    if j.get('preflight') or not j.get('complete') or len(j['rows']) != 128:
        continue
    c = j['contract']; tag = tag_of(c)
    if tag is None:
        continue
    if matched is None:
        r = c['timing_pass']
    else:  # matched harnesses: T1 writes part0.json (pass in contract when > 0); T2/T4 writes pass{n}.json
        m = re.match(r'pass(\d)\.json', f.name)
        r = int(m.group(1)) if m else c.get('timing_pass', 0)
    rows = j['rows']; acc = [x for row in rows for x in row['acceptance_lengths']]
    runs.setdefault(tag, {})[r] = dict(
        mean_tps=statistics.mean(len(row['output_ids']) / row['seconds'] for row in rows),
        acceptance=sum(acc) / len(acc), output_tokens=sum(len(row['output_ids']) for row in rows),
        stopped=sum(row['finish_reason'] == 'stop' for row in rows), job_id=j.get('job_id'), gpu=j.get('gpu_name'))

missing = [f"{p['tag']} pass {r}" for p in plan for r in p['passes'] if r not in runs.get(p['tag'], {})]
cells = []
for pair, cohort in sorted({(p['pair'], p['cohort']) for p in plan}):
    cell = [p for p in plan if p['pair'] == pair and p['cohort'] == cohort]
    nat = next(p for p in cell if p['method'] == 'native')
    nat_runs = list(runs.get(nat['tag'], {}).values())
    maps = [(p['label'], v) for p in cell if p['method'] == 'mapped' for v in runs.get(p['tag'], {}).values()]
    exp_maps = sum(len(p['passes']) for p in cell if p['method'] == 'mapped')
    if not nat_runs or not maps:
        continue
    n_tps = statistics.mean(v['mean_tps'] for v in nat_runs)
    m_tps = statistics.mean(v['mean_tps'] for _, v in maps)
    cells.append(dict(
        pair=pair, cohort=cohort, fit_family=cell[0]['fit_family'], harness=cell[0]['harness'],
        complete=(len(maps) == exp_maps and len(nat_runs) == len(nat['passes'])),
        mapped_checkpoints=len(maps), expected_mapped=exp_maps, native_passes=len(nat_runs), expected_native=len(nat['passes']),
        native_tps=n_tps, native_tau=statistics.mean(v['acceptance'] for v in nat_runs),
        mapped_tps=m_tps, mapped_tau=statistics.mean(v['acceptance'] for _, v in maps),
        x_native=m_tps / n_tps, x_native_per_checkpoint={lab: v['mean_tps'] / n_tps for lab, v in maps}))
(HERE / 'summary.json').write_text(json.dumps(dict(cells=cells, runs=runs, missing=missing), indent=1) + '\n')
for s in cells:
    rng = list(s['x_native_per_checkpoint'].values())
    print(f"{s['pair']} {s['cohort']:<10} x_native {s['x_native']:.3f} [{min(rng):.3f}-{max(rng):.3f}]  "
          f"tau mapped {s['mapped_tau']:.2f} native {s['native_tau']:.2f}  "
          f"(ckpts {s['mapped_checkpoints']}/{s['expected_mapped']}, native passes {s['native_passes']}/{s['expected_native']})"
          + ('' if s['complete'] else '  PARTIAL'))
print('MISSING:', missing if missing else 'none')
