#!/usr/bin/env python3
"""Index the Turing E2a per-run JSONs (copied read-only from node08 into turing_ref/) by run tag.

Writes:
  ref/ref_runs.json       tag -> pass -> {key, file, mean_tps, tau, output_tokens, stopped, job_id, gpu}
  ref/ref_contracts.json  tag -> pass-0 contract (used by the Modal gates; shipped in the code tar)
Run tags follow E2a make_jobs.py (e.g. T1_code_mapped_20260922, T4_math_native).
Uses E2a aggregate.py's metric definitions (mean request TPS; pooled tau incl. bonus).
"""
import json, re, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1] / 'rebuttal/runs/e2a_fresh_transfer_20261106'
plan = json.loads((PKG / 'plan.json').read_text())
ck = {l.split()[1]: l.split()[0] for l in (PKG / 'checkpoint_sha256.txt').read_text().splitlines() if l.strip()}
SRC = HERE / 'turing_ref'


def tag_of(c):  # identical to E2a aggregate.py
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


def metrics(rows):
    acc = [x for row in rows for x in row['acceptance_lengths']]
    return dict(mean_tps=statistics.mean(len(r['output_ids']) / r['seconds'] for r in rows),
                tau=sum(acc) / len(acc), output_tokens=sum(len(r['output_ids']) for r in rows),
                stopped=sum(r['finish_reason'] == 'stop' for r in rows))


def main():
    runs, contracts = {}, {}
    files = [(f, False) for f in (SRC / 'evaluations').glob('*/part0.json')]
    files += [(f, True) for f in (SRC / 'matched/evaluations').glob('*/*.json')]
    for f, matched in files:
        j = json.loads(f.read_text())
        if j.get('preflight') or not j.get('complete') or len(j['rows']) != 128:
            continue
        c = j['contract']; tag = tag_of(c)
        if tag is None:
            continue
        if not matched:
            r = c['timing_pass']
        else:
            m = re.match(r'pass(\d)\.json', f.name)
            r = int(m.group(1)) if m else c.get('timing_pass', 0)
        runs.setdefault(tag, {})[r] = dict(key=j['key'], file=str(f.relative_to(SRC)), job_id=j.get('job_id'),
                                           gpu=j.get('gpu_name'), **metrics(j['rows']))
        if r == 0:
            contracts[tag] = c
    out = HERE / 'ref'; out.mkdir(exist_ok=True)
    (out / 'ref_runs.json').write_text(json.dumps(runs, indent=1, sort_keys=True) + '\n')
    (out / 'ref_contracts.json').write_text(json.dumps(contracts, indent=1, sort_keys=True) + '\n')
    for t in sorted(runs):
        print(t, {r: (round(v['tau'], 4), round(v['mean_tps'], 2)) for r, v in sorted(runs[t].items())})


if __name__ == '__main__':
    main()
