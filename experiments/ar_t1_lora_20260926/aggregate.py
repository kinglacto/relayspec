#!/usr/bin/env python3
"""Summarize the temperature-1 AR runs (CPU only). Writes summary.json.

Usage: aggregate.py <evaluations dir fetched from node08 scratch>
Per cell: AR mean request TPS (returned tokens / request seconds, averaged over the 128 requests, the
paper's TPS), pooled TPS, output tokens, EOS/cap counts; and, against the existing temperature-1
Table 2 measurements (experiments/paper_expansion_20260919/results/sampled_three_checkpoint_means.json),
the unadapted-drafter and RelaySpec speedups over T=1 AR.
"""
import json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SAMPLED = ROOT / 'experiments/paper_expansion_20260919/results/sampled_three_checkpoint_means.json'


def main():
    plan = json.loads((HERE / 'plan.json').read_text())
    sampled = {(c['size'], c['domain']): c for c in json.loads(SAMPLED.read_text())['complete_cases']}
    runs = {}
    for f in sorted(Path(sys.argv[1]).glob('*/part0.json')):
        j = json.loads(f.read_text()); c = j['contract']
        if j.get('preflight') or not j.get('complete') or len(j['rows']) != 128 or c['method'] != 'ar' or c['temperature'] != 1.0:
            continue
        runs.setdefault(c['case']['eval'], []).append(j)
    out = []
    for p in plan:
        ev = [e for e in runs if p['domain'] in e.split('/')[-1].split('_')[0] and (('qwen8b_data' in e) == (p['size'] == '8b'))]
        cell = dict(tag=p['tag'], label=p['label'], size=p['size'], domain=p['domain'])
        if len(ev) != 1 or len(runs[ev[0]]) != 1:
            cell['status'] = 'missing'; out.append(cell); continue
        j = runs[ev[0]][0]; rows = j['rows']
        # Full-run audit: released contract, prompts identical to the canonical T=1 run, AR step semantics.
        rel = HERE / f"release/experiments/ar_t1_lora_20260926/validation/eval_{j['key']}_release.json"
        canon = next(json.loads(f.read_text()) for f in (ROOT / 'experiments/paper_expansion_20260919/evaluations').glob('*/part0.json')
                     if (lambda c: c.get('temperature') == 1.0 and c['method'] == 'native' and c['timing_pass'] == 0
                         and c['case']['eval'] == j['contract']['case']['eval'] and c['case']['target'] == j['contract']['case']['target'])(json.loads(f.read_text())['contract']))
        R = {x['id']: x['input_ids'] for x in canon['rows']}
        problems = [m for m, bad in [('no release for this contract', not rel.exists()),
                                     ('prompt token IDs differ from the canonical T=1 run', any(R.get(r['id']) != r['input_ids'] for r in rows) or len(R) != 128),
                                     ('AR step semantics violated', not all(set(r['acceptance_lengths']) <= {1} and len(r['acceptance_lengths']) == len(r['output_ids']) - 1
                                                                           and 0 < len(r['output_ids']) <= 2048 and r['seconds'] > 0 for r in rows))] if bad]
        if problems:
            cell.update(status='failed audit', problems=problems); out.append(cell); continue
        ar = st.mean(len(r['output_ids']) / r['seconds'] for r in rows)
        s = sampled[(p['size'], p['domain'])]
        cell.update(status='complete', key=j['key'], job_id=j.get('job_id'), gpu=j.get('gpu_name'), passes=1,
                    ar_mean_request_tps=ar,
                    ar_pooled_tps=sum(len(r['output_ids']) for r in rows) / sum(r['seconds'] for r in rows),
                    output_tokens=sum(len(r['output_ids']) for r in rows),
                    eos=sum(r['finish_reason'] == 'stop' for r in rows), cap_hits=sum(r['finish_reason'] == 'length' for r in rows),
                    unadapted_t1_tps=s['native']['mean_request_tps'], relayspec_t1_tps=s['mean_request_tps'],
                    unadapted_over_ar=s['native']['mean_request_tps'] / ar, relayspec_over_ar=s['mean_request_tps'] / ar,
                    ar_over_unadapted=ar / s['native']['mean_request_tps'])
        out.append(cell)
    (HERE / 'summary.json').write_text(json.dumps(out, indent=1) + '\n')
    for c in out:
        print(c['tag'], c['status'], *(f"{c[k]:.3f}" for k in ['ar_mean_request_tps', 'ar_over_unadapted', 'unadapted_over_ar', 'relayspec_over_ar'] if k in c))


if __name__ == '__main__':
    main()
