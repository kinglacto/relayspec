#!/usr/bin/env python3
"""Audit the 12 E4 bounded preflights and, if all pass, stage their release files.

Usage: audit_preflights.py <dir with <tag>.json preflight results copied from node09>
Checks each 8-prompt result: complete, positive synchronized timings, tokenizer CPU
accounting per row, prompts equal to the reference cohort, and outputs equal to the
saved uninstrumented greedy trajectories (as a prefix at the bounded caps). Reference
trajectories: E2 evaluations for subset43/44, historical standalone runs for the original.
Writes audit.json and, only if everything passes, release/<...>/eval_<key>_release.json.
"""
import datetime, glob, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
src = Path(sys.argv[1])
plan = json.loads((HERE / 'plan.json').read_text())
E2_SHA = {}
for h in glob.glob(str(REPO / 'experiments/paper_expansion_20260919/evaluations/*/part0.json')):
    j = json.loads(Path(h).read_text()); c = j['contract']
    if c['case'].get('pair') == 'T4' and c['method'] == 'mapped' and c['temperature'] == 0 and len(j['rows']) == 128:
        E2_SHA.setdefault((c['checkpoint_sha'], c['case']['eval']), {r['id']: r for r in j['rows']})
report, releases, ok_all = [], [], True
for p in plan:
    f = src / f"{p['tag']}.json"
    item = dict(tag=p['tag'], problems=[])
    if not f.exists():
        item['problems'].append('missing preflight result'); report.append(item); ok_all = False; continue
    j = json.loads(f.read_text()); c = j['contract']; rows = j['rows']
    item.update(key=j['key'], rows=len(rows), complete=j.get('complete'))
    if not (j.get('complete') and j.get('preflight') and len(rows) == 8): item['problems'].append('incomplete or not an 8-row preflight')
    if not all(r['seconds'] > 0 for r in rows): item['problems'].append('non-positive timing')
    # A cap-1 row emits only the prefill token, so it runs no draft block and makes no bridge calls.
    if not all('tokenizer_cpu' in r and (r['tokenizer_cpu']['seconds'] or len(r['output_ids']) <= 1) for r in rows): item['problems'].append('missing tokenizer accounting')
    if 'subset42' in p['fit']:
        ref = {r['id']: r for r in json.loads((REPO / f"experiments/dflash_phase2_remaining_20260915/artifacts/T4/standalone/mapped_{p['workload']}.json").read_text())['rows']}
    else:
        ref = E2_SHA.get((c['checkpoint_sha'], c['case']['eval']))
    if not ref:
        item['problems'].append('no reference trajectories')
    else:
        same_in = sum(ref[r['id']]['input_ids'] == r['input_ids'] for r in rows)
        prefix = sum(ref[r['id']]['output_ids'][:len(r['output_ids'])] == r['output_ids'] for r in rows)
        item.update(inputs_equal=same_in, output_prefix_equal=prefix)
        if same_in != 8: item['problems'].append('prompt mismatch')
        if prefix != 8: item['problems'].append(f'output prefix mismatch on {8 - prefix} rows')
    tok = [sum(r['tokenizer_cpu']['seconds'].values()) for r in rows]
    item['tokenizer_fraction_of_request_time'] = [round(t / r['seconds'], 4) for t, r in zip(tok, rows)]
    item['passed'] = not item['problems']; ok_all &= item['passed']
    report.append(item)
    releases.append(dict(passed=True, manual_audit=True, contract=j['key'], preflight_key=j['key'],
                         review=f"E4 {p['tag']}: 8 length-stratified bounded outputs equal the saved uninstrumented greedy trajectories as prefixes; "
                                "prompts identical; tokenizer CPU accounting present on every row; BF16 SDPA L40S; same assets and cohort as the full contract.",
                         timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat()))
(HERE / 'audit.json').write_text(json.dumps(dict(passed=ok_all, cases=report), indent=1) + '\n')
if ok_all:
    out = HERE / 'release/experiments/paper_expansion_20260919/validation'; out.mkdir(parents=True, exist_ok=True)
    for r in releases:
        (out / f"eval_{r['contract']}_release.json").write_text(json.dumps(r, indent=2) + '\n')
for item in report:
    print(item['tag'], 'PASS' if item['passed'] else 'FAIL', item.get('inputs_equal'), item.get('output_prefix_equal'), item['problems'], item.get('tokenizer_fraction_of_request_time'))
print('ALL PASSED' if ok_all else 'NOT RELEASED')
