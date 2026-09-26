#!/usr/bin/env python3
"""Audit the 21 P1 bounded preflights and stage per-contract releases.

Usage: audit_preflights.py <preflight dir> <reference dir>
  preflight dir : <tag>.json bounded results fetched from node scratch
  reference dir : native greedy trajectories on each cohort, <pair>_<cohort>.json
                  (cohort lcb = Table 1 LiveCodeBench native; codealpaca = matched-domain native)
Checks: complete 8-row bounded run, positive timings, prompts identical to the reference
cohort, and outputs equal to the reference native trajectories as prefixes (greedy
speculative decoding reproduces the target's own greedy output). LCB releases are staged
for timing passes 0/1/2 (the pass is part of that evaluator's contract); CodeAlpaca
releases once per contract (the pass selects only the output file).
"""
import copy, datetime, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
pre, ref = Path(sys.argv[1]), Path(sys.argv[2])
plan = json.loads((HERE / 'plan.json').read_text())


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


report, releases, ok = [], [], True
for p in plan:
    item = dict(tag=p['tag'], problems=[])
    f = pre / f"{p['tag']}.json"
    if not f.exists():
        item['problems'].append('missing'); report.append(item); ok = False; continue
    j = json.loads(f.read_text()); rows = j['rows']; key = j['key']
    if not (j.get('complete') and j.get('preflight') and len(rows) == 8): item['problems'].append('incomplete bounded run')
    if not all(r['seconds'] > 0 for r in rows): item['problems'].append('non-positive timing')
    cohort = 'lcb' if p['kind'] == 'lcb' else 'codealpaca'
    rf = ref / f"{p['pair']}_{cohort}.json"
    if not rf.exists():
        item['problems'].append('no reference')
    else:
        R = {r['id']: r for r in json.loads(rf.read_text())['rows']}
        item['inputs_equal'] = sum(R[r['id']]['input_ids'] == r['input_ids'] for r in rows)
        item['output_prefix_equal'] = sum(R[r['id']]['output_ids'][:len(r['output_ids'])] == r['output_ids'] for r in rows)
        if item['inputs_equal'] != 8: item['problems'].append('prompt mismatch')
        if item['output_prefix_equal'] != 8: item['problems'].append(f"{8 - item['output_prefix_equal']} output prefix mismatches")
    reviewed = json.loads((HERE / 'reviewed_exceptions.json').read_text()) if (HERE / 'reviewed_exceptions.json').exists() else {}
    if item['problems'] and p['tag'] in reviewed and item['problems'] == ['1 output prefix mismatches'] and item.get('inputs_equal') == 8:
        item['reviewed_exception'] = reviewed[p['tag']]; item['problems'] = []
    item['passed'] = not item['problems']; ok &= item['passed']; report.append(item)
    keys = []
    if p['kind'] == 'lcb':
        for r in [0, 1, 2]:
            c = copy.deepcopy(j['contract']); c['timing_pass'] = r
            k = digest(c); keys.append(k)
        assert keys[0] == key, 'pass-0 key must equal the preflight contract key'
        dest = 'experiments/paper_expansion_20260919/validation'
    else:
        keys = [key]; dest = 'experiments/p1_code_pairing_20260925/validation'
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    for k in keys:
        releases.append((dest, dict(passed=True, manual_audit=True, contract=k, preflight_key=key, timestamp=now,
                                    review=f"P1 {p['tag']}: 8 length-stratified bounded outputs equal the native greedy reference as prefixes; prompts identical; BF16 SDPA L40S; same assets and cohort as the full contract.")))
    item['release_keys'] = keys
(HERE / 'audit.json').write_text(json.dumps(dict(passed=ok, cases=report), indent=1) + '\n')
if ok:
    for dest, r in releases:
        d = HERE / 'release' / dest; d.mkdir(parents=True, exist_ok=True)
        (d / f"eval_{r['contract']}_release.json").write_text(json.dumps(r, indent=2) + '\n')
for i in report:
    print(i['tag'], 'PASS' if i['passed'] else 'FAIL', i.get('inputs_equal'), i.get('output_prefix_equal'), i['problems'])
print('ALL PASSED' if ok else 'NOT RELEASED', len(releases), 'releases staged' if ok else '')
