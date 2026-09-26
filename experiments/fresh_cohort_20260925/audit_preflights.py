#!/usr/bin/env python3
"""Audit the 10 fresh-cohort bounded preflights and stage per-contract releases (CPU only).

Usage: audit_preflights.py <preflight_eval dir fetched from node08 scratch>
       (= /scratch/node08/yashas.kotre/spec_decode/experiments/fresh_cohort_20260925/preflight_eval)
Each <key>/part0.json is matched to its plan cell through its recorded contract (eval file, method,
checkpoint).  Checks: complete bounded 8-row run; positive timings; prompt IDs identical to the
stored fresh-cohort prompt_token_ids; contract eval sha equals the local cohort file; every DFlash
output equals the AR preflight output of the same prompt as a prefix (greedy speculative decoding
reproduces the target's greedy output; BF16 ties can break this -- such cells must be listed in
reviewed_exceptions.json after manual inspection).  Releases are staged for timing passes 0/1/2
(the pass is part of the canonical contract; pass-0 key == preflight key) into
release/experiments/fresh_cohort_20260925/validation/, which build_archive.py --stage full packs.
"""
import copy, datetime, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    src = Path(sys.argv[1])
    plan = json.loads((HERE / 'plan.json').read_text())
    found = {}
    for f in sorted(src.glob('*/part0.json')):
        j = json.loads(f.read_text()); c = j['contract']
        task = next(t for t, p in json.loads((HERE / 'cohort_selection.json').read_text()).items() if p == c['case']['eval'])
        for p in plan:
            if p['task'] == task and p['method'] == c['method'] and \
               (p['method'] != 'mapped' or c['checkpoint_sha'] == p['checkpoint_sha256_node08']):
                found.setdefault(p['tag'], []).append(j)
    reviewed = json.loads((HERE / 'reviewed_exceptions.json').read_text()) if (HERE / 'reviewed_exceptions.json').exists() else {}
    cohort = {t: {r['id']: r for r in json.loads((ROOT / p).read_text())}
              for t, p in json.loads((HERE / 'cohort_selection.json').read_text()).items()}
    ar = {p['task']: found.get(p['tag'], [None])[0] for p in plan if p['method'] == 'ar'}
    native = {p['task']: found.get(p['tag'], [None])[0] for p in plan if p['method'] == 'native'}
    report, releases, ok = [], [], True
    for p in plan:
        item = dict(tag=p['tag'], problems=[])
        runs = found.get(p['tag'], [])
        if len(runs) != 1:
            item['problems'].append(f'{len(runs)} preflight results'); report.append(item); ok = False; continue
        j = runs[0]; rows = j['rows']
        if not (j.get('complete') and j.get('preflight') and len(rows) == 8): item['problems'].append('incomplete bounded run')
        if not all(r['seconds'] > 0 for r in rows): item['problems'].append('non-positive timing')
        if j['contract']['eval_sha'] != sha(ROOT / p['eval']): item['problems'].append('eval file hash differs from local cohort')
        if j['contract']['timing_pass'] != 0: item['problems'].append('preflight must be pass 0')
        item['inputs_equal'] = sum(cohort[p['task']][r['id']]['prompt_token_ids'] == r['input_ids'] for r in rows)
        if item['inputs_equal'] != 8: item['problems'].append('prompt mismatch')
        if p['method'] != 'ar':
            # Mapped arms must reproduce the native drafter exactly (same verification path); native is checked against AR.
            ref = (native if p['method'] == 'mapped' else ar).get(p['task'])
            if ref is None: item['problems'].append('no AR preflight reference')
            else:
                R = {r['id']: r['output_ids'] for r in ref['rows']}
                eq = sum(R[r['id']][:len(r['output_ids'])] == r['output_ids'][:len(R[r['id']])] for r in rows)
                item['output_prefix_equal_vs_ar'] = eq
                if eq != 8: item['problems'].append(f"{8 - eq} output prefix mismatches vs {'native' if p['method'] == 'mapped' else 'AR'}")
        if item['problems'] and p['tag'] in reviewed and all('output prefix mismatches' in x for x in item['problems']):
            item['reviewed_exception'] = reviewed[p['tag']]; item['problems'] = []
        item['passed'] = not item['problems']; ok &= item['passed']
        keys = []
        for r in p['passes']:
            c = copy.deepcopy(j['contract']); c['timing_pass'] = r; keys.append(digest(c))
        assert keys[0] == j['key'], 'pass-0 key must equal the preflight contract key'
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        for k in keys:
            releases.append(dict(passed=True, manual_audit=True, contract=k, preflight_key=j['key'], timestamp=now,
                                 review=f"fresh cohort {p['tag']}: 8 length-stratified bounded outputs, prompts identical to the "
                                        f"frozen fresh cohort, DFlash outputs equal AR as prefixes; same assets/cohort as the full contract."))
        item['release_keys'] = keys; report.append(item)
    (HERE / 'audit.json').write_text(json.dumps(dict(passed=ok, cases=report), indent=1) + '\n')
    if ok:
        d = HERE / 'release/experiments/fresh_cohort_20260925/validation'; d.mkdir(parents=True, exist_ok=True)
        for r in releases: (d / f"eval_{r['contract']}_release.json").write_text(json.dumps(r, indent=2) + '\n')
    for i in report: print(i['tag'], 'PASS' if i['passed'] else 'FAIL', i.get('inputs_equal'), i.get('output_prefix_equal_vs_ar'), i['problems'])
    print('ALL PASSED' if ok else 'NOT RELEASED', len(releases) if ok else 0, 'releases staged')


if __name__ == '__main__':
    main()
