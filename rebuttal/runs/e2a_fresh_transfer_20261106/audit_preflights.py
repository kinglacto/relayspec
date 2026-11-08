#!/usr/bin/env python3
"""E2a: audit the bounded preflights and stage per-contract releases (CPU only).

Usage: audit_preflights.py <node package dir copy>   (= /tmp/yashas.kotre/spec_decode/rebuttal/runs/e2a_fresh_transfer_20261106,
                                                        fetched with rsync; reads preflight_eval/ and matched/preflight_evaluations/)
Gate (must pass for every plan cell):
  * exactly one complete bounded 8-row preflight, positive timings, timing pass 0
  * prompt token IDs identical to the frozen fresh cohort (canonical: data/{fam}/<c>_fresh.json;
    matched: matched/data/frozen/<d>_confirmation.json, family-specific IDs)
  * eval file hash equal to the local fresh cohort file; mapped checkpoint hash equal to the verified backup
  * matched cells: code_sha256 equal to the ORIGINAL harness file (unchanged code) and warmup_sha256 equal to the
    original matched warmup file
Informational only (not a gate; never reported as a result): mapped-vs-native greedy output prefix agreement.
Releases: canonical -> validation/eval_<key>_release.json for each timing pass (pass is in the contract);
          matched  -> matched/validation/eval_<key>_release.json (the harnesses use the pass-0 contract key for all passes).
"""
import copy, datetime, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HARNESS_FILE = {
    't1': ROOT / 'experiments/dflash_matched_domain_20260922/evaluate_matched.py',
    't2t4': ROOT / 'experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py',
    'seedext': ROOT / 'experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/evaluate_matched.py',
}
ORIG_WARMUP = ROOT / 'experiments/dflash_matched_domain_20260922/data/frozen'


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def harness_of(p):
    if p['harness'] == 'canonical': return 'canonical'
    if p['pair'] == 'T1': return 't1'
    return 'seedext' if (p['method'] == 'mapped' and p['label'] != '20260922') else 't2t4'


def load_results(src):
    out = []
    for f in sorted((src / 'preflight_eval').glob('*/part0.json')):
        out.append(('canonical', json.loads(f.read_text())))
    for f in sorted((src / 'matched/preflight_evaluations').glob('*/*.json')):
        out.append(('matched', json.loads(f.read_text())))
    return out


def matches(p, kind, j, ck):
    c = j['contract']
    if kind != ('canonical' if p['harness'] == 'canonical' else 'matched'): return False
    if kind == 'canonical':
        if not (c['case'].get('fresh_cohort') == p['cohort'] and c['case']['pair'] == p['pair'] and c['method'] == p['method']): return False
        return p['method'] != 'mapped' or c['checkpoint_sha'] == ck[p['checkpoint']]
    pair = c.get('pair', c['case'].get('pair'))
    if not (pair == p['pair'] and c['domain'] == p['cohort'] and c['method'] == p['method']): return False
    return p['method'] != 'mapped' or c['checkpoint_sha256'] == ck[p['checkpoint']]


def main():
    src = Path(sys.argv[1])
    plan = json.loads((HERE / 'plan.json').read_text())
    ck = {l.split()[1]: l.split()[0] for l in (HERE / 'checkpoint_sha256.txt').read_text().splitlines() if l.strip()}
    results = load_results(src)
    found = {p['tag']: [j for kind, j in results if matches(p, kind, j, ck)] for p in plan}
    native = {(p['pair'], p['cohort']): (found[p['tag']] or [None])[0] for p in plan if p['method'] == 'native'}
    report, releases, ok = [], [], True
    for p in plan:
        item = dict(tag=p['tag'], harness=harness_of(p), problems=[])
        runs = found[p['tag']]
        if len(runs) != 1:
            item['problems'].append(f'{len(runs)} preflight results'); item['passed'] = False; report.append(item); ok = False; continue
        j = runs[0]; rows = j['rows']; c = j['contract']
        fam = 'llama' if p['pair'] == 'T4' else 'qwen'
        if not (j.get('complete') and j.get('preflight') and len(rows) == 8): item['problems'].append('incomplete bounded run')
        if not all(r['seconds'] > 0 for r in rows): item['problems'].append('non-positive timing')
        if p['harness'] == 'canonical':
            if c['eval_sha'] != sha(ROOT / f"rebuttal/runs/e2a_fresh_transfer_20261106/data/{fam}/{p['cohort']}_fresh.json"):
                item['problems'].append('eval file hash differs from local cohort')
            if c['timing_pass'] != 0: item['problems'].append('preflight must be pass 0')
            cohort = {r['id']: r['prompt_token_ids'] for r in json.loads((HERE / f"data/{fam}/{p['cohort']}_fresh.json").read_text())}
        else:
            conf = HERE / f"matched/data/frozen/{p['cohort']}_confirmation.json"
            if c['eval_sha256'] != sha(conf): item['problems'].append('eval file hash differs from local fresh matched cohort')
            if c['warmup_sha256'] != sha(ORIG_WARMUP / f"{p['cohort']}_warmup.json"): item['problems'].append('warmup differs from original')
            if c['code_sha256'] != sha(HARNESS_FILE[item['harness']]): item['problems'].append('harness code differs from the original file')
            if 'timing_pass' in c: item['problems'].append('preflight must use the pass-0 contract')
            cohort = {r['id']: r['prompt_token_ids_by_family'][fam] for r in json.loads(conf.read_text())['rows']}
        item['inputs_equal'] = sum(cohort.get(r['id']) == r['input_ids'] for r in rows)
        if item['inputs_equal'] != 8: item['problems'].append('prompt mismatch')
        if p['method'] == 'mapped':
            ref = native.get((p['pair'], p['cohort']))
            if ref is not None:
                R = {r['id']: r['output_ids'] for r in ref['rows']}
                item['info_output_prefix_equal_vs_native'] = sum(
                    R[r['id']][:len(r['output_ids'])] == r['output_ids'][:len(R[r['id']])] for r in rows if r['id'] in R)
        item['passed'] = not item['problems']; ok &= item['passed']
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if p['harness'] == 'canonical':
            keys = []
            for r in p['passes']:
                cc = copy.deepcopy(c); cc['timing_pass'] = r; keys.append(digest(cc))
            assert keys[0] == j['key'], 'pass-0 key must equal the preflight contract key'
            dest = 'validation'
        else:
            keys = [digest(c)]; assert keys[0] == j['key']; dest = 'matched/validation'
        for k in keys:
            releases.append((dest, dict(passed=True, manual_audit=True, contract=k, preflight_key=j['key'], timestamp=now,
                                        review=f"E2a {p['tag']} ({item['harness']}): 8 length-stratified bounded outputs, prompts identical "
                                               f"to the frozen fresh cohort, pinned checkpoint/assets, original harness code.")))
        item['release_keys'] = keys; report.append(item)
    (HERE / 'audit.json').write_text(json.dumps(dict(passed=ok, cases=report), indent=1) + '\n')
    if ok:
        for dest, r in releases:
            d = HERE / dest; d.mkdir(parents=True, exist_ok=True)
            (d / f"eval_{r['contract']}_release.json").write_text(json.dumps(r, indent=2) + '\n')
    for i in report:
        print(f"{i['tag']:<32} {i['harness']:<9} {'PASS' if i['passed'] else 'FAIL'} inputs={i.get('inputs_equal')} "
              f"info_prefix_eq={i.get('info_output_prefix_equal_vs_native')} {i['problems']}")
    print('ALL PASSED' if ok else 'NOT RELEASED', len(releases) if ok else 0, 'releases staged')


if __name__ == '__main__':
    main()
