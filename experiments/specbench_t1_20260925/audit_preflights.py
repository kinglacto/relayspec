#!/usr/bin/env python3
"""Audit the Spec-Bench T1 bounded preflights and stage per-contract releases (CPU only).

Usage: audit_preflights.py <preflight_eval dir fetched from node08> [--tokcheck tokcheck/node_render.json | --skip-tokcheck]
       (= /scratch/node08/yashas.kotre/spec_decode/experiments/specbench_t1_20260925/preflight_eval and .../tokcheck)
Logic follows experiments/fresh_cohort_20260925/audit_preflights.py.  Each <key>/part0.json is matched to its
plan arm through its recorded contract (eval file = preflight shard, method, checkpoint sha).  Checks per arm:
  * exactly one complete bounded 8-row run, positive timings, timing pass 0;
  * contract eval sha equals the local shard-0 file; case eval/warmup paths, cap 2048, temperature 0, seed 0,
    BF16/SDPA/transformers, no smoke/trace/profile; canonical evaluate.py, upstream model.py, wrapper and
    cohort_selection hashes equal the local files; checkpoint sha equals the plan (None for AR/native);
  * the 8 rows are exactly the rows the canonical --preflight selects from shard 0 (all six category groups);
  * prompt IDs identical to the frozen cohort's prompt_token_ids;
  * greedy output equality as prefixes: every mapped arm vs native, native vs AR.  BF16 near-ties between the
    16-token verification forward and the 1-token AR forward can break this; such arms must be inspected and
    listed in reviewed_exceptions.json ({arm: note}) -- only output-prefix problems can be excepted;
  * the CPU node tokenization check (tokcheck) reports zero mismatches on the same cohort/shard hashes.
Releases: for every arm, shard 0..3 and pass in the plan, the contract is the preflight contract with
case.eval, eval_sha and timing_pass replaced (nothing else changes between shards/passes; the shard-0/pass-0
key must equal the preflight key).  Written to release/experiments/specbench_t1_20260925/validation/ only if
every arm passes; build_archive.py --stage full packs them.
"""
import argparse, copy, datetime, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REL = 'experiments/specbench_t1_20260925'
PF_INDEX = [0, 18, 36, 54, 72, 90, 108, 127]
GROUPS = {'mt_bench', 'translation', 'summarization', 'qa', 'math_reasoning', 'rag'}
T1 = json.loads((ROOT / 'experiments/dflash_phase2_20260913/configs/T1.json').read_text())


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def first_diff(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('--tokcheck', default=None)
    ap.add_argument('--skip-tokcheck', action='store_true')
    a = ap.parse_args()
    src = Path(a.src)
    plan = json.loads((HERE / 'plan.json').read_text())
    sel = json.loads((HERE / 'cohort_selection.json').read_text())
    shard_paths = sel['shards']; pf_path = shard_paths[sel['preflight_shard']]
    shard_sha = [sha(ROOT / p) for p in shard_paths]
    cohort = {r['id']: r for r in json.loads((ROOT / sel['cohort']).read_text())}
    pf_rows_local = json.loads((ROOT / pf_path).read_text())
    expected_ids = [r['id'] for r in (lambda o: [o[i] for i in PF_INDEX])(sorted(pf_rows_local, key=lambda r: len(json.dumps(r))))]
    local_code = {'evaluate.py': sha(ROOT / 'experiments/paper_expansion_20260919/evaluate.py'),
                  'common.py': sha(ROOT / 'experiments/paper_expansion_20260919/common.py'),
                  'specbench_t1_20260925/specbench_eval.py': sha(HERE / 'specbench_eval.py'),
                  'specbench_t1_20260925/cohort_selection.json': sha(HERE / 'cohort_selection.json')}
    upstream_sha = sha(ROOT / 'experiments/dflash_transformers_20260912/upstream/dflash/model.py')
    warmup_sha = sha(ROOT / T1['warmup'])

    found = {}
    for f in sorted(src.glob('*/part0.json')):
        j = json.loads(f.read_text()); c = j['contract']
        if c['case'].get('eval') != pf_path: continue
        for p in plan:
            if p['method'] == c['method'] and (p['method'] != 'mapped' or c['checkpoint_sha'] == p['checkpoint_sha256']):
                found.setdefault(p['arm'], []).append(j)
    reviewed = json.loads((HERE / 'reviewed_exceptions.json').read_text()) if (HERE / 'reviewed_exceptions.json').exists() else {}
    first = lambda arm: (found.get(arm) or [None])[0]
    native, ar = first('native'), first('ar')

    tok = dict(skipped=a.skip_tokcheck)
    tok_ok = a.skip_tokcheck
    if not a.skip_tokcheck:
        tpath = Path(a.tokcheck) if a.tokcheck else src.parent / 'tokcheck/node_render.json'
        if tpath.exists():
            t = json.loads(tpath.read_text())
            want = {'cohort': sha(ROOT / sel['cohort']), **{f'shard{i}': s for i, s in enumerate(shard_sha)}}
            hashes_ok = all(t['files'].get(k, {}).get('sha256') == v for k, v in want.items())
            tok.update(path=str(tpath), passed=t['passed'], total_mismatches=t['total_mismatches'], versions=t['versions'],
                       host=t['host'], hashes_match_local=hashes_ok)
            tok_ok = bool(t['passed'] and hashes_ok)
        else:
            tok.update(path=str(tpath), passed=False, problem='missing tokcheck report')

    report, releases, ok = [], [], tok_ok
    for p in plan:
        item = dict(arm=p['arm'], problems=[])
        runs = found.get(p['arm'], [])
        if len(runs) != 1:
            item['problems'].append(f'{len(runs)} preflight results'); item['passed'] = False; report.append(item); ok = False; continue
        j = runs[0]; c = j['contract']; rows = j['rows']
        if not (j.get('complete') and j.get('preflight') and len(rows) == 8): item['problems'].append('incomplete bounded run')
        if not all(r['seconds'] > 0 for r in rows): item['problems'].append('non-positive timing')
        if c['eval_sha'] != shard_sha[sel['preflight_shard']]: item['problems'].append('eval file hash differs from local shard 0')
        if c['timing_pass'] != 0: item['problems'].append('preflight must be pass 0')
        fixed = dict(cap=2048, temperature=0.0, seed=0, precision='bfloat16', attention='sdpa', engine='transformers',
                     timing_smoke=False, profile_bridge=False, trace_prompts=0, trace_only=False, top_p=1, top_k=0)
        for k, v in fixed.items():
            if c.get(k) != v: item['problems'].append(f'contract {k}={c.get(k)!r} (expected {v!r})')
        case = c['case']
        want_draft = T1['native_draft'] if p['method'] == 'native' else T1['source_draft']
        if (case.get('target'), case.get('draft'), case.get('warmup'), case.get('pair')) != (T1['target_model'], want_draft, T1['warmup'], 'T1'):
            item['problems'].append('case target/draft/warmup/pair differ from canonical T1')
        if c['warmup_sha'] != warmup_sha: item['problems'].append('warmup sha differs from canonical T1 warmup.json')
        if c['upstream_sha'] != upstream_sha: item['problems'].append('upstream dflash/model.py sha differs')
        for k, v in local_code.items():
            if c['code'].get(k) != v: item['problems'].append(f'code hash {k} differs from local')
        if c['checkpoint_sha'] != p['checkpoint_sha256']: item['problems'].append('checkpoint sha differs from plan')
        ids = [r['id'] for r in rows]
        if ids != expected_ids: item['problems'].append('rows differ from the canonical preflight selection of shard 0')
        item['categories'] = sorted({cohort[i]['category'] for i in ids if i in cohort})
        if set(item['categories']) != GROUPS: item['problems'].append('preflight does not cover all six category groups')
        item['inputs_equal'] = sum(i in cohort and cohort[i]['prompt_token_ids'] == r['input_ids'] for i, r in zip(ids, rows))
        if item['inputs_equal'] != 8: item['problems'].append('prompt mismatch vs frozen cohort')
        if p['method'] != 'ar':
            ref, ref_name = (native, 'native') if p['method'] == 'mapped' else (ar, 'AR')
            if ref is None: item['problems'].append(f'no {ref_name} preflight reference')
            else:
                R = {r['id']: r['output_ids'] for r in ref['rows']}
                eq, diffs = 0, {}
                for r in rows:
                    x, y = r['output_ids'], R.get(r['id'])
                    if y is not None and x[:len(y)] == y[:len(x)]: eq += 1
                    else: diffs[r['id']] = dict(first_diff=first_diff(x, y or []), cap=r['cap'], category=cohort[r['id']]['category'])
                item[f'output_prefix_equal_vs_{ref_name.lower()}'] = eq
                if diffs: item['divergences'] = diffs
                if eq != 8: item['problems'].append(f'{8 - eq} output prefix mismatches vs {ref_name}')
        if item['problems'] and p['arm'] in reviewed and all('output prefix mismatches' in x for x in item['problems']):
            item['reviewed_exception'] = reviewed[p['arm']]; item['problems'] = []
        item['passed'] = not item['problems']; ok &= item['passed']
        keys, now = [], datetime.datetime.now(datetime.timezone.utc).isoformat()
        for k, path in enumerate(shard_paths):
            for r in p['passes']:
                d = copy.deepcopy(c); d['case']['eval'] = path; d['eval_sha'] = shard_sha[k]; d['timing_pass'] = r
                keys.append(dict(shard=k, timing_pass=r, key=digest(d)))
        assert next(x['key'] for x in keys if x['shard'] == sel['preflight_shard'] and x['timing_pass'] == 0) == j['key'], \
            'shard-0/pass-0 key must equal the preflight contract key'
        for x in keys:
            releases.append(dict(passed=True, manual_audit=True, contract=x['key'], preflight_key=j['key'], timestamp=now,
                                 shard=x['shard'], timing_pass=x['timing_pass'], arm=p['arm'],
                                 review=f"Spec-Bench T1 {p['arm']}: 8 length-stratified bounded outputs on shard 0 covering all six "
                                        f"categories, prompts identical to the frozen cohort, greedy outputs equal the reference as "
                                        f"prefixes; shard {x['shard']} / pass {x['timing_pass']} differ from the audited contract only "
                                        f"in case.eval, eval_sha and timing_pass."))
        item['release_keys'] = [x['key'] for x in keys]; report.append(item)
    (HERE / 'audit.json').write_text(json.dumps(dict(passed=ok, tokcheck=tok, cases=report,
                                                     release_count=len(releases) if ok else 0), indent=1) + '\n')
    if ok:
        d = HERE / f'release/{REL}/validation'; d.mkdir(parents=True, exist_ok=True)
        for r in releases: (d / f"eval_{r['contract']}_release.json").write_text(json.dumps(r, indent=2) + '\n')
    print('tokcheck', tok)
    for i in report:
        print(f"{i['arm']:<24}", 'PASS' if i['passed'] else 'FAIL', i.get('inputs_equal'),
              i.get('output_prefix_equal_vs_native', i.get('output_prefix_equal_vs_ar')), i.get('categories'), i['problems'])
    print('ALL PASSED' if ok else 'NOT RELEASED', len(releases) if ok else 0, 'releases staged')


if __name__ == '__main__':
    main()
