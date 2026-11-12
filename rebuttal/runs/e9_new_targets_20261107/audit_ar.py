#!/usr/bin/env python3
"""E9 Amendment A3: AR gates (CPU, local). Writes new files only (refuses to overwrite).

  python3 audit_ar.py --stage preflight <node package copy>  -> audit/ar_preflight_audit.json + 6 AR releases
  python3 audit_ar.py --stage full <node package copy>       -> audit/ar_full_audit.json

The node copy needs preflight_eval/<key>/ (AR and E9 native preflights) for --stage preflight, and evaluations/<key>/
(the AR shards and E9's native records) for --stage full.
Expected AR contract of (target, pass) = the audited E9 native template of the target (validation/eval_templates.json)
with exactly method='ar', timing_pass=pass and the added code-map entry e9/e9_ar_eval.py (= the local file's SHA-256).
"""
import argparse
import copy
import datetime
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_e9 import ROOT, DOMAINS, EVAL, NATIVE_PASSES, digest, read, sha, write  # noqa: E402

WORKERS = 8
TEMPLATES = read(HERE / 'validation/eval_templates.json')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def ar_contract(d, p):
    c = copy.deepcopy(TEMPLATES[f'{d}/native'])
    c['method'] = 'ar'; c['timing_pass'] = p; c['code']['e9/e9_ar_eval.py'] = sha(HERE / 'e9_ar_eval.py')
    return c


def native_key(d, p):
    c = copy.deepcopy(TEMPLATES[f'{d}/native']); c['timing_pass'] = p
    return digest(c)


def new_file(path, value):
    assert not Path(path).exists(), f'refusing to overwrite {path}'
    write(path, value)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare_outputs(ar_rows, ref_rows):
    ref = {r['id']: r for r in ref_rows}
    same = [r['id'] for r in ar_rows if ref[r['id']]['output_ids'] == r['output_ids']]
    diffs = {r['id']: dict(first_divergence=first_diff(r['output_ids'], ref[r['id']]['output_ids']), ar_len=len(r['output_ids']),
                           ref_len=len(ref[r['id']]['output_ids'])) for r in ar_rows if r['id'] not in same}
    return dict(identical=len(same), compared=len(ar_rows), differing=diffs)


def preflight(src):
    report, ok = [], True
    for d in DOMAINS:
        key = digest(ar_contract(d, 0)); item = dict(target=d, key=key, problems=[])
        f = src / 'preflight_eval' / key / 'part0.json'
        if not f.exists():
            item['problems'].append(f'missing {f}'); ok = False; report.append(item); continue
        j = read(f); rows = j['rows']
        if not (j['complete'] and j['preflight'] and j['workers'] == 1 and len(rows) == 8 and all(r['seconds'] > 0 for r in rows)):
            item['problems'].append('incomplete bounded run / timings')
        if j['key'] != key or digest(j['contract']) != key or j['contract'] != ar_contract(d, 0):
            diff = sorted(k for k in set(j['contract']) | set(ar_contract(d, 0)) if j['contract'].get(k) != ar_contract(d, 0).get(k))
            item['problems'].append(f'contract differs from the expected AR contract: {diff}')
        if any(set(r['acceptance_lengths']) - {1} for r in rows):
            item['problems'].append('AR acceptance lengths other than 1')
        nf = src / 'preflight_eval' / native_key(d, 0) / 'part0.json'
        if nf.exists():
            nat = read(nf)['rows']
            item['ids_equal_native_preflight'] = [r['id'] for r in rows] == [r['id'] for r in nat]
            item['inputs_equal_native_preflight'] = sum(a['input_ids'] == b['input_ids'] for a, b in zip(rows, nat))
            item['caps'] = [r['cap'] for r in rows]
            if not item['ids_equal_native_preflight'] or item['inputs_equal_native_preflight'] != 8 or item['caps'] != [r['cap'] for r in nat]:
                item['problems'].append('prompts / caps differ from the E9 native preflight')
            item['info_outputs_vs_native_preflight'] = compare_outputs(rows, nat)
        else:
            item['problems'].append(f'E9 native preflight not in the copy: {nf}')
        item.update(gpu_name=j.get('gpu_name'), job_id=j.get('job_id'), tps=[round(len(r['output_ids']) / r['seconds'], 3) for r in rows],
                    output_tokens=[len(r['output_ids']) for r in rows])
        item['passed'] = not item['problems']; ok &= item['passed']; report.append(item)
    new_file(HERE / 'audit/ar_preflight_audit.json', dict(passed=ok, cases=report, timestamp=now()))
    for i in report:
        print(i['target'], 'PASS' if i.get('passed') else 'FAIL', i['problems'], i.get('gpu_name'), i.get('job_id'),
              'outputs identical to native preflight:', i.get('info_outputs_vs_native_preflight', {}).get('identical'))
    if not ok:
        print('NOT RELEASED'); return
    for d in DOMAINS:
        for p in NATIVE_PASSES:
            k = digest(ar_contract(d, p))
            new_file(HERE / 'validation' / f'eval_{k}_release.json',
                     dict(passed=True, manual_audit=True, contract=k, timestamp=now(),
                          review=f'E9 A3 AR {d} pass {p}: audited E9 native template with method=ar, timing_pass={p} and the '
                                 f'e9/e9_ar_eval.py code entry; bounded AR preflight passed (audit/ar_preflight_audit.json).'))
    print('RELEASED', len(DOMAINS) * len(NATIVE_PASSES), 'AR evaluations')


def merged(src, d, p):
    key = digest(ar_contract(d, p)); base = src / 'evaluations' / key; problems = []; rows = []; meta = []
    want_ids = sorted(r.get('group_id', r.get('id')) for r in read(ROOT / EVAL[d]))
    for w in range(WORKERS):
        f = base / f'part{w}.json'
        if not f.exists():
            problems.append(f'missing part{w}'); continue
        j = read(f)
        if not (j['complete'] and j['workers'] == WORKERS and j['worker'] == w and j['key'] == key and not j['preflight']):
            problems.append(f'part{w}: incomplete / wrong shard metadata')
        if j['contract'] != ar_contract(d, p) or digest(j['contract']) != key:
            problems.append(f'part{w}: contract differs')
        if len(j['rows']) != len(want_ids) // WORKERS:
            problems.append(f'part{w}: {len(j["rows"])} rows')
        rows += j['rows']; meta.append(dict(worker=w, job_id=j.get('job_id'), gpu_name=j.get('gpu_name'), rows=len(j['rows'])))
    ids = [r['id'] for r in rows]
    if sorted(ids) != want_ids:
        problems.append(f'prompt ids: {len(ids)} rows, {len(set(ids))} distinct, equal to the evaluation file: {sorted(set(ids)) == want_ids}')
    if any(r['seconds'] <= 0 or r['cap'] != 2048 or not r['timing_usable'] for r in rows):
        problems.append('non-positive timing / cap / unusable timing')
    if any(set(r['acceptance_lengths']) - {1} for r in rows):
        problems.append('AR acceptance lengths other than 1')
    return key, rows, meta, problems


def full(src):
    report, ok = [], True
    for d in DOMAINS:
        for p in NATIVE_PASSES:
            key, rows, meta, problems = merged(src, d, p)
            item = dict(target=d, timing_pass=p, key=key, shards=meta, problems=problems)
            if not (HERE / 'validation' / f'eval_{key}_release.json').exists():
                item['problems'].append('no release')
            nf = src / 'evaluations' / native_key(d, p) / 'part0.json'
            if nf.exists() and len(rows) == 128:
                item['info_outputs_vs_e9_native_same_pass'] = {k: v for k, v in compare_outputs(rows, read(nf)['rows']).items() if k != 'differing'}
            item['passed'] = not item['problems']; ok &= item['passed']; report.append(item)
    new_file(HERE / 'audit/ar_full_audit.json', dict(passed=ok, cases=report, timestamp=now()))
    for i in report:
        print(i['target'], i['timing_pass'], 'PASS' if i['passed'] else 'FAIL', i['problems'], sorted({m['gpu_name'] for m in i['shards']}),
              i.get('info_outputs_vs_e9_native_same_pass'))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'full'], required=True); ap.add_argument('src')
    a = ap.parse_args()
    (preflight if a.stage == 'preflight' else full)(Path(a.src))


if __name__ == '__main__':
    main()
