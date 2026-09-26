#!/usr/bin/env python3
"""Audit the full T=1 timing passes before aggregation (CPU only).

Usage: audit_full.py [--pairs T1[,T2,T4]] <evaluations dir> [<dir> ...]
  dirs = rsync copies of .../experiments/temp1_domain_pairing_20260925/evaluations from node08 (T1, T2) and
  node09 (T4).  Every */part0.json below them is read.
Hard checks per arm and pass (default 0, 1, 2; --passes 0 when only pass 0 was run):
  - exactly one complete, non-preflight result whose key == digest(contract) == directory name and equals the
    released key staged by audit_preflights.py (i.e. the contract is the audited preflight contract with only
    timing_pass changed: same assets, code, cohort, checkpoint, sampler)
  - 128 rows in cohort order, ids and input_ids identical to the frozen cohort
  - 0 < len(output) <= 2048, == 2048 when finish_reason is 'length'; positive seconds; acceptance in 1..16;
    untraced timing rows
  - reproducibility: output_ids and acceptance_lengths of passes 1 and 2 identical to pass 0 (every existing
    Table-1 T=1 arm reproduces exactly across passes, also across jobs)
  - sampler consistency: the first token of every prompt equals the native reference's first token
Informational: GPU names / job ids per pass, preflight outputs as prefixes of the pass-0 outputs, number of
outputs identical to native.  Waivers: reviewed_exceptions.json {"<tag>": note} (reproducibility/first-token only).
Writes full_audit.json (or full_audit_<pairs>.json).
"""
import argparse, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--pairs', default='T1,T2,T4'); ap.add_argument('dirs', nargs='+')
    ap.add_argument('--preflight-dirs', nargs='*', default=[], help='optional preflight_eval copies for the prefix check')
    ap.add_argument('--out', help='default: full_audit.json / full_audit_<pairs>.json in this folder')
    ap.add_argument('--passes', default='0,1,2', help='timing passes to audit (2026-09-26: the user kept only pass 0)')
    a = ap.parse_args()
    pairs = [p for p in ('T1', 'T2', 'T4') if p in a.pairs.split(',')]
    passes = [int(x) for x in a.passes.split(',')]
    plan = [p for p in json.loads((HERE / 'plan.json').read_text()) if p['pair'] in pairs]
    audits = [json.loads(f.read_text()) for f in sorted(HERE.glob('audit*.json'))]
    released = {c['tag']: c['release_keys'] for au in audits if au.get('passed') for c in au['cases']}
    reviewed = json.loads((HERE / 'reviewed_exceptions.json').read_text()) if (HERE / 'reviewed_exceptions.json').exists() else {}
    reused = json.loads((HERE / 'reused_natives.json').read_text())['references']
    by_key = {}
    for d in a.dirs:
        for f in sorted(Path(d).rglob('part0.json')):
            j = json.loads(f.read_text())
            if not j.get('preflight'): by_key.setdefault(j['key'], []).append((f, j))
    pre = {}
    for d in a.preflight_dirs:
        for f in sorted(Path(d).rglob('part0.json')):
            j = json.loads(f.read_text()); pre[j['key']] = j
    runs = {}
    for p in plan:
        for r, k in enumerate(released.get(p['tag'], [])):
            runs[(p['tag'], r)] = by_key.get(k, [])
    natives = {}
    for p in plan:
        if p['method'] == 'native' and len(runs.get((p['tag'], 0), [])) == 1:
            natives[(p['pair'], p['cohort'])] = {x['id']: x['output_ids'] for x in runs[(p['tag'], 0)][0][1]['rows']}
    for k, v in reused.items():
        if v['reusable']:
            pair, cohort = k.split('/')
            natives.setdefault((pair, cohort), {x['id']: x['output_ids'] for x in json.loads((ROOT / v['passes']['0']['file']).read_text())['rows']})
    report, ok = [], True
    for p in plan:
        item = dict(tag=p['tag'], problems=[], waivable=[], passes={})
        cohort = json.loads((ROOT / p['eval']).read_text())
        if p['tag'] not in released: item['problems'].append('no passed preflight audit / releases for this arm')
        base = None
        for r in passes:
            got = runs.get((p['tag'], r), [])
            if len(got) != 1:
                item['problems'].append(f'pass {r}: {len(got)} results'); continue
            f, j = got[0]; c = j['contract']; rows = j['rows']
            P = item['problems']
            if not (j.get('complete') and len(rows) == 128 and j['key'] == digest(c) == f.parent.name and c['timing_pass'] == r):
                P.append(f'pass {r}: incomplete or key/pass mismatch')
            if [x['id'] for x in rows] != [x['id'] for x in cohort] or [x['input_ids'] for x in rows] != [x['prompt_token_ids'] for x in cohort]:
                P.append(f'pass {r}: prompt ids/tokens differ from the frozen cohort')
            for x in rows:
                n = len(x['output_ids'])
                if not (0 < n <= 2048) or (x['finish_reason'] == 'length' and n != 2048) or x['finish_reason'] not in ('stop', 'length') \
                        or not x['seconds'] > 0 or not all(1 <= v <= 16 for v in x['acceptance_lengths']) \
                        or not x.get('timing_usable', True) or x.get('trace_instrumented'):
                    P.append(f"pass {r}: bad row {x['id'][:8]}"); break
            item['passes'][r] = dict(job_id=j.get('job_id'), gpu=j.get('gpu_name'), seconds=sum(x['seconds'] for x in rows))
            if base is None:
                base = rows
                if r != 0: P.append('pass 0 missing: reproducibility compared against the first available pass')
            else:
                same_out = sum(x['output_ids'] == y['output_ids'] for x, y in zip(rows, base))
                same_acc = sum(x['acceptance_lengths'] == y['acceptance_lengths'] for x, y in zip(rows, base))
                item['passes'][r].update(outputs_equal_pass0=same_out, acceptance_equal_pass0=same_acc)
                if same_out != 128 or same_acc != 128: item['waivable'].append(f'pass {r}: {128 - same_out} outputs / {128 - same_acc} acceptance traces differ from pass 0')
        if base is not None:
            nat = natives.get((p['pair'], p['cohort']))
            if p['method'] == 'mapped':
                if nat is None: item['waivable'].append('no native reference for the first-token check')
                else:
                    ft = sum(nat[x['id']][:1] == x['output_ids'][:1] for x in base)
                    item['first_token_equal_native'] = ft
                    item['info_outputs_equal_native'] = sum(nat[x['id']] == x['output_ids'] for x in base)
                    if ft != 128: item['waivable'].append(f'{128 - ft} first tokens differ from native')
            k0 = released.get(p['tag'], [None])[0]
            if k0 in pre:
                full = {x['id']: x['output_ids'] for x in base}
                item['info_preflight_prefix_of_pass0'] = sum(x['id'] in full and full[x['id']][:len(x['output_ids'])] == x['output_ids'] for x in pre[k0]['rows'])
            gpus = {v['gpu'] for v in item['passes'].values()}
            item['gpus'] = sorted(g for g in gpus if g)
        if item['waivable'] and p['tag'] in reviewed: item.update(reviewed_exception=reviewed[p['tag']])
        else: item['problems'] += item['waivable']
        item['passed'] = not item['problems']; ok &= item['passed']; report.append(item)
    suffix = '' if pairs == ['T1', 'T2', 'T4'] else '_' + '_'.join(pairs)
    Path(a.out or HERE / f'full_audit{suffix}.json').write_text(json.dumps(dict(passed=ok, pairs=pairs, cases=report), indent=1) + '\n')
    for i in report:
        print(f"{i['tag']:<32}", 'PASS' if i['passed'] else 'FAIL', 'first-token', i.get('first_token_equal_native'),
              'pf-prefix', i.get('info_preflight_prefix_of_pass0'), i['problems'][:3])
    print('FULL AUDIT PASSED' if ok else 'FULL AUDIT FAILED')


if __name__ == '__main__':
    main()
