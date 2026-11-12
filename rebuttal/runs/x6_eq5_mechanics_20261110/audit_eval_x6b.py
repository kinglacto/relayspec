#!/usr/bin/env python3
"""X6B dev-evaluation gate (local, CPU), audit_eval_x6.py's logic for the X6B cohort. Audits the 8 bounded preflights
(T1o e6_both export + native drafter, 4 tasks each, on the X6B dev case) and writes canonical-evaluator releases
x6b_eval/validation/eval_<key>_release.json for the native drafter (key = its preflight contract) and for every X6B fit
export whose sha256 is given (key = the mapped preflight contract with checkpoint_sha replaced). Never overwrites.

  audit_eval_x6b.py <dir with preflight_eval/<key>/part0.json> [--sha arm=sha256 ...]
                    [--release --auditor A --note N --confirm-zero-unresolved-disagreements]
"""
import argparse
import copy
import datetime
import json
import math
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6b as B  # noqa: E402
import x6b_eval as E  # noqa: E402

X = B.X
T = X.T
CAPS = [1, 16, 64, 64, 64, 64, 64, 2048]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('--sha', nargs='*', default=[])
    ap.add_argument('--release', action='store_true')
    ap.add_argument('--auditor')
    ap.add_argument('--note')
    ap.add_argument('--confirm-zero-unresolved-disagreements', action='store_true')
    a = ap.parse_args()
    problems, pre = [], {}
    ref_sha = X.read(T.PKG / 'validation/fit_e6_both_receipt.json')['export_sha256']
    cfg = T.read(T.CONFIG)
    for f in sorted((a.src / 'preflight_eval').glob('*/part0.json')):
        d = X.read(f)
        c = d['contract']
        task = next(t for t in T.TASKS if c['case']['eval'] == T.DEV_FILES[t])
        method = c['method']
        if (method, task) in pre:
            problems.append(f'duplicate preflight {method} {task}')
        pre[(method, task)] = d
        if not (d['complete'] and d['preflight'] and len(d['rows']) == 8):
            problems.append(f'{method} {task}: incomplete preflight')
        if [r['cap'] for r in d['rows']] != CAPS:
            problems.append(f'{method} {task}: caps')
        for r in d['rows']:
            if not (math.isfinite(r['seconds']) and r['seconds'] > 0 and (r['acceptance_lengths'] or r['cap'] == 1) and r['output_ids']):
                problems.append(f'{method} {task}: bad row {r["id"]}')
        want = dict(target=cfg['target_model'], pair='T1', eval=T.DEV_FILES[task], cohort=E.MARKER,
                    draft=cfg['source_draft'] if method == 'mapped' else cfg['native_draft'],
                    layers=cfg['target_layers'] if method == 'mapped' else cfg['native_layers'])
        if any(c['case'].get(k) != v for k, v in want.items()) or c['temperature'] != 0 or c['cap'] != 2048 \
                or c['timing_pass'] != 0 or c['eval_sha'] != T.sha(T.ROOT / T.DEV_FILES[task]):
            problems.append(f'{method} {task}: contract differs from the X6B dev case')
        if c['checkpoint_sha'] != (ref_sha if method == 'mapped' else None):
            problems.append(f'{method} {task}: checkpoint')
        if T.digest(c) != d['key']:
            problems.append(f'{method} {task}: key != digest(contract)')
    if set(pre) != {(m, t) for m in ('mapped', 'native') for t in T.TASKS}:
        problems.append(f'preflights present for {sorted(pre)}')
    shas = dict(s.split('=') for s in a.sha)
    if any(k not in B.ARMS for k in shas):
        problems.append('unknown arm in --sha')
    keys = {}
    for task in T.TASKS:
        if ('native', task) in pre:
            keys[f'native:{task}'] = pre[('native', task)]['key']
        if ('mapped', task) in pre:
            for arm, sha in shas.items():
                c = copy.deepcopy(pre[('mapped', task)]['contract'])
                c['checkpoint_sha'] = sha
                keys[f'{arm}:{task}'] = T.digest(c)
    tau = {f'{m}:{t}': sum(sum(r['acceptance_lengths']) for r in d['rows']) / max(1, sum(len(r['acceptance_lengths']) for r in d['rows']))
           for (m, t), d in pre.items()}
    out = dict(passed=not problems, problems=problems, checkpoints=shas, keys=keys, preflight_tau=tau,
               gpu={f'{m}:{t}': d.get('gpu_name') for (m, t), d in pre.items()})
    name = PKG / 'audit' / f"x6b_eval_preflight_audit_{datetime.datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    X.write(name, out)
    print(json.dumps(dict(passed=out['passed'], problems=problems, n_keys=len(keys), tau=tau, gpu=out['gpu']), indent=1))
    if a.release:
        if problems or not (a.auditor and a.note and a.confirm_zero_unresolved_disagreements):
            raise SystemExit('refusing to release')
        for cell, key in keys.items():
            path = PKG / 'x6b_eval' / 'validation' / f'eval_{key}_release.json'
            if path.exists():
                continue
            X.write(path, dict(passed=True, manual_audit=True, contract=key, cell=cell, auditor=a.auditor, note=a.note,
                               unresolved_disagreements=0, released_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            print('released', cell, key[:12])


if __name__ == '__main__':
    main()
