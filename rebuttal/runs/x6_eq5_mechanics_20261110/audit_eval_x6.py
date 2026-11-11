#!/usr/bin/env python3
"""Dev-evaluation gate (local, CPU). Audits the 4 bounded dev preflights (checkpoint both_s42 = T1o's released e6_both
export) and writes canonical-evaluator releases validation/eval_<key>_release.json for every checkpoint whose export
sha256 is known (seed 42: T1o fit receipts; X6 fits: audit/fits_audit.json). The dev key of a checkpoint is the
preflight contract with checkpoint_sha replaced (the contract has no worker fields; the preflight already runs on the dev
file), digest = paper_expansion common.digest. Never overwrites a release.

  audit_eval_x6.py <copy> [--release --auditor A --note N --confirm-zero-unresolved-disagreements]
<copy> holds preflight_eval/<key>/part0.json and audit/fits_audit.json.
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
import common_x6 as X  # noqa: E402

T = X.T
CAPS = [1, 16, 64, 64, 64, 64, 64, 2048]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('--release', action='store_true')
    ap.add_argument('--auditor')
    ap.add_argument('--note')
    ap.add_argument('--confirm-zero-unresolved-disagreements', action='store_true')
    a = ap.parse_args()
    problems, pre = [], {}
    ref_sha = X.read(T.PKG / 'validation/fit_e6_both_receipt.json')['export_sha256']
    for f in sorted((a.src / 'preflight_eval').glob('*/part0.json')):
        d = X.read(f)
        c = d['contract']
        task = next(t for t in T.TASKS if c['case']['eval'] == T.DEV_FILES[t])
        if task in pre:
            problems.append(f'duplicate preflight for {task}')
        pre[task] = d
        if not (d['complete'] and d['preflight'] and len(d['rows']) == 8):
            problems.append(f'{task}: incomplete preflight')
        if [r['cap'] for r in d['rows']] != CAPS:
            problems.append(f'{task}: caps {[r["cap"] for r in d["rows"]]}')
        for r in d['rows']:
            if not (math.isfinite(r['seconds']) and r['seconds'] > 0 and (r['acceptance_lengths'] or r['cap'] == 1) and len(r['output_ids']) >= 1):
                problems.append(f'{task}: bad row {r["id"]}')
        want = dict(target=T.read(T.CONFIG)['target_model'], pair='T1', eval=T.DEV_FILES[task], cohort=T.DEV_MARKER,
                    draft=T.read(T.CONFIG)['source_draft'])
        if any(c['case'].get(k) != v for k, v in want.items()) or c['method'] != 'mapped' or c['temperature'] != 0 \
                or c['cap'] != 2048 or c['timing_pass'] != 0 or c['eval_sha'] != T.sha(T.ROOT / T.DEV_FILES[task]):
            problems.append(f'{task}: contract differs from the dev case')
        if c['checkpoint_sha'] != ref_sha:
            problems.append(f'{task}: preflight checkpoint is not the T1o e6_both export')
        if T.digest(c) != d['key']:
            problems.append(f'{task}: key != digest(contract)')
    if set(pre) != set(T.TASKS):
        problems.append(f'preflights present for {sorted(pre)}')
    shas = {f'{k}_s42': X.read(T.PKG / f'validation/fit_{X.E6[k][0]}_receipt.json')['export_sha256'] for k in ('both', 'fused')}
    fa = a.src / 'audit/fits_audit.json'
    if fa.is_file():
        info = X.read(fa)
        for arm in X.ARMS:
            v = info['info'].get(arm)
            if info['passed'] and isinstance(v, dict) and v.get('export_sha256'):
                shas[arm] = v['export_sha256']
    keys = {}
    for ck, sha in shas.items():
        for task, d in pre.items():
            c = copy.deepcopy(d['contract'])
            c['checkpoint_sha'] = sha
            keys[f'{ck}:{task}'] = T.digest(c)
    out = dict(passed=not problems, problems=problems, checkpoints=shas, keys=keys,
               preflight_tau={t: sum(sum(r['acceptance_lengths']) for r in d['rows']) / sum(len(r['acceptance_lengths']) for r in d['rows'])
                              for t, d in pre.items()})
    X.write(PKG / 'audit/eval_preflight_audit.json', out)
    print(json.dumps(dict(passed=out['passed'], problems=problems, n_keys=len(keys)), indent=1))
    if a.release:
        if problems or not (a.auditor and a.note and a.confirm_zero_unresolved_disagreements):
            raise SystemExit('refusing to release')
        for name, key in keys.items():
            path = PKG / 'validation' / f'eval_{key}_release.json'
            if path.exists():
                continue
            X.write(path, dict(passed=True, manual_audit=True, contract=key, cell=name, auditor=a.auditor, note=a.note,
                               unresolved_disagreements=0, released_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            print('released', name, key[:12])


if __name__ == '__main__':
    main()
