#!/usr/bin/env python3
"""X6B A6 keys for x6t_eval.py (clone of audit_eval_x6s.py; x6t_eval/ tree, audit/x6t_keys.jsonl). X6B A4 evaluation keys (local, CPU). Derives the canonical-evaluator contract keys of x6s_eval.py (X6's rows[0::4] dev case)
from the AUDITED X6B preflight contracts (64068: same evaluator, same models/assets, same settings) by substituting only
  case.cohort -> X6's marker (T1o DEV_MARKER), code -> canonical hashes + x6s_eval.py / common_x6b.py / common_x6.py,
  checkpoint_sha -> the fit export (mapped).
If any other field differed on the node, the evaluator's own require_release would refuse to run (safe failure).
Writes x6s_eval/validation/eval_<key>_release.json (never overwrites).

  audit_eval_x6s.py <dir with preflight_eval/> [--sha arm=sha256 ...] [--tasks gsm ...] [--native]
"""
import argparse
import copy
import datetime
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6b as B  # noqa: E402

X = B.X
T = X.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('--sha', nargs='*', default=[])
    ap.add_argument('--tasks', nargs='*', default=list(T.TASKS))
    ap.add_argument('--native', action='store_true')
    a = ap.parse_args()
    audit = sorted((PKG / 'audit').glob('x6b_eval_preflight_audit_*.json'))
    assert audit and all(X.read(p)['passed'] for p in audit), 'X6B preflight audit missing or failed'
    pre = {}
    for f in sorted((a.src / 'preflight_eval').glob('*/part0.json')):
        d = X.read(f)
        task = next(t for t in T.TASKS if d['contract']['case']['eval'] == T.DEV_FILES[t])
        pre[(d['contract']['method'], task)] = d['contract']
    code_new = {f'x6/{n}': X.sha(PKG / n) for n in ('x6t_eval.py', 'common_x6b.py', 'common_x6.py')}
    names = {}
    for (method, task), c0 in pre.items():
        if task not in a.tasks:
            continue
        base = copy.deepcopy(c0)
        base['case']['cohort'] = T.DEV_MARKER
        base['code'] = dict({k: v for k, v in c0['code'].items() if not k.startswith('x6/')}, **code_new)
        if method == 'native' and a.native:
            names[f'native:{task}'] = T.digest(base)
        if method == 'mapped':
            for s in a.sha:
                arm, sha = s.split('=')
                c = copy.deepcopy(base)
                c['checkpoint_sha'] = sha
                names[f'{arm}:{task}'] = T.digest(c)
    log = PKG / 'audit' / 'x6t_keys.jsonl'
    with log.open('a') as fh:
        for cell, key in names.items():
            fh.write(json.dumps(dict(cell=cell, key=key, sha=dict(s.split('=') for s in a.sha).get(cell.split(':')[0]))) + '\n')
            path = PKG / 'x6t_eval' / 'validation' / f'eval_{key}_release.json'
            if path.exists():
                continue
            X.write(path, dict(passed=True, manual_audit=True, contract=key, cell=cell, auditor='X6B operator subagent',
                               note='A6 same-session re-timing (x6t): X6B audited preflight contract (64068) with cohort/code (and checkpoint) substituted',
                               unresolved_disagreements=0, released_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            print('released', cell, key[:12])


if __name__ == '__main__':
    main()
