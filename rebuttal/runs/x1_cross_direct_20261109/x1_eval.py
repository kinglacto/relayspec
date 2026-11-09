#!/usr/bin/env python3
"""X1 evaluation wrapper: T1o's wrapper (t1o_eval.py) and the canonical evaluator, both UNCHANGED, with X1 rebinds:
  canonical.HERE            -> this package (outputs preflight_eval/<key>/, evaluations/<key>/)
  canonical.execution_guard -> X1 policy (x1_eval_dev_authorized / x1_eval_authorized) + Slurm allocation
  canonical.require_release -> X1 gate: the checkpoint is the export of an X1 fit with a released receipt whose
                               export_sha256 equals the file's sha256; confirmation runs only for the dev-selected LR of
                               each family (data/x1_selection.json). (Replaces T1o's per-key eval release; every X1
                               contract is diffed against T1o's completed contracts by x1_audit.py --stage eval_check.)
  canonical.source_hashes   -> T1o's (canonical + t1o files) plus the X1 files
Cohorts, prompts and settings are T1o's: confirmation = the Table 3/4 T1 cohorts (128 each); dev = rows[0::4] of each
development file (32 prompts) via the evaluator's own --worker 0 --workers 4, exactly as T1o's E5 lambda selection.
  x1_eval.py --arm <x1 arm> --task {math,gsm,code,chat} --cohort {dev,confirmation}
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x1_common as X  # noqa: E402

T = X.T
import t1o_eval as TE  # noqa: E402  (binds the canonical evaluator for T1o; X1 overrides below)

canonical = TE.canonical
STATE = {}


def execution_guard(preflight=False):
    if preflight:
        raise RuntimeError('X1 has no evaluation preflight stage')
    X.guard('x1_eval_dev_authorized' if STATE['cohort'] == 'dev' else 'x1_eval_authorized')


def require_release(path, key):
    arm = STATE['arm']
    receipt = X.require_release(f'fit_{arm}_receipt.json')
    if receipt.get('export_sha256') != X.sha(X.ROOT / X.export_rel(arm)):
        raise RuntimeError(f'{arm}: export does not match its released fit receipt')
    if STATE['cohort'] == 'confirmation':
        chosen = set()
        for rel in X.SELECTION_FILES:
            if (PKG / rel).is_file():
                chosen |= set(X.read(PKG / rel)['selected'].values())
        if arm not in chosen:
            raise RuntimeError(f'{arm}: confirmation runs only for the dev-selected learning rate of each family')


def source_hashes():
    return dict(TE.source_hashes(), **X.package_hashes())


def translate(argv):
    def value(flag):
        return argv[argv.index(flag) + 1] if flag in argv else None
    arm, task, cohort = value('--arm'), value('--task'), value('--cohort')
    if (sorted(a for a in argv if a.startswith('--')) != ['--arm', '--cohort', '--task'] or arm not in X.ARMS
            or task not in T.TASKS or cohort not in ('dev', 'confirmation')):
        raise SystemExit('usage: x1_eval.py --arm <x1 arm> --task T --cohort {dev,confirmation}')
    STATE.update(arm=arm, cohort=cohort)
    TE.COHORT.update(value=cohort, optional=None)        # T1o's resolve_case: dev -> development file + T1o dev marker
    out = ['evaluate.py', '--pair', 'T1', '--task', task, '--method', 'mapped', '--checkpoint', X.export_rel(arm),
           '--temperature', '0', '--timing-pass', '0']
    if cohort == 'dev':
        out += ['--worker', '0', '--workers', str(T.DEV_WORKERS)]
    return out


canonical.HERE = PKG
canonical.execution_guard = execution_guard
canonical.require_release = require_release
canonical.source_hashes = source_hashes

if __name__ == '__main__':
    T.verify_pins('eval')
    sys.argv = translate(sys.argv[1:])
    canonical.main()
