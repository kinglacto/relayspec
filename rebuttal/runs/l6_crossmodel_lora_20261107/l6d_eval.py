#!/usr/bin/env python3
"""L6d evaluation wrapper (README Amendment A5; a copy of l6c_eval.py with the L6d module and flags): L6's evaluator wrapper l6_eval.py (unchanged; it rebinds the canonical
experiments/paper_expansion_20260919/evaluate.py exactly as for L6) plus the two rebinds l6b_eval.py makes, for L6d:

  l6d_eval.py --arm <L6d arm> --task {math,gsm,code,chat} --timing-pass 0 [--preflight] [--cohort dev]

  execution_guard -> L6d policy keys (l6d_eval_preflight / l6d_eval_dev / l6d_eval; execution_policy_l6d.json)
  source_hashes   -> L6's code map (canonical + l6/l6_eval.py + l6/common_l6.py) plus l6/l6d_eval.py, l6/common_l6d.py
So an L6d contract equals L6's audited template of its task except checkpoint_sha and these two added code entries, and
no L6d key can collide with an L6 or L6b key. Same evaluator, cohorts, settings, dev rule (rows[0::4], cohort marker),
output folders and release mechanism (validation/eval_<key>_release.json) as L6. One timing pass (pass 0).
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
import common_l6d as X  # noqa: E402
import l6_eval as E  # noqa: E402  (performs L6's canonical rebinds: HERE, execution_guard, source_hashes, resolve_case)

canonical = E.canonical
_l6_source_hashes = E.source_hashes
STATE = E.STATE


def execution_guard(preflight=False):
    X.guard('l6d_eval_preflight_authorized' if preflight else (
        'l6d_eval_dev_authorized' if STATE['cohort'] == 'dev' else 'l6d_eval_authorized'))


def source_hashes():
    return dict(_l6_source_hashes(), **X.source_entries())


canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes


def translate(argv):
    def take(flag, default=None):
        if flag in argv:
            i = argv.index(flag); v = argv[i + 1]; del argv[i:i + 2]; return v
        return default
    argv = list(argv)
    arm, task, timing = take('--arm'), take('--task'), take('--timing-pass', '0')
    cohort = take('--cohort', 'confirmation')
    preflight = '--preflight' in argv
    rest = [x for x in argv if x != '--preflight']
    if rest or task not in C.TASKS or cohort not in ('confirmation', 'dev'):
        raise SystemExit(f'unsupported arguments: {rest} task={task} cohort={cohort}')
    if arm not in X.ARMS:
        raise SystemExit(f'unknown L6d arm {arm}')
    if timing != '0':
        raise SystemExit('L6d mapped checkpoints: one timing pass (pass 0), as in L6')
    if preflight and arm not in X.PREFLIGHT_ARMS:
        raise SystemExit(f'bounded preflight only for {X.PREFLIGHT_ARMS}')
    if cohort == 'dev' and preflight:
        raise SystemExit('dev cohort: no bounded preflight')
    out = ['--pair', 'T1', '--task', task, '--temperature', '0', '--timing-pass', timing,
           '--method', 'mapped', '--checkpoint', X.checkpoint_rel(arm, preflight)]
    if cohort == 'dev':
        out += ['--worker', '0', '--workers', str(C.DEV_WORKERS)]
    if preflight:
        out.append('--preflight')
    return out, cohort


if __name__ == '__main__':
    args, cohort = translate(sys.argv[1:])
    STATE.update(cohort=cohort, optional=None)
    C.verify_pins('eval')
    sys.argv = [str(C.EXPANSION / 'evaluate.py')] + args
    canonical.main()
