#!/usr/bin/env python3
"""L6b evaluation wrapper (README Amendment A3): L6's evaluator wrapper l6_eval.py (unchanged; it rebinds the canonical
experiments/paper_expansion_20260919/evaluate.py exactly as for L6) plus two further rebinds for the L6b arms only.

  l6b_eval.py --arm <L6b arm|native> --task {math,gsm,code,chat} --timing-pass P [--preflight] [--cohort dev]

Same evaluator, cohorts, settings, dev rule (rows[0::4], cohort marker), output folders (preflight_eval/<key>/,
evaluations/<key>/) and release mechanism (validation/eval_<key>_release.json) as L6. Rebound on top of l6_eval:
  execution_guard -> L6b policy keys (l6b_eval_preflight / l6b_eval_dev / l6b_eval; natives also l6b_native)
  source_hashes   -> L6's code map (canonical + l6/l6_eval.py + l6/common_l6.py) plus l6/l6b_eval.py, l6/common_l6b.py
So an L6b contract equals L6's audited template of its task except checkpoint_sha and these two added code entries,
and no L6b key can collide with an L6 key. Mapped checkpoints: runs/<cell>/export/model.safetensors (full drafter).
Natives (only under l6b_native_authorized): Qwen3-8B native DFlash, passes 0-2 (same-campaign denominator option).
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
import common_l6b as B  # noqa: E402
import l6_eval as E  # noqa: E402  (performs L6's canonical rebinds: HERE, execution_guard, source_hashes, resolve_case)

canonical = E.canonical
_l6_source_hashes = E.source_hashes
STATE = E.STATE                      # shared: E.resolve_case reads STATE['cohort'] (dev rule unchanged)


def execution_guard(preflight=False):
    stage = 'l6b_eval_preflight_authorized' if preflight else (
        'l6b_eval_dev_authorized' if STATE['cohort'] == 'dev' else 'l6b_eval_authorized')
    B.guard(stage, STATE['optional'])


def source_hashes():
    return dict(_l6_source_hashes(), **B.source_entries())


canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes


def translate(argv):
    """L6b arguments -> the canonical evaluator's own arguments (refuses everything outside the pre-registered grid)."""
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
    if arm not in B.ARMS and arm != 'native':
        raise SystemExit(f'unknown L6b arm {arm}')
    if arm == 'native':
        if preflight or cohort == 'dev' or timing not in ('0', '1', '2'):
            raise SystemExit('L6b natives: confirmation cohort, passes 0-2, releases derived from L6 natives (no preflight)')
        optional = 'l6b_native_authorized'
    else:
        if timing != '0':
            raise SystemExit('L6b mapped checkpoints: one timing pass (pass 0), as in L6')
        if preflight and arm not in B.PREFLIGHT_ARMS:
            raise SystemExit(f'bounded preflight only for {B.PREFLIGHT_ARMS}')
        if cohort == 'dev' and preflight:
            raise SystemExit('dev cohort: no bounded preflight')
        optional = None
    out = ['--pair', 'T1', '--task', task, '--temperature', '0', '--timing-pass', timing]
    if arm == 'native':
        out += ['--method', 'native']
    else:
        out += ['--method', 'mapped', '--checkpoint', B.checkpoint_rel(arm, preflight)]
    if cohort == 'dev':
        out += ['--worker', '0', '--workers', str(C.DEV_WORKERS)]
    if preflight:
        out.append('--preflight')
    return out, cohort, optional


if __name__ == '__main__':
    args, cohort, optional = translate(sys.argv[1:])
    STATE.update(cohort=cohort, optional=optional)
    C.verify_pins('eval')
    sys.argv = [str(C.EXPANSION / 'evaluate.py')] + args
    canonical.main()
