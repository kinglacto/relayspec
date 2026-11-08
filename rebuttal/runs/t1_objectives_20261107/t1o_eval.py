#!/usr/bin/env python3
"""Evaluation wrapper: the UNCHANGED canonical evaluator experiments/paper_expansion_20260919/evaluate.py (the harness of
every Table 3/4 cross-model cell), run on the paper's T1 Table 3/4 prompts (configs/T1.json eval: MATH, GSM8K,
LiveCodeBench, UltraFeedback chat confirmation cohorts, 128 each) for this package's checkpoints and the native Qwen3-8B
DFlash drafter. Same pattern as e2a_eval.py / e2b_eval.py / e3_eval.py.

Rebound module-level names only:
  HERE            -> this package (outputs preflight_eval/<key>/part0.json, evaluations/<key>/part<w>.json; releases
                     validation/eval_<key>_release.json)
  execution_guard -> this package's execution_policy.json (+ Slurm allocation check)
  source_hashes   -> canonical hashes plus this wrapper and common_t1o.py (recorded in the contract)
  resolve_case    -> unchanged, except --cohort dev (E5 lambda selection only): eval -> <task>_development.json and a
                     cohort marker (E2a/E2b fresh-cohort convention); the 32-prompt dev subset is rows[0::4], obtained with
                     the evaluator's own --worker 0 --workers 4 sharding.
Settings are the evaluator's: Transformers BF16 SDPA, greedy (temperature 0, seed 0), cap 2,048, natural EOS, canonical
2-prompt warmup, source embedding/head facade, CUDA-synchronised timer, pass number in the contract.

  t1o_eval.py --arm <arm|native|native_t4> --task {math,gsm,code,chat} --timing-pass R [--preflight] [--cohort dev]
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402

sys.path.insert(0, str(T.EXPANSION))
import evaluate as canonical  # noqa: E402  (performs `from common import *` of paper_expansion_20260919/common.py)

_canonical_hashes = canonical.source_hashes
_canonical_resolve = canonical.resolve_case
COHORT = {'value': 'confirmation'}


def execution_guard(preflight=False):
    stage = 'evaluation_preflight_authorized' if preflight else (
        'evaluation_dev_authorized' if COHORT['value'] == 'dev' else 'evaluation_authorized')
    T.guard(stage, COHORT.get('optional'))


def source_hashes():
    return dict(_canonical_hashes(), **{f't1o/{n}': T.sha(PKG / n) for n in ('t1o_eval.py', 'common_t1o.py')})


def resolve_case(a):
    c = _canonical_resolve(a)
    if COHORT['value'] == 'dev':
        c = dict(c, eval=T.DEV_FILES[a.task], cohort=T.DEV_MARKER)
    return c


canonical.HERE = PKG
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes
canonical.resolve_case = resolve_case


def translate(argv):
    """t1o arguments -> the canonical evaluator's own arguments (refuses everything outside the pre-registered grid)."""
    def value(flag, default=None):
        return argv[argv.index(flag) + 1] if flag in argv else default
    arm, task, timing_pass = value('--arm'), value('--task'), value('--timing-pass')
    cohort, preflight = value('--cohort', 'confirmation'), '--preflight' in argv
    known = {'--arm', '--task', '--timing-pass', '--cohort', '--preflight', arm, task, timing_pass, cohort}
    if any(a not in known for a in argv) or task not in T.TASKS or timing_pass not in ('0', '1', '2'):
        raise SystemExit('usage: t1o_eval.py --arm A --task T --timing-pass R [--preflight] [--cohort dev]')
    if cohort not in ('confirmation', 'dev') or (cohort == 'dev' and (preflight or arm not in T.E5_ARMS or timing_pass != '0')):
        raise SystemExit('the dev cohort is only for the E5 lambda arms, pass 0, no preflight')
    optional = None
    if arm in ('native', 'native_t4'):
        pair = 'T1' if arm == 'native' else 'T4'
        method = ['--method', 'native']
        if arm == 'native_t4':
            optional = 'optional_t4_e6_authorized'
    elif arm in T.ARMS:
        a = T.ARMS[arm]
        pair, method = a['pair'], ['--method', 'mapped', '--checkpoint', T.export_rel(arm)]
        optional = a.get('optional')
        if timing_pass != '0' and arm in T.E6_ARMS:
            optional = 'optional_e6_extra_passes_authorized'
        elif timing_pass != '0':
            raise SystemExit('mapped arms run timing pass 0 only (E6 passes 1/2 are optional)')
        if arm in T.E5_ARMS and cohort == 'confirmation' and not preflight:
            selection = PKG / 'data/e5_selection.json'
            chosen = T.read(selection)['selected_arm'] if selection.is_file() else None
            if chosen is None:
                raise SystemExit('E5 confirmation runs need data/e5_selection.json (dev selection) first')
            if arm != chosen:
                optional = 'optional_e5_second_lambda_authorized'
    else:
        raise SystemExit(f'unknown arm {arm}')
    COHORT.update(value=cohort, optional=optional)
    out = ['evaluate.py', '--pair', pair, '--task', task, *method, '--temperature', '0', '--timing-pass', timing_pass]
    if cohort == 'dev':
        out += ['--worker', '0', '--workers', str(T.DEV_WORKERS)]
    return out + (['--preflight'] if preflight else [])


if __name__ == '__main__':
    T.verify_pins('eval')
    sys.argv = translate(sys.argv[1:])
    canonical.main()
