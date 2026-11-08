#!/usr/bin/env python3
"""L6 evaluation wrapper: the UNCHANGED canonical evaluator experiments/paper_expansion_20260919/evaluate.py (the harness of
every Table 3/4 cross-model cell, incl. all T1 NuminaMath cells), run on the paper's T1 Table 3/4 prompt cohorts
(configs/T1.json eval: MATH, GSM8K, LiveCodeBench, UltraFeedback chat; 128 each). Same pattern as t1o_eval.py/e2a_eval.py.

  l6_eval.py --arm <fit arm|lsq_only|native|ref:<t1o arm>> --task {math,gsm,code,chat} --timing-pass P [--preflight] [--cohort dev]

Rebound module-level names only:
  HERE            -> this package (preflight_eval/<key>/, evaluations/<key>/; releases validation/eval_<key>_release.json)
  execution_guard -> this package's policy (eval_preflight / eval_dev / eval) + Slurm allocation check
  source_hashes   -> canonical hashes plus l6/l6_eval.py and l6/common_l6.py (recorded in the contract)
  resolve_case    -> unchanged, except --cohort dev (O1 learning-rate selection only): eval -> <task>_development.json and a
                     cohort marker; the 32-prompt dev subset is rows[0::4] via the evaluator's own --worker 0 --workers 4.
Mapped checkpoints: LoRA arms -> runs/<cell>/export/model.safetensors (full drafter; evaluate.py rebuilds fc at 20,480 inputs
and loads it with strict=False, no unexpected keys); lsq_only -> the solver's export/overrides.safetensors (fc.weight only,
like every paper cross-model checkpoint). native / ref:<t1o arm>: only under the fallback flags (README 3.5).
Settings are the evaluator's: Transformers BF16 SDPA, greedy (temperature 0, seed 0), cap 2,048, natural EOS, canonical
2-prompt warmup, source embedding/head facade, CUDA-synchronised timer, timing pass in the contract.
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402

sys.path.insert(0, str(C.EXPANSION))
import evaluate as canonical  # noqa: E402  (performs `from common import *` of paper_expansion_20260919/common.py)

_canonical_hashes = canonical.source_hashes
_canonical_resolve = canonical.resolve_case
STATE = {'cohort': 'confirmation', 'optional': None}


def execution_guard(preflight=False):
    stage = 'eval_preflight_authorized' if preflight else (
        'eval_dev_authorized' if STATE['cohort'] == 'dev' else 'eval_authorized')
    C.guard(stage, STATE['optional'])


def source_hashes():
    return dict(_canonical_hashes(), **{f'l6/{n}': C.sha(PKG / n) for n in ('l6_eval.py', 'common_l6.py')})


def resolve_case(a):
    c = _canonical_resolve(a)
    if STATE['cohort'] == 'dev':
        c = dict(c, eval=C.DEV_FILES[a.task], cohort=C.DEV_MARKER)
    return c


canonical.HERE = PKG
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes
canonical.resolve_case = resolve_case


def translate(argv):
    """L6 arguments -> the canonical evaluator's own arguments (refuses everything outside the pre-registered grid)."""
    def take(flag, default=None):
        if flag in argv:
            i = argv.index(flag); v = argv[i + 1]; del argv[i:i + 2]; return v
        return default
    argv = list(argv)
    arm, task, timing = take('--arm'), take('--task'), take('--timing-pass', '0')
    cohort = take('--cohort', 'confirmation')
    preflight = '--preflight' in argv
    rest = [x for x in argv if x != '--preflight']
    if rest or task not in C.TASKS or timing not in ('0', '1', '2') or cohort not in ('confirmation', 'dev'):
        raise SystemExit(f'unsupported arguments: {rest} task={task} pass={timing} cohort={cohort}')
    ref = arm[4:] if arm and arm.startswith('ref:') else None
    if arm not in C.ARMS and arm not in (C.LSQ_ONLY, 'native') and ref not in C.T1O_REF_CELLS:
        raise SystemExit(f'unknown arm {arm}')
    if cohort == 'dev' and (preflight or arm not in C.ARMS or timing != '0'):
        raise SystemExit('dev cohort: fit arms only, pass 0, no bounded preflight (O1 LR selection)')
    optional = None
    if arm == 'native':
        optional = 'fallback_native_authorized'
    elif ref:
        optional = 'fallback_reference_eval_authorized'
        if preflight:
            raise SystemExit('reference cells reuse the audited L6 templates; no bounded preflight')
    elif arm in C.ARMS:
        optional = C.arm_optional(arm)
    out = ['--pair', 'T1', '--task', task, '--temperature', '0', '--timing-pass', timing]
    if arm == 'native':
        out += ['--method', 'native']
    else:
        out += ['--method', 'mapped', '--checkpoint', C.t1o_checkpoint_rel(ref) if ref else C.checkpoint_rel(arm, preflight)]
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
