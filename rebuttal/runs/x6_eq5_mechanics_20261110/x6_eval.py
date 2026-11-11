#!/usr/bin/env python3
"""Dev evaluation wrapper (S2 seed spread of tau, S5): the UNCHANGED canonical evaluator
experiments/paper_expansion_20260919/evaluate.py (harness of every Table 3/4 cross-model cell), exactly as T1o's
t1o_eval.py runs it for the E5 dev selection: T1 dev cohort = rows[0::4] of each <task>_development.json (32 prompts;
the evaluator's own --worker 0 --workers 4 sharding), Transformers BF16 SDPA, greedy (temperature 0, seed 0), cap 2,048,
natural EOS, canonical warmup, source embedding/head facade, timing pass 0.

Rebound module-level names only: HERE -> this package; execution_guard -> X6 policy (preflight_authorized /
dev_eval_authorized); source_hashes -> canonical + x6_eval.py + common_x6.py; resolve_case -> eval = the T1 development
file of the task + T1o's dev cohort marker (identical to T1o's E5 dev cases). The bounded preflight runs on the same dev
file (8 length-stratified prompts, the evaluator's own preflight selection).

  x6_eval.py --ckpt <name in common_x6.checkpoints()> --task {math,gsm,code,chat} [--preflight]
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6 as X  # noqa: E402

T = X.T
sys.path.insert(0, str(T.EXPANSION))
import evaluate as canonical  # noqa: E402

_canonical_hashes = canonical.source_hashes
_canonical_resolve = canonical.resolve_case
STATE = {}


def execution_guard(preflight=False):
    X.guard('preflight_authorized' if preflight else 'dev_eval_authorized')


def source_hashes():
    return dict(_canonical_hashes(), **{f'x6/{n}': X.sha(PKG / n) for n in ('x6_eval.py', 'common_x6.py')})


def resolve_case(a):
    c = _canonical_resolve(a)
    return dict(c, eval=T.DEV_FILES[a.task], cohort=T.DEV_MARKER)


canonical.HERE = PKG
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes
canonical.resolve_case = resolve_case


def translate(argv):
    def value(flag):
        return argv[argv.index(flag) + 1] if flag in argv else None
    ckpt, task, preflight = value('--ckpt'), value('--task'), '--preflight' in argv
    known = {'--ckpt', '--task', '--preflight', ckpt, task}
    if any(x not in known for x in argv) or task not in T.TASKS or ckpt not in X.checkpoints():
        raise SystemExit('usage: x6_eval.py --ckpt C --task T [--preflight]')
    out = ['evaluate.py', '--pair', 'T1', '--task', task, '--method', 'mapped', '--checkpoint', X.checkpoints()[ckpt],
           '--temperature', '0', '--timing-pass', '0']
    return out + (['--preflight'] if preflight else ['--worker', '0', '--workers', str(T.DEV_WORKERS)])


if __name__ == '__main__':
    T.verify_pins('eval')
    sys.argv = translate(sys.argv[1:])
    canonical.main()
