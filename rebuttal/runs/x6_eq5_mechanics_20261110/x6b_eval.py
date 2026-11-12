#!/usr/bin/env python3
"""X6B dev evaluation (README A3): the UNCHANGED canonical evaluator experiments/paper_expansion_20260919/evaluate.py,
through the same rebinding mechanism as x6_eval.py, on the 64-prompt X6B dev cohort = rows[0::8] of each T1
<task>_development.json (16 prompts per task; the evaluator's own --worker 0 --workers 8 sharding = every other prompt of
X6's rows[0::4] cohort). Transformers BF16 SDPA, greedy (temperature 0, seed 0), cap 2,048, natural EOS, canonical warmup,
timing pass 0. Mapped checkpoints use the source embedding/head facade (as every T1 mapped cell); --native runs the
Qwen3-8B native DFlash drafter on the same prompts (the x native denominator).

Rebound module-level names only: HERE -> <X6>/x6b_eval (own validation/ and evaluations/ trees); execution_guard -> X6B
policy (eval_preflight_authorized / dev_eval_authorized); source_hashes -> canonical + x6b_eval.py + common_x6b.py +
common_x6.py; resolve_case -> eval = the T1 development file + the X6B cohort marker.

  x6b_eval.py (--ckpt <common_x6b arm | e6_both_ref> | --native) --task {math,gsm,code,chat} [--preflight]
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6b as B  # noqa: E402

X = B.X
T = X.T
sys.path.insert(0, str(T.EXPANSION))
import evaluate as canonical  # noqa: E402

MARKER = 'development_rows_0_mod_8_x6b_lr_sweep'
WORKERS = 8
_canonical_hashes = canonical.source_hashes
_canonical_resolve = canonical.resolve_case


def checkpoints():
    out = dict(B.exports())
    out['e6_both_ref'] = f'{T.REL}/runs/{X.BASE_CELL}/export/overrides.safetensors'   # T1o E6 both (preflight only)
    return out


def execution_guard(preflight=False):
    B.guard('eval_preflight_authorized' if preflight else 'dev_eval_authorized')


def source_hashes():
    return dict(_canonical_hashes(), **{f'x6/{n}': X.sha(PKG / n) for n in ('x6b_eval.py', 'common_x6b.py', 'common_x6.py')})


def resolve_case(a):
    c = _canonical_resolve(a)
    return dict(c, eval=T.DEV_FILES[a.task], cohort=MARKER)


canonical.HERE = PKG / 'x6b_eval'
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes
canonical.resolve_case = resolve_case


def translate(argv):
    def value(flag):
        return argv[argv.index(flag) + 1] if flag in argv else None
    ckpt, task, preflight, native = value('--ckpt'), value('--task'), '--preflight' in argv, '--native' in argv
    known = {'--ckpt', '--task', '--preflight', '--native', ckpt, task}
    if any(x not in known for x in argv) or task not in T.TASKS or native == (ckpt is not None) or \
            (ckpt is not None and ckpt not in checkpoints()):
        raise SystemExit('usage: x6b_eval.py (--ckpt C | --native) --task T [--preflight]')
    out = ['evaluate.py', '--pair', 'T1', '--task', task, '--temperature', '0', '--timing-pass', '0']
    out += ['--method', 'native'] if native else ['--method', 'mapped', '--checkpoint', checkpoints()[ckpt]]
    return out + (['--preflight'] if preflight else ['--worker', '0', '--workers', str(WORKERS)])


if __name__ == '__main__':
    T.verify_pins('eval')
    sys.argv = translate(sys.argv[1:])
    canonical.main()
