#!/usr/bin/env python3
"""X6B A6 same-session re-timing (README A6; clone of x6s_eval.py with its own output tree x6t_eval/ and code hash, so no
earlier record or key is touched). Checkpoints: X6 S2 both/fused s42/43/44 + per-stream s42/43/44. Original x6s docstring:
X6B screen / X6 native evaluation (README A4): the UNCHANGED canonical evaluator
experiments/paper_expansion_20260919/evaluate.py, through the same rebinding mechanism as x6_eval.py, on X6's dev cohort =
rows[0::4] of each T1 <task>_development.json (32 prompts per task; --worker 0 --workers 4; X6's cohort marker), i.e. the
exact prompts of X6's dev records. Used for (i) the native Qwen3-8B DFlash drafter on all 4 tasks (the x native
denominator of X6's 3-seed dev records, on node08 and node09) and (ii) GSM8K of the 4,096-trajectory LR-screen fits. Transformers BF16 SDPA, greedy (temperature 0, seed 0), cap 2,048, natural EOS, canonical warmup,
timing pass 0. Mapped checkpoints use the source embedding/head facade (as every T1 mapped cell); --native runs the
Qwen3-8B native DFlash drafter on the same prompts (the x native denominator).

Rebound module-level names only: HERE -> <X6>/x6s_eval (own validation/ and evaluations/ trees); execution_guard -> X6B
policy (eval_preflight_authorized / dev_eval_authorized); source_hashes -> canonical + x6b_eval.py + common_x6b.py +
common_x6.py; resolve_case -> eval = the T1 development file + X6's cohort marker (T1o DEV_MARKER).

  x6s_eval.py (--ckpt <screen arm | both_n4096 | fused_n4096 | perstream_s42/43/44 | e6_both_ref> | --native) --task {math,gsm,code,chat} [--preflight]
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

MARKER = T.DEV_MARKER
WORKERS = T.DEV_WORKERS
_canonical_hashes = canonical.source_hashes
_canonical_resolve = canonical.resolve_case


def checkpoints():
    out = {k: X.checkpoints()[k] for k in ('both_s42', 'fused_s42', 'both_s43', 'both_s44', 'fused_s43', 'fused_s44')}
    out.update({k: v for k, v in B.exports().items() if k in B.PS_SEEDS})                     # A5 per-stream seeds 43/44
    out['perstream_s42'] = f"{T.REL}/runs/{X.E6['perstream'][1]}/export/overrides.safetensors"  # T1o e6_perstream (seed 42)
    return out


def execution_guard(preflight=False):
    B.guard('eval_preflight_authorized' if preflight else 'dev_eval_authorized')


def source_hashes():
    return dict(_canonical_hashes(), **{f'x6/{n}': X.sha(PKG / n) for n in ('x6t_eval.py', 'common_x6b.py', 'common_x6.py')})


def resolve_case(a):
    c = _canonical_resolve(a)
    return dict(c, eval=T.DEV_FILES[a.task], cohort=MARKER)


canonical.HERE = PKG / 'x6t_eval'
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
        raise SystemExit('usage: x6t_eval.py (--ckpt C | --native) --task T [--preflight]')
    out = ['evaluate.py', '--pair', 'T1', '--task', task, '--temperature', '0', '--timing-pass', '0']
    out += ['--method', 'native'] if native else ['--method', 'mapped', '--checkpoint', checkpoints()[ckpt]]
    return out + (['--preflight'] if preflight else ['--worker', '0', '--workers', str(WORKERS)])


if __name__ == '__main__':
    T.verify_pins('eval')
    sys.argv = translate(sys.argv[1:])
    canonical.main()
