#!/usr/bin/env python3
"""E7 stage C: the canonical evaluator (experiments/paper_expansion_20260919/evaluate.py) on the Llama workloads of the
paper's T3/T4 cells (dflash_phase2_20260913/data/workloads/llama/{math,gsm,code,chat}_confirmation.json, 128 prompts,
cap 2,048, greedy, seed 0, BF16 SDPA, CUDA-synchronized timer), for the two candidate drafters adapted to Llama-3.2-3B.

The module is compiled by paper_bridge.load (the ONE pre-registered AST transformation: the literal 'T4' bridge switch
becomes `pair in ('T4','T5')`, --pair choices + T3/T5; inverse-transform identity proved) so that
  T3 (Llama-3.1-8B DFlash, identical tokenizer): plain dflash_generate with the source embedding/head facade, as T1/T2;
  T5 (Qwen3-4B DFlash, Qwen tokenizer): the paper's live T4 bridge (t4/generation.py:cross_generate) and facade, as T4.
Rebound module-level names (E2a/E3 pattern): HERE -> this package; execution_guard -> this policy (+ Slurm check; full
mapped runs also require validation/proxy_release.json, i.e. the prediction is locked before any outcome exists);
source_hashes -> canonical + wrapper hashes; read -> configs/T5.json from this package.
The paper's T3 cells came from dflash_phase2_remaining_20260915/standalone.py; E7 evaluates BOTH pairs with the canonical
evaluator (the only harness with the bridge), so the comparison is like for like; the paper's T3 values are shown beside
(replication column, README 2.6).

  e7_eval.py --pair {T3,T5} --task {math,gsm,code,chat} --method mapped --checkpoint <E7 export of the pair>
             --temperature 0 --timing-pass {0,1,2} [--preflight]
  e7_eval.py --pair T3 --task ... --method ar --temperature 0 --timing-pass 0        (optional O1)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402
import paper_bridge  # noqa: E402

canonical = paper_bridge.load('evaluate.py', 'e7_canonical_evaluate')
_canonical_hashes = canonical.source_hashes
_ARGV = {}


def execution_guard(preflight=False):
    if preflight:
        E.guard('evaluation_preflight_authorized')
        return
    if _ARGV.get('--method') == 'ar':
        E.guard('o1_ar_authorized')
        return
    E.guard('o2_tie_passes_authorized' if _ARGV.get('--timing-pass') in ('1', '2') else 'evaluation_authorized')
    E.require_release('proxy_release.json')
    if _ARGV.get('--pair') == 'T6':   # Amendment A3: T6 proxies + 3-way prediction locked before any T6 evaluation output
        E.require_release(E.E7B_PROXY_RELEASE)
        if _ARGV.get('--timing-pass') != '0':
            raise SystemExit('E7b runs no O2 tie passes (A3.3)')


def source_hashes():
    extra = {f'e7/{n}': E.sha(HERE / n) for n in ('e7_eval.py', 'common_e7.py', 'paper_bridge.py', 'data/configs/T5.json')}
    if _ARGV.get('--pair') == 'T6':   # Amendment A3
        extra['e7/data/configs/T6.json'] = E.sha(HERE / 'data/configs/T6.json')
    return dict(_canonical_hashes(), **extra)


def check_argv(argv):
    v = lambda flag: argv[argv.index(flag) + 1] if flag in argv else None
    for f in ('--pair', '--method', '--timing-pass', '--checkpoint', '--temperature'):
        _ARGV[f] = v(f)
    if v('--pair') not in E.ALL_PAIRS or v('--temperature') not in ('0', '0.0') or v('--task') not in E.TASKS:
        raise SystemExit('E7 evaluates --pair T3|T5, the four Llama workloads, at --temperature 0 only')
    if v('--method') == 'mapped':
        if v('--checkpoint') != E.export_rel(v('--pair')):
            raise SystemExit(f"E7 mapped runs must use --checkpoint {E.export_rel(v('--pair'))}")
    elif not (v('--method') == 'ar' and v('--pair') == 'T3'):
        raise SystemExit('E7 runs mapped (both pairs) and, optionally, AR under the T3 label')
    if '--workers' in argv or '--trace-prompts' in argv or '--profile-bridge' in argv:
        raise SystemExit('single worker, no tracing')


canonical.HERE = HERE
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes

if __name__ == '__main__':
    check_argv(sys.argv)
    E.verify_pins()
    canonical.main()
