#!/usr/bin/env python3
"""E9 Amendment A3 (2026-11-12): autoregressive (AR) baseline of the two new LoRA targets, so that the existing E9
native / maps_full / body_r128 throughputs can be expressed as x-AR. Runs the UNCHANGED canonical evaluator
experiments/paper_expansion_20260919/evaluate.py with its own `--method ar` (block size 1, no drafter loaded; the
method the paper's and E7's AR baselines used), through e9_eval.py's module (same AST change, same rebound
resolve_case / HERE / source_hashes; e9_eval.py itself is not modified). Only two names are rebound on top of it:
  execution_guard -> ar_preflight_authorized (bounded preflight) / ar_authorized (full runs) + Slurm check
  source_hashes   -> e9_eval's map + e9/e9_ar_eval.py (this file)
Full runs additionally need the audited release validation/eval_<key>_release.json (evaluate.py's own check), written
by audit_ar.py only after the bounded AR preflight of the same target passed.

  python e9_ar_eval.py --domain {nacha,medical} --method ar --temperature 0 --timing-pass 0 --preflight
  python e9_ar_eval.py --domain {nacha,medical} --method ar --temperature 0 --timing-pass P --worker W --workers 8

Greedy, cap 2,048, BF16 SDPA, seed 0, the two 64-token warmups (per shard process), the timer and the 128 evaluation
prompts are the evaluator's own; the LoRA is merged into the target exactly as in the native and mapped runs.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e9  # noqa: E402
from common_e9 import DOMAINS, sha  # noqa: E402
import e9_eval  # noqa: E402  (imported as a module: nothing runs, --base-target is not consumed)


def check_argv(argv):
    v = lambda flag: argv[argv.index(flag) + 1] if flag in argv else None
    if v('--domain') not in DOMAINS or v('--method') != 'ar' or v('--temperature') not in ('0', '0.0'):
        raise SystemExit('E9 AR: --domain nacha|medical --method ar --temperature 0 only')
    for bad in ('--base-target', '--checkpoint', '--pair', '--task', '--trace-prompts', '--trace-only', '--profile-bridge',
                '--timing-smoke', '--preflight-case', '--cap', '--seed'):
        if bad in argv:
            raise SystemExit(f'E9 AR: {bad} is not allowed')
    if v('--size') not in (None, '4b'):
        raise SystemExit('E9 AR: 4B targets only')
    if '--preflight' in argv and ('--workers' in argv or '--worker' in argv):
        raise SystemExit('E9 AR: the bounded preflight is one shard')


def main():
    check_argv(sys.argv)
    import pinned
    pinned.verify('eval')
    mod = e9_eval.install(e9_eval.build_module(), base=False)
    e9_hashes = mod.source_hashes

    def source_hashes():
        return dict(e9_hashes(), **{'e9/e9_ar_eval.py': sha(__file__)})

    def execution_guard(preflight=False):
        common_e9.guard('ar_preflight_authorized' if preflight else 'ar_authorized')

    mod.source_hashes = source_hashes
    mod.execution_guard = execution_guard
    mod.main()


if __name__ == '__main__':
    main()
