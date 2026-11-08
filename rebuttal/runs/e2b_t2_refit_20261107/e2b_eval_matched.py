#!/usr/bin/env python3
"""E2b wrapper for the CodeAlpaca cells: the ORIGINAL matched-domain harness, unmodified.

Harness: experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py (sha b9c7e39c..., the harness that produced
the paper's T2 CodeAlpaca cell), loaded from its original path so its contract code_sha256 is the paper's. Its main()
runs as is for --pair T2 --domain codealpaca: Transformers BF16 SDPA, greedy, seed 42, 2,048-token cap, 2 warmup
prompts, Qwen template with thinking disabled + runtime prompt-ID check, source embedding/head facade for mapped runs,
CUDA-synchronized timer, 8 length-stratified bounded prompts for --preflight.

Rebound module-level names only:
  HERE -> this package. The harness's own guard therefore reads THIS execution_policy.json
          (evaluation_preflight_authorized / evaluation_authorized), outputs go to preflight_evaluations/ and
          evaluations/<key>/pass<N>.json, releases are read from validation/eval_<key>_release.json, and the harness's own
          checkpoint('T2','codealpaca') resolves to fits/T2_subsetmatched_codealpaca_20260922_fivew/export/overrides.safetensors,
          i.e. exactly where the E2b refit is exported (no checkpoint rebinding needed).
  BASE -> --cohort codealpaca_fresh:    fresh_matched/ (data/frozen/codealpaca_confirmation.json = byte-identical copy of the
                                         E2a fresh matched-format file; codealpaca_warmup.json = byte-identical original warmup)
          --cohort codealpaca_original: unchanged (experiments/dflash_matched_domain_20260922, the paper's prompts)
The harness is loaded lazily (in main), exactly like e2a_eval_matched.py: build_code_bundle.py's IMPORT_CHECK imports
every *_eval_matched.py after putting the phase-2 'common' module into sys.modules, which the harness must not see.

Usage: e2b_eval_matched.py --cohort {codealpaca_fresh,codealpaca_original} --method {native,mapped} --timing-pass {0,1,2} [--preflight]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import ORIGINAL_HARNESS, PKG, load_original, provenance, require_policy  # noqa: E402

COHORTS = ('codealpaca_fresh', 'codealpaca_original')
harness = None
ORIGINAL_BASE = None


def load():
    global harness, ORIGINAL_BASE
    if harness is None:
        harness = load_original(ORIGINAL_HARNESS, 'e2b_evaluate_matched')
        ORIGINAL_BASE = harness.BASE
        harness.HERE = PKG
    return harness


def select(cohort):
    h = load()
    h.BASE = PKG / 'fresh_matched' if cohort == 'codealpaca_fresh' else ORIGINAL_BASE
    return ['HERE -> package', f'BASE -> {h.BASE}']


def _pop(flag, choices):
    if flag not in sys.argv:
        raise SystemExit(f'{flag} is required')
    i = sys.argv.index(flag)
    value = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    if value not in choices:
        raise SystemExit(f'{flag} must be one of {sorted(choices)}')
    return value


def main():
    cohort = _pop('--cohort', COHORTS)
    rest = sys.argv[1:]
    for forbidden in ('--pair', '--domain'):
        if forbidden in rest:
            raise SystemExit(f'{forbidden} is fixed by E2b (T2, codealpaca)')
    i = rest.index('--method') if '--method' in rest else None
    if i is None or rest[i + 1] not in ('native', 'mapped'):
        raise SystemExit('--method native|mapped is required')
    preflight = '--preflight' in rest
    require_policy('evaluation_preflight_authorized' if preflight else 'evaluation_authorized')
    rebinds = select(cohort)
    argv = [str(ORIGINAL_HARNESS), '--pair', 'T2', '--domain', 'codealpaca'] + rest
    rpass = rest[rest.index('--timing-pass') + 1] if '--timing-pass' in rest else '0'
    provenance(f"eval_matched_{cohort}_{rest[i + 1]}_{'pf' if preflight else 'p' + rpass}", ORIGINAL_HARNESS, argv, rebinds)
    sys.argv = argv
    harness.main()


if __name__ == '__main__':
    main()
