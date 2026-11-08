#!/usr/bin/env python3
"""S1 for the new targets: rollouts and dense features through the UNCHANGED E2 collector
experiments/paper_expansion_20260919/collect_missing.py (generate stage = vLLM greedy with the target LoRA live;
capture stage = capture_lora4b.capture_dense, the paper's canonical 4B vLLM-pooling capture with the LoRA live).

  python e9_s1.py --scope 4b_{nacha,medical} --stage {generate,capture} [--preflight]
  python e9_s1.py --scope 4b_math --stage generate --preflight --contract-only      (identity check, CPU only)

collect_missing.py is read from its original path (SHA-256 pinned b4284de4 = the collector of the released E2
contracts) and executed with __file__ = that path, so its contract's `code` field is the paper's. Exactly FIVE
source-text substitutions are applied (each must occur exactly once; verify_contracts.py S2 prints them):
  1-2  the two OUTPUT locations L1 also rebinds: rollout/contract folder base, vLLM/inductor/triton cache base -> E9_OUT
  3-4  the two INPUT locations of setup(): prompt cohorts and cache inventories -> E9_DATA/{prompt_data,cache_inventory}
  5    the literal --scope choices list -> SCOPES (= the paper's eight scopes + 4b_nacha, 4b_medical)
Rebound module-level names: resolve_case (imported by collect_missing from evaluate; new scopes -> common_e9.e9_case,
every paper scope -> the canonical resolve_case), execution_guard (package policy), require_release (package
validation/). Identity configuration (E9_DATA = the canonical directory, scope 4b_math): the wrapper computes the
paper's E2 math collection contract, whose digest must equal L1's/E2's released key b71ac776... (--contract-only
stops right after the contract is written, before any vLLM import; job s1pf_identity_math, audit_s1.py checks it).
"""
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_e9 import X, DOMAINS, SCOPE, write  # noqa: E402
import common_e9  # noqa: E402
import pinned  # noqa: E402

SOURCE = X / 'collect_missing.py'
PAPER_SCOPES = ['4b_math', '4b_kicad', '4b_nanocoder', '8b_math', '8b_codealpaca', 'T1', 'T2', 'T4']
SCOPES = PAPER_SCOPES + [SCOPE[d] for d in DOMAINS]
SUBSTITUTIONS = [
    ("folder=HERE/('preflight_collection' if a.preflight else 'collection')/a.scope/key",
     "folder=E9_OUT/('preflight_collection' if a.preflight else 'collection')/a.scope/key"),
    ("os.environ[variable]=str(HERE/'runtime_cache'/'collection'/leaf)",
     "os.environ[variable]=str(E9_OUT/'runtime_cache'/'collection'/leaf)"),
    ("selections=[read(HERE/'prompt_data'/f'{name}_subset{s}.json') for s in (43,44)]",
     "selections=[read(E9_DATA/'prompt_data'/f'{name}_subset{s}.json') for s in (43,44)]"),
    ("inventories=[read(HERE/'cache_inventory'/f'{scope}_subset{s}.json') for s in (43,44)]",
     "inventories=[read(E9_DATA/'cache_inventory'/f'{scope}_subset{s}.json') for s in (43,44)]"),
    ("choices=['4b_math','4b_kicad','4b_nanocoder','8b_math','8b_codealpaca','T1','T2','T4']",
     "choices=SCOPES"),
]


class ContractComputed(Exception):
    pass


def substituted_source(text=None):
    text = SOURCE.read_text() if text is None else text
    for old, new in SUBSTITUTIONS:
        assert text.count(old) == 1, f'substitution target must occur exactly once: {old}'
        text = text.replace(old, new)
    return text


def build_module(e9_data, scopes):
    mod = types.ModuleType('collect_missing')
    mod.__file__ = str(SOURCE)
    mod.E9_OUT = PKG / 's1'
    mod.E9_DATA = Path(e9_data)
    mod.SCOPES = list(scopes)
    sys.path.insert(0, str(X))
    exec(compile(substituted_source(), str(SOURCE), 'exec'), mod.__dict__)
    return mod


def install(mod, contract_only=False):
    canonical_case = mod.resolve_case

    def resolve_case(a):
        if a.pair is None and a.size == '4b' and a.domain in DOMAINS:
            return common_e9.e9_case(a.domain)
        return canonical_case(a)

    def execution_guard(preflight=False):
        common_e9.guard('s1_preflight_authorized' if preflight else 's1_authorized')

    def require_release(path, contract):    # canonical HERE/validation/<name> -> package validation/<name>
        common_e9.require_release(Path(path).name, contract)

    mod.resolve_case = resolve_case
    mod.execution_guard = execution_guard
    mod.require_release = require_release
    if contract_only:
        original_write = mod.write

        def write_then_stop(path, value):
            original_write(path, value)
            if Path(path).name == 'contract.json':
                raise ContractComputed(value)
        mod.write = write_then_stop
    return mod


def main():
    contract_only = '--contract-only' in sys.argv
    if contract_only:
        sys.argv.remove('--contract-only')
    scope = sys.argv[sys.argv.index('--scope') + 1]
    if contract_only:
        # identity check: the paper scope with the paper's own input directory, generate preflight, no GPU work
        assert scope == '4b_math' and '--preflight' in sys.argv and sys.argv[sys.argv.index('--stage') + 1] == 'generate'
        e9_data, scopes = X, PAPER_SCOPES
    else:
        assert scope in [SCOPE[d] for d in DOMAINS], 'S1 collects only the two new targets'
        e9_data, scopes = PKG / 'data', SCOPES
    pinned.verify('generate')
    mod = install(build_module(e9_data, scopes), contract_only)
    try:
        mod.main()
    except ContractComputed as stop:
        c = stop.args[0]
        out = dict(scope=scope, key=common_e9.digest(c), contract=c, wrapper='e9_s1.py', identity_configuration=True,
                   job=os.environ.get('SLURM_JOB_ID'))
        write(PKG / f's1/identity/collection_{scope}.json', out)
        print('IDENTITY_CONTRACT', scope, out['key'], flush=True)


if __name__ == '__main__':
    main()
