#!/usr/bin/env python3
"""X5 S1: rollouts and dense features of E2 training subset 43 for the two Qwen3-8B LoRA targets, through the
UNCHANGED paper collector experiments/paper_expansion_20260919/collect_missing.py (8B path: vLLM greedy BF16 with the
target LoRA live, cap 4096; capture = Transformers SDPA with the merged PEFT target, the drafter's 5 target layers).

  python x5_s1.py --scope 8b_{math,codealpaca} --stage {generate,capture} [--preflight]

collect_missing.py is read from its original path (SHA-256 pinned b4284de4) and executed with __file__ = that path, so
the contract's `code` field is the paper's. Exactly FOUR source-text substitutions (E9's 1-4; each must occur once):
  1-2  output locations: rollout/contract folder base, vLLM/inductor/triton cache base -> X5_OUT (= <package>/s1)
  3-4  input locations of setup(): prompt cohorts and cache inventories -> X5_DATA (= <package>/data/s1)
data/s1/prompt_data = byte copies of the paper's 8b_<d>_subset{43,44}.json; data/s1/cache_inventory = the paper's
selection contracts with missing_ids = all 4,096 subset-43 IDs (subset 44: none). Rebound names: execution_guard
(X5 policy) and require_release (X5 validation/<name>, contract = the collection key)."""
import sys, types
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x5_common as X  # noqa: E402

SOURCE = X.X / 'collect_missing.py'
SUBSTITUTIONS = [
    ("folder=HERE/('preflight_collection' if a.preflight else 'collection')/a.scope/key",
     "folder=X5_OUT/('preflight_collection' if a.preflight else 'collection')/a.scope/key"),
    ("os.environ[variable]=str(HERE/'runtime_cache'/'collection'/leaf)",
     "os.environ[variable]=str(X5_OUT/'runtime_cache'/'collection'/leaf)"),
    ("selections=[read(HERE/'prompt_data'/f'{name}_subset{s}.json') for s in (43,44)]",
     "selections=[read(X5_DATA/'prompt_data'/f'{name}_subset{s}.json') for s in (43,44)]"),
    ("inventories=[read(HERE/'cache_inventory'/f'{scope}_subset{s}.json') for s in (43,44)]",
     "inventories=[read(X5_DATA/'cache_inventory'/f'{scope}_subset{s}.json') for s in (43,44)]"),
]


def substituted_source(text=None):
    text = SOURCE.read_text() if text is None else text
    for old, new in SUBSTITUTIONS:
        assert text.count(old) == 1, f'substitution target must occur exactly once: {old}'
        text = text.replace(old, new)
    return text


def build_module():
    mod = types.ModuleType('collect_missing')
    mod.__file__ = str(SOURCE)
    mod.X5_OUT = PKG / 's1'
    mod.X5_DATA = X.S1_DATA
    sys.path.insert(0, str(X.X))
    exec(compile(substituted_source(), str(SOURCE), 'exec'), mod.__dict__)
    return mod


def install(mod):
    def execution_guard(preflight=False):
        X.guard('x5_s1_preflight_authorized' if preflight else 'x5_s1_authorized')

    def require_release(path, contract):     # canonical HERE/validation/<name> -> X5 validation/<name>
        X.require_release(Path(path).name, contract)

    mod.execution_guard = execution_guard
    mod.require_release = require_release
    return mod


def main():
    scope = sys.argv[sys.argv.index('--scope') + 1]
    assert scope in X.SCOPES.values(), scope
    X.verify()
    install(build_module()).main()


if __name__ == '__main__':
    main()
