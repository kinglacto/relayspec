#!/usr/bin/env python3
"""S1 rollout regeneration: the UNCHANGED E2 collector experiments/paper_expansion_20260919/collect_missing.py,
generate stage only, for the E2 records whose token sequences were purged (math 2,705; NanoCoder 5,618).

  python rebuttal/runs/l1_lora_sweep_20261107/s1_generate.py --scope {4b_math,4b_nanocoder} --stage generate [--preflight]

collect_missing.py is read from its original path (SHA-256 pinned b4284de4, the collector of the released E2
contracts) and executed with __file__ = that path, so its contract (and key) is computed by the paper's code from the
same inputs: selected cohorts, cache inventories (=> the same missing IDs), model/adapter/tokenizer files, capture code
pins, library versions. audit_s1.py requires the key to equal the paper's released key
(b71ac776... math, 457c49a2... NanoCoder) before anything full is released.
Exactly two OUTPUT-LOCATION substitutions are applied to the source text (each must occur once):
    folder=HERE/('preflight_collection' ...)  -> folder=L1_OUT/(...)       rollouts/contract -> this package (s1/)
    VLLM/inductor/triton cache root HERE/...  -> L1_OUT/...                 runtime caches -> this package (s1/)
HERE itself is unchanged (prompt_data/, cache_inventory/ and the capture_lora4b.py pin are read from the canonical
directory). Rebound names: execution_guard (package policy), require_release (package validation/ directory).
The capture stage is not used here: s1_capture.py captures every E2 record (reused + new) through the same
capture_lora4b.capture_dense() so that all features share one provenance.
"""
import os
import sys
import types
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1 import X, read  # noqa: E402
import common_l1  # noqa: E402
import pinned  # noqa: E402

SOURCE = X / 'collect_missing.py'
SUBSTITUTIONS = [
    ("folder=HERE/('preflight_collection' if a.preflight else 'collection')/a.scope/key",
     "folder=L1_OUT/('preflight_collection' if a.preflight else 'collection')/a.scope/key"),
    ("os.environ[variable]=str(HERE/'runtime_cache'/'collection'/leaf)",
     "os.environ[variable]=str(L1_OUT/'runtime_cache'/'collection'/leaf)"),
]


def substituted_source(text=None):
    text = SOURCE.read_text() if text is None else text
    for old, new in SUBSTITUTIONS:
        assert text.count(old) == 1, f'substitution target must occur exactly once: {old}'
        text = text.replace(old, new)
    return text


def main():
    i = sys.argv.index('--scope'); scope = sys.argv[i + 1]
    i = sys.argv.index('--stage'); stage = sys.argv[i + 1]
    if scope not in ('4b_math', '4b_nanocoder') or stage != 'generate':
        raise SystemExit('S1 regenerates only the purged 4B math/NanoCoder rollouts (stage generate)')
    pinned.verify('generate')
    mod = types.ModuleType('collect_missing')
    mod.__file__ = str(SOURCE)
    mod.L1_OUT = PKG / 's1'
    sys.path.insert(0, str(X))
    exec(compile(substituted_source(), str(SOURCE), 'exec'), mod.__dict__)

    def execution_guard(preflight=False):
        common_l1.guard('s1_preflight_authorized' if preflight else 's1_authorized')

    def require_release(path, contract):   # canonical path HERE/validation/<name> -> package validation/<name>
        common_l1.require_release(Path(path).name, contract)

    mod.execution_guard = execution_guard
    mod.require_release = require_release
    mod.main()


if __name__ == '__main__':
    main()
