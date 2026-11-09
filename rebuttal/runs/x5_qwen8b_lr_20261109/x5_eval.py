#!/usr/bin/env python3
"""X5 dev evaluation:  x5_eval.py --arm <aid> --domain d | --native --domain d
The paper's canonical evaluator experiments/paper_expansion_20260919/evaluate.py (SHA-256 pinned ddc05c57), compiled
from its original path, unchanged: --size 8b --domain d --method mapped|native, greedy (temperature 0), cap 2048 (the
cap of the paper's 8B Table 2 contracts), BF16/SDPA, timing pass 0, --workers 2 --worker 0 on the X5 dev file
(= exactly the 64 dev prompts). Rebound after compile: resolve_case -> the canonical 8B case with eval = the X5 dev
file and 'x5_split': 'dev'; HERE -> this package (evaluations/<key>/part0.json); execution_guard -> X5 policy (applied
here); require_release -> X5 eval release, export sha256 re-checked; source_hashes -> + X5 files."""
import sys, types
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x5_common as X  # noqa: E402
EVALUATE = X.X / 'evaluate.py'


def build():
    X.verify()
    mod = types.ModuleType('evaluate'); mod.__file__ = str(EVALUATE)
    sys.path.insert(0, str(X.X))
    exec(compile(EVALUATE.read_text(), str(EVALUATE), 'exec'), mod.__dict__)
    return mod


def main():
    argv = sys.argv[1:]
    d = argv[argv.index('--domain') + 1]
    native = '--native' in argv
    aid = None if native else argv[argv.index('--arm') + 1]
    assert d in X.DOMAINS and (native or aid in X.ARMS)
    X.guard('x5_eval_dev_authorized')
    mod = build()
    canonical_case, canonical_hashes = mod.resolve_case, mod.source_hashes

    def resolve_case(a):
        c = canonical_case(a)
        assert a.size == '8b' and a.domain == d and c['eval'].endswith(f'qwen8b_data/{d}_eval.json')
        return dict(c, eval=X.DEV[d], x5_split='dev')

    def release(path, key):
        if native:
            return
        r = X.require_release(f'eval_{aid}_{d}_release.json')
        assert X.sha(X.ROOT / X.export_rel(aid, d)) == r['export_sha256'], 'export/release mismatch'

    mod.resolve_case = resolve_case
    mod.HERE = PKG
    mod.execution_guard = lambda preflight=False: None
    mod.require_release = release
    mod.source_hashes = lambda: dict(canonical_hashes(), **X.package_hashes())
    sys.argv = ['evaluate.py', '--size', '8b', '--domain', d, '--method', 'native' if native else 'mapped', '--temperature', '0',
                '--cap', '2048', '--timing-pass', '0', '--workers', '2', '--worker', '0'] + ([] if native else ['--checkpoint', X.export_rel(aid, d)])
    mod.main()


if __name__ == '__main__':
    main()
