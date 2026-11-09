#!/usr/bin/env python3
"""X5 fit (torchrun, 2 GPUs):  x5_fit.py --arm <maps_full|fusion_delta>_lr<tag> --domain <math|codealpaca> [--preflight]
The paper's experiments/paper_expansion_20260919/fit_lora.py (SHA-256 pinned ffda0371) compiled from its original path
with __file__ = that path and --size 8b (load_model -> experiments/dflash_qwen8b_20260913: MapProjection rank 0 for
maps_full, FullDelta for fusion_delta; the paper's 8B classes, unchanged), plus L1's/X4's single learning-rate
transform: the four 1e-4 literals (lines 103, 119, 162, 203: contract lr, AdamW lr, schedule peak, summary lr) -> the
name LR. Rebound after compile (X4's pattern): HERE -> this package; execution_guard -> X5 policy (applied here);
require_release -> X5 fit release; identity -> + '_lr<tag>'; source_hashes -> + X5 files and dev files."""
import ast, sys, types
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x5_common as X  # noqa: E402
FIT_LORA = X.X / 'fit_lora.py'
LR_LINES = [103, 119, 162, 203]


class _LR(ast.NodeTransformer):
    def __init__(self):
        self.lines = []

    def visit_Constant(self, node):
        if type(node.value) is float and node.value == 1e-4:
            self.lines.append(node.lineno)
            return ast.copy_location(ast.Name(id='LR', ctx=ast.Load()), node)
        return node


def lr_tree(source=None):
    source = FIT_LORA.read_text() if source is None else source
    t = _LR(); tree = ast.fix_missing_locations(t.visit(ast.parse(source)))
    assert sorted(t.lines) == LR_LINES, t.lines
    return tree


def build(lr):
    X.verify()
    mod = types.ModuleType('fit_lora'); mod.__file__ = str(FIT_LORA); mod.LR = lr
    sys.path.insert(0, str(X.X))          # 'import common' -> paper_expansion common, as when the paper ran fit_lora.py
    exec(compile(lr_tree(), str(FIT_LORA), 'exec'), mod.__dict__)
    sys.modules['fit_lora'] = mod
    return mod


def main():
    argv = sys.argv[1:]
    aid, d = argv[argv.index('--arm') + 1], argv[argv.index('--domain') + 1]
    preflight = '--preflight' in argv
    assert aid in X.ARMS and d in X.DOMAINS and not [x for x in argv if x not in ('--arm', aid, '--domain', d, '--preflight')]
    X.guard('x5_fit_preflight_authorized' if preflight else 'x5_fit_authorized')
    a = X.ARMS[aid]
    mod = build(a['lr'])
    canonical_hashes = mod.source_hashes

    def release(path, contract):
        r = X.require_release(f'fit_{aid}_{d}_release.json')
        assert r['x5'] == X.package_hashes(), 'stale X5 fit release'

    mod.HERE = PKG
    mod.execution_guard = lambda preflight=False: None          # X5 guard applied above
    mod.require_release = release
    mod.identity = lambda domain, seed, kind: f"{domain}_subset{seed}_{kind}_lr{a['tag']}"
    mod.source_hashes = lambda: dict(canonical_hashes(), **X.package_hashes())
    sys.argv = ['fit_lora.py', '--manifest', X.manifest_rel(d), '--kind', a['kind'], '--size', '8b'] + (['--preflight'] if preflight else [])
    mod.main()


if __name__ == '__main__':
    main()
