#!/usr/bin/env python3
"""X4 fit (torchrun, 2 GPUs):  x4_fit.py --arm <maps_full|fusion_delta>_lr<tag> --domain d [--preflight]
E9's fit path UNCHANGED (e9_fit.fit_tree: the paper fit_lora.py compiled from its pinned original; e9_fit.install: its
domain pre-import for nacha/medical), plus L1's single learning-rate transform: the four 1e-4 literals of fit_lora.py
(lines 103, 119, 162, 203: contract lr, AdamW lr, schedule peak, summary lr) -> the name LR. Rebound after install:
HERE -> this package; execution_guard -> X4 policy; require_release -> X4 release; identity -> + '_lr<tag>';
source_hashes -> + X4 files and dev files."""
import ast, sys, types
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x4_common as X  # noqa: E402
import e9_fit as E  # noqa: E402
LR_LINES = [103, 119, 162, 203]


class _LR(ast.NodeTransformer):
    def __init__(self):
        self.lines = []

    def visit_Constant(self, node):
        if type(node.value) is float and node.value == 1e-4:
            self.lines.append(node.lineno)
            return ast.copy_location(ast.Name(id='LR', ctx=ast.Load()), node)
        return node


def build(lr):
    E.pinned.verify('fit')
    _, tree = E.fit_tree(False)
    t = _LR(); tree = ast.fix_missing_locations(t.visit(tree))
    assert sorted(t.lines) == LR_LINES, t.lines
    mod = types.ModuleType('fit_lora'); mod.__file__ = str(E.FIT_LORA); mod.LR = lr
    sys.path.insert(0, str(E.X))
    exec(compile(tree, str(E.FIT_LORA), 'exec'), mod.__dict__)
    sys.modules['fit_lora'] = mod
    return mod


def main():
    argv = sys.argv[1:]
    aid, d = argv[argv.index('--arm') + 1], argv[argv.index('--domain') + 1]
    preflight = '--preflight' in argv
    assert aid in X.ARMS and d in X.DOMAINS and not [x for x in argv if x not in ('--arm', aid, '--domain', d, '--preflight')]
    X.guard('x4_fit_preflight_authorized' if preflight else 'x4_fit_authorized')
    a = X.ARMS[aid]
    mod = E.install(build(a['lr']), a['kind'])
    e9_hashes = mod.source_hashes

    def release(path, contract):
        r = X.read(PKG / 'validation' / f'fit_{aid}_{d}_release.json')
        assert r['passed'] and r['manual_audit'] and r['x4'] == X.package_hashes(), 'stale or missing X4 fit release'

    mod.HERE = PKG
    mod.execution_guard = lambda preflight=False: None          # X4 guard applied above
    mod.require_release = release
    mod.identity = lambda domain, seed, kind: f"{domain}_subset{seed}_{kind}_lr{a['tag']}"
    mod.source_hashes = lambda: dict(e9_hashes(), **X.package_hashes())
    sys.argv = ['fit_lora.py', '--manifest', X.manifest_rel(d), '--kind', a['kind'], '--size', '4b'] + (['--preflight'] if preflight else [])
    mod.main()


if __name__ == '__main__':
    main()
