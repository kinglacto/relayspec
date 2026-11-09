#!/usr/bin/env python3
"""X4 dev evaluation:  x4_eval.py --arm <aid> --domain d | --native --domain d
E9's evaluator path UNCHANGED (e9_eval.build_module/install: the canonical evaluate.py with E9's domain choices and case),
on the X4 dev file (data/dev/4b_<d>_dev.json; --workers 2 --worker 0 = the 64 dev prompts), greedy, timing pass 0.
Rebound after install: resolve_case -> E9's case with eval = the X4 dev file and 'x4_split': 'dev'; HERE -> this
package; execution_guard -> X4 policy; require_release -> X4 eval release (export sha256 checked); source_hashes -> + X4."""
import sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x4_common as X  # noqa: E402
import e9_eval as EV  # noqa: E402


def main():
    argv = sys.argv[1:]
    d = argv[argv.index('--domain') + 1]
    native = '--native' in argv
    aid = None if native else argv[argv.index('--arm') + 1]
    assert d in X.DOMAINS and (native or aid in X.ARMS)
    X.guard('x4_eval_dev_authorized')
    import pinned
    pinned.verify('eval')
    mod = EV.install(EV.build_module())
    e9_case, e9_hashes = mod.resolve_case, mod.source_hashes

    def resolve_case(a):
        return dict(e9_case(a), eval=X.DEV[d], x4_split='dev')

    def release(path, key):
        if native:
            return
        r = X.read(PKG / 'validation' / f'eval_{aid}_{d}_release.json')
        assert r['passed'] and r['manual_audit'] and X.sha(X.ROOT / X.export_rel(aid, d)) == r['export_sha256'], 'export/release mismatch'

    mod.resolve_case = resolve_case
    mod.HERE = PKG
    mod.execution_guard = lambda preflight=False: None
    mod.require_release = release
    mod.source_hashes = lambda: dict(e9_hashes(), **X.package_hashes())
    sys.argv = ['evaluate.py', '--domain', d, '--method', 'native' if native else 'mapped', '--temperature', '0',
                '--timing-pass', '0', '--workers', '2', '--worker', '0'] + ([] if native else ['--checkpoint', X.export_rel(aid, d)])
    mod.main()


if __name__ == '__main__':
    main()
