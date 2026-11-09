#!/usr/bin/env python3
"""X3 fit (EAGLE venv): the paper's EAGLE-3 trainer experiments/phase1_eagle_auf_20260916/train.py, as compiled by L7
(l7_train.substituted_source('maps'): output root E and feature cache relocated, nothing else), plus
  * the learning-rate transform of L7 (the three 1e-4 literals -> LR; always applied, LR = the arm's value);
  * direct arm only, ONE substitution: draft.fc=Maps(draft.fc.weight) -> draft.fc=X3_DELTA(draft.fc.weight).
    X3_DELTA has the Maps interface (W, folded(), FP32 forward) with W = Delta F (2560 x 7680, zero init): fc(h) =
    (F + W) h. Same trainable count as the maps (19,660,800); the loop, AdamW, schedule, clipping, export are the paper's.
  x3_fit.py --arm <maps|direct>_lr<tag> --domain d [--gate]     (full: torchrun 2 GPUs; gate: 1 GPU, 2 updates)"""
import ast, sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x3_common as X  # noqa: E402
import l7_train as T  # noqa: E402  (L7's wrapper module; its main() is not run)

DIRECT_SUB = ('draft.fc=Maps(draft.fc.weight);draft.eval();draft.tree_mask=None',
              'draft.fc=X3_DELTA(draft.fc.weight);draft.eval();draft.tree_mask=None')


def code(kind):
    text = T.substituted_source('maps')
    if kind == 'direct':
        assert text.count(DIRECT_SUB[0]) == 1
        text = text.replace(*DIRECT_SUB)
    t = T._LR(); tree = ast.fix_missing_locations(t.visit(ast.parse(text)))
    assert len(t.lines) == T.LR_LITERALS, t.lines
    return compile(tree, str(T.SOURCE), 'exec')


def delta_class():
    import torch

    class Delta(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.register_buffer('base', base.detach().float())
            self.W = torch.nn.Parameter(torch.zeros_like(self.base))

        def forward(self, h):
            return torch.nn.functional.linear(h.float(), self.base + self.W).to(h.dtype)

        def folded(self):
            return self.base + self.W
    return Delta


def main():
    argv = sys.argv[1:]
    aid, d = argv[argv.index('--arm') + 1], argv[argv.index('--domain') + 1]
    gate = '--gate' in argv
    assert aid in X.ARMS and d in X.DOMAINS and not (gate and aid not in X.GATE_ARMS), (aid, d)
    X.guard('x3_gate_authorized' if gate else 'x3_fit_authorized')
    X.C7.verify_pins('train')
    if not gate:
        r = X.read(PKG / 'validation' / f'fit_{aid}_{d}_release.json')
        assert r['passed'] and r['manual_audit'] and r['x3'] == X.package_hashes(), 'stale or missing X3 fit release'
    a = X.ARMS[aid]
    g = {'__name__': '__main__', '__file__': str(T.SOURCE), 'L7_E': X.fit_dir(aid), 'L7_CACHE': X.L7_DIR / 'capture/paired',
         'LR': a['lr']}
    if a['kind'] == 'direct':
        g['X3_DELTA'] = delta_class()
    sys.argv = [str(T.SOURCE), '--domain', d] + (['--gate'] if gate else [])
    exec(code(a['kind']), g)


if __name__ == '__main__':
    main()
