#!/usr/bin/env python3
"""L4 fit wrapper: L1's fit wrapper (rebuttal/runs/l1_lora_sweep_20261107/l1_fit.py, imported unchanged) around the
UNCHANGED paper trainer experiments/paper_expansion_20260919/fit_lora.py, with one more minimal parameterization:
the training-set size N of the paper's small-data rule.

Launch exactly like L1 / the paper (torchrun, 2 GPUs):
  python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/l45_maps_vs_lora_20261107/l4_fit.py \
      --lr 3e-4 --manifest rebuttal/runs/l45_maps_vs_lora_20261107/manifests/4b_math_subset43_n512.json --size 4b \
      --kind body_r128 [--preflight]

How the recipe stays the paper's/L1's (proved by test_cpu.py and verify_contracts.py S1/S3):
 1. l1_fit.transformed_tree() (L1's AST transformation, unchanged: four 1e-4 literals -> LR, --kind choices -> KINDS)
    is taken as is, and ONE further transformation is applied:
      the int literal 512 (one-epoch update count) at line 140 and the three at line 162 (5 % warmup + cosine
      schedule length)                                              -> STEPS = N / 8
      the int literal 4096 at line 94 (assert presentations) and at line 203 (summary recipe.examples) -> EXAMPLES = N
    The 4096 literals at line 90 (response cap assertion) and line 147 (response cap passed to batches()) are NOT
    touched. Back-substituting 512/4096 gives L1's tree exactly; back-substituting LR/KINDS as well gives the paper's
    tree exactly. At N = 4,096 the compiled code is L1's code (and at LR 1e-4 the paper's).
    This is the paper's small-data rule (experiments/dflash_small_scaling_20260916/worker.sh: --epochs 1
    --max-steps N/8, nested prefix manifests, the relative 5 % warmup + cosine schedule over N/8 updates, final
    checkpoint); test_cpu.py T3 proves the learning-rate sequence equals the small-data trainer's for every N.
 2. l1_fit.install() rebinds the module exactly as for L1 (load_model -> body_r11 VARIANTS extension, maps_r128 PCA
    root = L1's audited S1 PCA bases, identity/HERE/guard/source_hashes); this wrapper then rebinds
      HERE            -> this package (fits/, preflight/, validation/<run>_release.json)
      execution_guard -> this package's execution_policy.json (+ Slurm allocation check)
      source_hashes   -> L1's implementation map (canonical + l1/* + L1 PCA) + l45/l4_fit.py + l45/common_l45.py
      identity        -> canonical identity + '_lr<tag>' (L1) + '_n<N>'
    Data loader, batching, anchors, seeds, AdamW, clipping, DDP, checkpointing and export are the paper's code.
 3. The manifest must be one of this package's prefix manifests, and its items must equal the first N items of L1's
    node manifest whose contract equals L1's audited S1 receipt (checked at run time on every rank).
"""
import ast
import os
import sys
import types
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l45 import (ROOT, X, L1, LRS, SIZES, SUBSET, FULL, PRIMARY, O1, L1_MANIFEST, digest, read, sha,  # noqa: E402
                        verify_l1, load_l1)

STEPS_LINES = [140, 162, 162, 162]   # steps = 2 if a.preflight else 512 ; the schedule's .05*512 / .05*512 / .95*512
EXAMPLES_LINES = [94, 203]           # assert presentations == 4096 ; summary recipe examples=4096
KEPT_4096_LINES = [90, 147]          # response cap (assertion; batches(..., 4096)) -- unchanged
KINDS = PRIMARY + O1


def l1_modules():
    """L1's wrapper module, loaded from L1's folder (pinned SHA-256; import only defines functions and constants)."""
    verify_l1(local=False)
    l1_fit = load_l1('l1_fit')
    assert Path(l1_fit.__file__).resolve() == (L1 / 'l1_fit.py').resolve()
    return l1_fit


class _Steps(ast.NodeTransformer):
    def __init__(self):
        self.steps, self.examples, self.kept = [], [], []

    def visit_Constant(self, node):
        if type(node.value) is int and node.value == 512:
            self.steps.append(node.lineno)
            return ast.copy_location(ast.Name(id='STEPS', ctx=ast.Load()), node)
        if type(node.value) is int and node.value == 4096:
            if node.lineno in EXAMPLES_LINES:
                self.examples.append(node.lineno)
                return ast.copy_location(ast.Name(id='EXAMPLES', ctx=ast.Load()), node)
            self.kept.append(node.lineno)
        return node


def transformed_tree(l1_fit, source=None):
    """(original AST, L1-transformed AST, L4-transformed AST). Refuses unless exactly the expected nodes changed."""
    original, l1_tree = l1_fit.transformed_tree(source)
    _, again = l1_fit.transformed_tree(source)
    t = _Steps()
    new = ast.fix_missing_locations(t.visit(again))
    assert sorted(t.steps) == STEPS_LINES, f'unexpected 512 literals at {t.steps}'
    assert sorted(t.examples) == EXAMPLES_LINES, f'unexpected 4096 literals at {t.examples}'
    assert sorted(t.kept) == KEPT_4096_LINES, f'unexpected kept 4096 literals at {t.kept}'
    return original, l1_tree, new


def build_module(l1_fit, lr, n):
    l1_fit.pinned.verify('fit')
    _, _, tree = transformed_tree(l1_fit)
    mod = types.ModuleType('fit_lora')
    mod.__file__ = str(l1_fit.FIT_LORA)
    mod.LR, mod.KINDS, mod.STEPS, mod.EXAMPLES = lr, list(l1_fit.KINDS), n // 8, n
    assert n % 8 == 0 and n >= 16
    sys.path.insert(0, str(X))   # 'import common' -> paper_expansion common (as when the paper ran fit_lora.py)
    exec(compile(tree, str(l1_fit.FIT_LORA), 'exec'), mod.__dict__)
    sys.modules['fit_lora'] = mod
    return mod


def install(l1_fit, mod, lr, n):
    l1_fit.install(mod, lr, SUBSET)            # L1's rebinding (identity with LR tag, load_model extensions, hashes)
    l1_hashes, l1_identity = mod.source_hashes, mod.identity

    def execution_guard(preflight=False):
        key = 'fit_preflight_authorized' if preflight else 'fit_authorized'
        policy = read(PKG / 'execution_policy.json')
        if not policy.get(key, False):
            raise RuntimeError(f'{key} is false in {PKG.name}/execution_policy.json; not released')
        if not os.environ.get('SLURM_JOB_ID'):
            raise RuntimeError('GPU work requires a recorded Slurm allocation.')

    def source_hashes():
        return dict(l1_hashes(), **{'l45/l4_fit.py': sha(__file__), 'l45/common_l45.py': sha(PKG / 'common_l45.py')})

    def identity(domain, seed, kind):
        return f'{l1_identity(domain, seed, kind)}_n{n}'

    mod.HERE = PKG
    mod.execution_guard = execution_guard
    mod.source_hashes = source_hashes
    mod.identity = identity
    return mod


def check_prefix(m):
    """The manifest is a prefix of L1's audited S1 subset-43 manifest (node copy, read-only)."""
    d, n = m['domain'], m['presentations']
    assert m['contract'] == digest({k: v for k, v in m.items() if k != 'contract'})
    assert n in SIZES and m['unique_examples'] == m['l45_prefix'] == n and m['subset_seed'] == SUBSET and len(m['items']) == n
    assert m['l45_source_manifest_contract'] == L1_MANIFEST[d]
    source = read(L1 / f'manifests/4b_{d}_subset{SUBSET}.json')
    assert source['contract'] == L1_MANIFEST[d] == digest({k: v for k, v in source.items() if k != 'contract'})
    assert len(source['items']) == FULL and source['items'][:n] == m['items'], 'not the first N items of the L1 manifest'
    rest = {k: v for k, v in m.items() if not k.startswith('l45_') and k not in ('items', 'presentations', 'unique_examples', 'contract')}
    assert rest == {k: v for k, v in source.items() if k not in ('items', 'presentations', 'unique_examples', 'contract')}


def _arg(flag, pop=False):
    i = sys.argv.index(flag); v = sys.argv[i + 1]
    if pop:
        del sys.argv[i:i + 2]
    return v


def main():
    tag = _arg('--lr', pop=True); lr = LRS[tag]
    manifest, kind = _arg('--manifest'), _arg('--kind')
    assert kind in KINDS, f'kind {kind} is not part of L4'
    assert _arg('--size') == '4b'
    assert Path(ROOT / manifest).resolve().parent == (PKG / 'manifests').resolve(), 'manifest must be an L4 prefix manifest'
    if kind in O1 and '--preflight' not in sys.argv:
        policy = read(PKG / 'execution_policy.json')
        if not policy.get('o1_authorized', False):
            raise RuntimeError('o1_authorized is false: the equal-parameter extension (O1) was not released')
    m = read(ROOT / manifest)
    check_prefix(m)
    l1_fit = l1_modules()
    install(l1_fit, build_module(l1_fit, lr, m['presentations']), lr, m['presentations']).main()


if __name__ == '__main__':
    main()
