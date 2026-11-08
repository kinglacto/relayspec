#!/usr/bin/env python3
"""L1/L2/L3 fit wrapper around the UNCHANGED E2 placement trainer experiments/paper_expansion_20260919/fit_lora.py.

Launch exactly like the paper (torchrun, 2 GPUs):
  python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/l1_lora_sweep_20261107/l1_fit.py \
      --lr 3e-4 --manifest rebuttal/runs/l1_lora_sweep_20261107/manifests/4b_math_subset43.json --size 4b --kind body_r64 [--preflight]

How the recipe stays identical (proved by test_cpu.py, diffed by verify_contracts.py):
 1. fit_lora.py is read from its original path (SHA-256 pinned) and compiled with ONE AST transformation:
    the four literal 1e-4 constants (contract lr, AdamW lr, warmup+cosine schedule peak, summary recipe lr) become
    the name LR, and the literal --kind choices list becomes the name KINDS (paper kinds + body_r11/16/64/256 and
    the L3 joint kind). The module is executed with __file__ = the original path. With LR = 1e-4 the compiled code
    is the paper's code; test_cpu.py proves that substituting the constants back yields an identical AST.
 2. Module-level names rebound before main() (the e2a_eval.py pattern):
      HERE            -> this package (fits/, preflight/, validation/ releases)
      execution_guard -> this package's execution_policy.json (+ Slurm allocation check)
      source_hashes   -> canonical hashes + this wrapper/pinned/common_l1 + the three PCA files (contract binding)
      identity        -> canonical identity with '_lr<tag>' appended (one directory per learning rate)
      load_model      -> calls the ORIGINAL load_model; for the kinds the paper code cannot build it first imports the
                         same historical model module (same environment variables) and
                           body_r11/16/64/256: appends the kind to that module's VARIANTS list (the unchanged
                                               build() then parses the rank; alpha = 2r as for body_r128)
                           mapsfull_body_r128: adds one build branch = build('body_r128') followed by the
                                               maps_full projection (identity MapProjection) on draft.fc
                           maps_r128:          points the module's R at the package PCA directory (the original
                                               five_ba32/setup/*_pca.pt are lost; README deviation D2)
    Loss, data loader, batching, anchors, seeds, AdamW, schedule, clipping, DDP, checkpointing and export are the
    paper's code. Only the learning rate (and the arm) vary.
Amendment A3 (2026-11-08, README): --lr also accepts 3e-3 (ALL_LRS), for the six A3 arms only; a 3e-3 run is
authorized by the a3_fit_* policy flags instead of fit_*. Nothing else changed.
"""
import ast
import os
import sys
import types
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1 import (ROOT, X, ALL_LRS, A3_LRS, A3_KINDS, PAPER_KINDS, NEW_KINDS, JOINT, SWEEP_SUBSET,  # noqa: E402
                       FINAL_SUBSET, DOMAINS, lr_tag, read, sha)
import pinned  # noqa: E402

FIT_LORA = X / 'fit_lora.py'
PCA_ROOT = PKG / 's1/pca_root'
LR_LINES = [103, 119, 162, 203]   # contract lr, AdamW lr, schedule peak, summary recipe lr
KINDS_LINE = 79
KINDS = PAPER_KINDS + NEW_KINDS


class _Transform(ast.NodeTransformer):
    def __init__(self):
        self.lr, self.kinds = [], []

    def visit_Constant(self, node):
        if type(node.value) is float and node.value == 1e-4:
            self.lr.append(node.lineno)
            return ast.copy_location(ast.Name(id='LR', ctx=ast.Load()), node)
        return node

    def visit_keyword(self, node):
        self.generic_visit(node)
        v = node.value
        if node.arg == 'choices' and isinstance(v, ast.List) and [getattr(e, 'value', None) for e in v.elts] == PAPER_KINDS:
            self.kinds.append(v.lineno)
            node.value = ast.copy_location(ast.Name(id='KINDS', ctx=ast.Load()), v)
        return node


def transformed_tree(source=None):
    """Return (original AST, transformed AST). Refuses unless exactly the expected nodes changed."""
    source = FIT_LORA.read_text() if source is None else source
    original = ast.parse(source)
    t = _Transform()
    new = ast.fix_missing_locations(t.visit(ast.parse(source)))
    assert sorted(t.lr) == LR_LINES, f'unexpected 1e-4 constants at {t.lr}'
    assert t.kinds == [KINDS_LINE], f'unexpected --kind choices at {t.kinds}'
    return original, new


def _arg(flag, pop=False):
    i = sys.argv.index(flag); v = sys.argv[i + 1]
    if pop:
        del sys.argv[i:i + 2]
    return v


def build_joint(model, original_build):
    """L3 placement: body LoRA r128 (unchanged build('body_r128'): LoRA injected, base frozen, LoRA in FP32, AUF
    configured, moved to CUDA) followed by the unchanged maps_full projection. Order matters: PEFT's injection
    freezes every non-adapter parameter, so the identity maps are created after it (test_cpu.py checks this).
    RNG: the LoRA initialization consumes the same draws as the body_r128 arm; the identity maps consume none."""
    wrapper, cfg = original_build('body_r128')
    draft = wrapper.draft_model
    draft.fc = model.MapProjection(draft.fc.weight, 0, False)
    assert all(p.requires_grad for p in draft.fc.parameters())
    return wrapper, cfg


def preimport(domain, kind):
    """Import the historical model module exactly as fit_lora.load_model would (same env, same path), then extend it."""
    source = ROOT / 'experiments' / ('dflash_five_ba32_20260912' if kind == 'maps_r128' else 'dflash_auf32_20260912')
    os.environ.update(SD_DOMAIN=domain, SD_OBJECTIVE='auf', SD_ANCHORS='32')   # identical to load_model
    del sys.modules['common']
    sys.path.insert(0, str(source))
    import model
    assert Path(model.__file__).resolve() == (source / 'model.py').resolve(), model.__file__
    if kind.startswith('body_r') and kind not in model.VARIANTS:
        model.VARIANTS.append(kind)
    elif kind == JOINT:
        original = model.build
        model.build = lambda k: build_joint(model, original) if k == JOINT else original(k)
    elif kind == 'maps_r128':
        model.R = PCA_ROOT     # MapProjection reads R/'setup'/f'{DOMAIN}_pca.pt'
    return model


def pca_hashes():
    out = {}
    for d in DOMAINS:
        p = PCA_ROOT / 'setup' / f'{d}_pca.pt'
        if not p.is_file():
            raise RuntimeError(f'PCA basis missing: {p} (run the S1 pca stage first)')
        out[f'l1/pca/{d}_pca.pt'] = sha(p)
    recorded = read(PKG / 'validation/pca_sha256.json')   # staged by audit_s1.py --stage full
    assert recorded == out, f'PCA files differ from the audited ones: {out} vs {recorded}'
    return out


def build_module(lr):
    pinned.verify('fit')
    _, tree = transformed_tree()
    mod = types.ModuleType('fit_lora')
    mod.__file__ = str(FIT_LORA)
    mod.LR, mod.KINDS = lr, list(KINDS)
    sys.path.insert(0, str(X))   # 'import common' -> paper_expansion common (as when the paper ran fit_lora.py)
    exec(compile(tree, str(FIT_LORA), 'exec'), mod.__dict__)
    sys.modules['fit_lora'] = mod
    return mod


def install(mod, lr, subset):
    """Rebind the module-level names of the compiled fit_lora module (see module docstring)."""
    canonical_hashes = mod.source_hashes
    canonical_load = mod.load_model
    tag = lr_tag(lr)

    def execution_guard(preflight=False):
        key = 'fit_preflight_authorized' if preflight else (
            'fit_sweep_authorized' if subset == SWEEP_SUBSET else 'fit_final_authorized')
        if tag in A3_LRS:   # Amendment A3: 3e-3 runs have their own flags (all false until each A3 gate passes)
            key = 'a3_' + key
        policy = read(PKG / 'execution_policy.json')
        if not policy.get(key, False):
            raise RuntimeError(f'{key} is false in {PKG.name}/execution_policy.json; not released')
        if not os.environ.get('SLURM_JOB_ID'):
            raise RuntimeError('GPU work requires a recorded Slurm allocation.')

    def source_hashes():
        extra = {'l1/l1_fit.py': sha(__file__), 'l1/pinned.py': sha(PKG / 'pinned.py'), 'l1/common_l1.py': sha(PKG / 'common_l1.py')}
        return dict(canonical_hashes(), **extra, **pca_hashes())

    def identity(domain, seed, kind):
        return f'{domain}_subset{seed}_{kind}_lr{tag}'

    def load_model(size, domain, kind):
        if kind in NEW_KINDS or kind == 'maps_r128':
            preimport(domain, kind)
        return canonical_load(size, domain, kind)

    mod.HERE = PKG
    mod.execution_guard = execution_guard
    mod.source_hashes = source_hashes
    mod.identity = identity
    mod.load_model = load_model
    return mod


def main():
    tag = _arg('--lr', pop=True)
    lr = ALL_LRS[tag]
    manifest, kind = _arg('--manifest'), _arg('--kind')
    assert kind in KINDS and kind != 'joint_auf', f'kind {kind} is not part of L1-L3'
    assert tag not in A3_LRS or kind in A3_KINDS, f'Amendment A3 extends only {A3_KINDS} to LR {tag}'
    assert _arg('--size') == '4b'
    m = read(ROOT / manifest)
    assert Path(ROOT / manifest).resolve().parent == (PKG / 'manifests').resolve(), 'manifest must be an S1 manifest'
    assert m['subset_seed'] in (SWEEP_SUBSET, FINAL_SUBSET)
    install(build_module(lr), lr, m['subset_seed']).main()


if __name__ == '__main__':
    main()
