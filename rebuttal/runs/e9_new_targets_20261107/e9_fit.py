#!/usr/bin/env python3
"""E9/L8 fit wrapper around the UNCHANGED E2 placement trainer experiments/paper_expansion_20260919/fit_lora.py.

Launch exactly like the paper (torchrun, 2 GPUs):
  python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/e9_new_targets_20261107/e9_fit.py \
      --manifest rebuttal/runs/e9_new_targets_20261107/s1/bind_root/manifests/4b_nacha_subset43.json --size 4b --kind maps_full [--preflight]
Identity check (job fitpf_identity_math_<kind>): the same wrapper on L1's audited math manifest, preflight only:
  ... e9_fit.py --identity-l1 --manifest rebuttal/runs/l1_lora_sweep_20261107/manifests/4b_math_subset43.json --size 4b --kind maps_full --preflight

Recipe = the paper's code, unchanged: LR 1e-4 (the paper's literal; NOT parameterized here), AUF loss, 32 anchors, 512
updates, global batch 8 (2 GPUs x microbatch 2 x accumulation 2), AdamW wd 0, 5% warmup + cosine, clip 1, seed 42,
final checkpoint, paper export(). fit_lora.py is compiled from its original path with __file__ = that path:
  * paper kinds (maps_full, body_r128, fusion_delta): the source text is compiled UNCHANGED;
  * optional joint kind mapsfull_body_r128 (O2): L1's single AST change (the literal --kind choices list -> KINDS).
Rebound module-level names (the e2a/L1 pattern): HERE -> this package; execution_guard -> this package's policy;
source_hashes -> canonical hashes + e9/e9_fit.py, e9/pinned.py, e9/common_e9.py; load_model -> the ORIGINAL
load_model after a pre-import of the same historical model module (dflash_auf32_20260912) with the same environment.
Why the pre-import: the historical dflash_auf32_20260912/common.py asserts DOMAIN in ["math","kicad","nanocoder"] at
import time, and fit_lora.load_model sets SD_DOMAIN to the manifest's domain. DOMAIN is read only by MapProjection
for rank > 0 (maps_r128, not an E9 arm); maps_full (rank 0), body_r128 and fusion_delta never read it. The wrapper
therefore executes that common.py with ONE AST change - the domain list literal becomes the name DOMAINS (= the three
paper domains + nacha, medical) - registers it as sys.modules['common'] and imports model.py; the original load_model
then finds the module already imported (exactly L1's pre-import mechanism). test_cpu.py proves that substituting the
list back gives an AST identical to the original file, and the identity jobs run this same code path on math.
"""
import ast
import os
import sys
import types
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_e9 import (ROOT, X, DOMAINS, PRIMARY_KINDS, OPTIONAL_KINDS, JOINT, SUBSETS, read, sha)  # noqa: E402
import common_e9  # noqa: E402
import pinned  # noqa: E402

FIT_LORA = X / 'fit_lora.py'
HIST = ROOT / 'experiments/dflash_auf32_20260912'
PAPER_KINDS = ['maps_full', 'fusion_delta', 'body_r128', 'joint_auf', 'maps_r128']
PAPER_DOMAINS = ['math', 'kicad', 'nanocoder']
E9_KINDS = PRIMARY_KINDS + OPTIONAL_KINDS
L1_MANIFEST = 'rebuttal/runs/l1_lora_sweep_20261107/manifests/4b_math_subset43.json'
KINDS_LINE = 79


class _Kinds(ast.NodeTransformer):
    def __init__(self):
        self.lines = []

    def visit_keyword(self, node):
        self.generic_visit(node)
        v = node.value
        if node.arg == 'choices' and isinstance(v, ast.List) and [getattr(e, 'value', None) for e in v.elts] == PAPER_KINDS:
            self.lines.append(v.lineno)
            node.value = ast.copy_location(ast.Name(id='KINDS', ctx=ast.Load()), v)
        return node


class _Domains(ast.NodeTransformer):
    def __init__(self):
        self.lines = []

    def visit_Compare(self, node):
        self.generic_visit(node)
        if (isinstance(node.left, ast.Name) and node.left.id == 'DOMAIN' and len(node.comparators) == 1
                and isinstance(node.comparators[0], ast.List)
                and [getattr(e, 'value', None) for e in node.comparators[0].elts] == PAPER_DOMAINS):
            self.lines.append(node.lineno)
            node.comparators[0] = ast.copy_location(ast.Name(id='DOMAINS', ctx=ast.Load()), node.comparators[0])
        return node


def fit_tree(joint, source=None):
    """(original AST, compiled AST): unchanged unless the joint kind is requested (one node: --kind choices -> KINDS)."""
    source = FIT_LORA.read_text() if source is None else source
    original = ast.parse(source)
    if not joint:
        return original, ast.parse(source)
    t = _Kinds()
    new = ast.fix_missing_locations(t.visit(ast.parse(source)))
    assert t.lines == [KINDS_LINE], f'unexpected --kind choices at {t.lines}'
    return original, new


def common_tree(source=None):
    """(original AST, transformed AST) of dflash_auf32_20260912/common.py: one node (domain list -> DOMAINS)."""
    source = (HIST / 'common.py').read_text() if source is None else source
    t = _Domains()
    new = ast.fix_missing_locations(t.visit(ast.parse(source)))
    assert t.lines == [13], f'unexpected DOMAIN assertion lines {t.lines}'
    return ast.parse(source), new


def build_joint(model, original_build):
    """L3 placement (copied from L1 l1_fit.build_joint): unchanged build('body_r128') followed by the unchanged
    maps_full projection. PEFT's injection freezes every non-adapter parameter, so the identity maps come after it."""
    wrapper, cfg = original_build('body_r128')
    draft = wrapper.draft_model
    draft.fc = model.MapProjection(draft.fc.weight, 0, False)
    assert all(p.requires_grad for p in draft.fc.parameters())
    return wrapper, cfg


def preimport(domain, kind):
    """Import the historical model module as fit_lora.load_model would (same env, same path), with the domain list
    of its common.py extended to the E9 domains (the only change; see module docstring)."""
    os.environ.update(SD_DOMAIN=domain, SD_OBJECTIVE='auf', SD_ANCHORS='32')   # identical to load_model
    del sys.modules['common']                                                  # the paper_expansion common, as load_model does
    _, tree = common_tree()
    hc = types.ModuleType('common')
    hc.__file__ = str(HIST / 'common.py')
    hc.DOMAINS = PAPER_DOMAINS + DOMAINS
    exec(compile(tree, str(HIST / 'common.py'), 'exec'), hc.__dict__)
    sys.modules['common'] = hc
    sys.path.insert(0, str(HIST))
    import model
    assert Path(model.__file__).resolve() == (HIST / 'model.py').resolve(), model.__file__
    assert model.DOMAIN == domain and model.R == HIST
    if kind == JOINT:
        original = model.build
        model.build = lambda k: build_joint(model, original) if k == JOINT else original(k)
    return model


def build_module(kind):
    pinned.verify('fit')
    _, tree = fit_tree(kind == JOINT)
    mod = types.ModuleType('fit_lora')
    mod.__file__ = str(FIT_LORA)
    mod.KINDS = PAPER_KINDS + [JOINT]
    sys.path.insert(0, str(X))   # 'import common' -> paper_expansion common (as when the paper ran fit_lora.py)
    exec(compile(tree, str(FIT_LORA), 'exec'), mod.__dict__)
    sys.modules['fit_lora'] = mod
    return mod


def install(mod, kind):
    canonical_hashes = mod.source_hashes
    canonical_load = mod.load_model

    def execution_guard(preflight=False):
        if preflight:
            common_e9.guard('fit_preflight_authorized')
        else:
            common_e9.guard('fit_authorized')
            if kind in OPTIONAL_KINDS:
                common_e9.guard('optional_arms_authorized')

    def source_hashes():
        extra = {'e9/e9_fit.py': sha(__file__), 'e9/pinned.py': sha(PKG / 'pinned.py'), 'e9/common_e9.py': sha(PKG / 'common_e9.py')}
        return dict(canonical_hashes(), **extra)

    def load_model(size, domain, kind_):
        preimport(domain, kind_)
        return canonical_load(size, domain, kind_)

    mod.HERE = PKG
    mod.execution_guard = execution_guard
    mod.source_hashes = source_hashes
    mod.load_model = load_model
    return mod


def _arg(flag):
    return sys.argv[sys.argv.index(flag) + 1]


def main():
    identity = '--identity-l1' in sys.argv
    if identity:
        sys.argv.remove('--identity-l1')
    manifest, kind = _arg('--manifest'), _arg('--kind')
    assert _arg('--size') == '4b' and kind in E9_KINDS, kind
    m = read(ROOT / manifest)
    if identity:
        assert manifest == L1_MANIFEST and '--preflight' in sys.argv and kind in PRIMARY_KINDS and m['domain'] == 'math'
    else:
        assert Path(ROOT / manifest).resolve().parent == (PKG / 's1/bind_root/manifests').resolve(), 'manifest must be an E9 S1 manifest'
        assert m['domain'] in DOMAINS and m['subset_seed'] in SUBSETS
    install(build_module(kind), kind).main()


if __name__ == '__main__':
    main()
