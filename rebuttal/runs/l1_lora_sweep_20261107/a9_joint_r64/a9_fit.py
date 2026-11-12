#!/usr/bin/env python3
"""A9 fit wrapper (README Amendment A9): maps + drafter-body LoRA r64 trained jointly, one AdamW group per parameter set.

  python -m torch.distributed.run --standalone --nproc_per_node=2 <a9j>/a9_fit.py --variant {split,shared} \
      --manifest rebuttal/runs/l1_lora_sweep_20261107/manifests/4b_<d>_subset<s>.json --size 4b [--preflight]

Compiles the UNCHANGED experiments/paper_expansion_20260919/fit_lora.py with L1's AST transformation
(l1_fit.transformed_tree, imported from the node L1 package, not edited) and three A9 substitutions, each asserted to
occur exactly once:
  (a) AdamW(parameters, lr=LR, ...)   -> AdamW(GROUPS(raw, parameters), lr=LR, ...)   (two groups, own peak LR each)
  (b) schedule  lr = LR * min(...)... -> lr = SCHED_PEAK * min(...)...  with SCHED_PEAK = 1 (lr = schedule multiplier)
  (c) g['lr'] = lr                    -> g['lr'] = g['peak'] * lr
and the contract / summary `lr` (lines 103, 203) -> LR_RECORD = {'maps': .., 'lora': ..}.
Module-level rebinds as in l1_fit.install (HERE -> A9 node package, execution_guard -> A9 policy, source_hashes ->
L1's + a9 files, identity -> A9 run id, load_model -> L3 wrapper with rank 64). Loss, data, batching, anchors, seeds,
clipping (total norm over both groups), DDP, checkpointing and export() are the paper's code.
"""
import ast
import json
import sys
import types
from pathlib import Path

A9 = Path(__file__).resolve().parent
sys.path.insert(0, str(A9))
import common_a9 as C  # noqa: E402

sys.path.insert(0, str(C.L1_NODE))
import l1_fit  # noqa: E402
import pinned  # noqa: E402
from common_l1 import sha  # noqa: E402

LR_LINES = {103: 'LR_RECORD', 119: 'LR', 162: 'SCHED_PEAK', 203: 'LR_RECORD'}


class _Split(ast.NodeTransformer):
    def __init__(self):
        self.names, self.adamw, self.assign = [], 0, 0

    def visit_Name(self, node):
        if node.id == 'LR' and isinstance(node.ctx, ast.Load):
            new = LR_LINES[node.lineno]
            self.names.append((node.lineno, new))
            return ast.copy_location(ast.Name(id=new, ctx=ast.Load()), node)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == 'AdamW':
            assert isinstance(node.args[0], ast.Name) and node.args[0].id == 'parameters'
            node.args[0] = ast.copy_location(ast.Call(func=ast.Name(id='GROUPS', ctx=ast.Load()),
                                                      args=[ast.Name(id='raw', ctx=ast.Load()), node.args[0]],
                                                      keywords=[]), node.args[0])
            self.adamw += 1
        return node

    def visit_Assign(self, node):
        self.generic_visit(node)
        t = node.targets[0] if len(node.targets) == 1 else None
        if (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == 'g'
                and isinstance(t.slice, ast.Constant) and t.slice.value == 'lr'
                and isinstance(node.value, ast.Name) and node.value.id == 'lr'):
            peak = ast.Subscript(value=ast.Name(id='g', ctx=ast.Load()), slice=ast.Constant('peak'), ctx=ast.Load())
            node.value = ast.copy_location(ast.BinOp(left=peak, op=ast.Mult(), right=ast.Name(id='lr', ctx=ast.Load())), node.value)
            self.assign += 1
        return node


def split_tree(source=None):
    _, tree = l1_fit.transformed_tree(source)
    t = _Split()
    tree = ast.fix_missing_locations(t.visit(tree))
    assert sorted(t.names) == sorted(LR_LINES.items()), t.names
    assert t.adamw == 1 and t.assign == 1, (t.adamw, t.assign)
    return tree


RECORD = {}


def make_groups(lr_record, out_dir_fn=None):
    def GROUPS(raw, parameters):
        draft = raw.draft_model
        maps = list(draft.fc.parameters())
        ids = {id(p) for p in maps}
        names = {id(p): n for n, p in raw.named_parameters()}
        pids = [id(p) for p in parameters]
        assert len(set(pids)) == len(pids) and ids <= set(pids), 'maps parameters must be trainable'
        lora = [p for p in parameters if id(p) not in ids]
        assert all('lora_' in names[id(p)] for p in lora), 'non-LoRA trainable parameter outside fc'
        assert all(names[id(p)].startswith('draft_model.fc.A.') for p in maps)
        n_maps, n_lora = sum(p.numel() for p in maps), sum(p.numel() for p in lora)
        assert (n_maps, n_lora) == (C.MAPS_PARAMS, C.LORA_PARAMS), (n_maps, n_lora)
        assert len(maps) + len(lora) == len(parameters)
        RECORD.update(groups=[dict(name='maps', peak=lr_record['maps'], tensors=len(maps), parameters=n_maps),
                              dict(name='lora', peak=lr_record['lora'], tensors=len(lora), parameters=n_lora)])
        return [dict(params=maps, lr=lr_record['maps'], peak=lr_record['maps']),
                dict(params=lora, lr=lr_record['lora'], peak=lr_record['lora'])]
    return GROUPS


def build_joint64(model, original_build):
    """L3 placement with rank 64: unchanged build('body_r64'), then the unchanged maps_full projection on draft.fc."""
    wrapper, cfg = original_build(C.BODY)
    draft = wrapper.draft_model
    draft.fc = model.MapProjection(draft.fc.weight, 0, False)
    assert all(p.requires_grad for p in draft.fc.parameters())
    return wrapper, cfg


def build_module(domain, variant):
    pinned.verify('fit')
    tree = split_tree()
    mod = types.ModuleType('fit_lora')
    mod.__file__ = str(l1_fit.FIT_LORA)
    rec = C.lrs(domain, variant)
    mod.LR, mod.LR_RECORD, mod.SCHED_PEAK = rec['lora'], dict(rec), 1
    mod.KINDS = list(l1_fit.KINDS) + [C.KIND]
    mod.GROUPS = make_groups(rec)
    sys.path.insert(0, str(l1_fit.X))
    exec(compile(tree, str(l1_fit.FIT_LORA), 'exec'), mod.__dict__)
    sys.modules['fit_lora'] = mod
    return mod, rec


def install(mod, domain, variant, preflight_flag):
    l1_fit.install(mod, C.BODY_LR[domain], 43)      # canonical rebinds (source_hashes with L1 files + PCA)
    l1_hashes = mod.source_hashes
    paper_load = mod.load_model

    def execution_guard(preflight=False):
        assert preflight == preflight_flag
        C.guard('preflight_authorized' if preflight else ('fit_authorized' if variant == 'split' else 'control_fit_authorized'))

    def source_hashes():
        return dict(l1_hashes(), **{'a9/a9_fit.py': sha(__file__), 'a9/common_a9.py': sha(A9 / 'common_a9.py')})

    def identity(d, seed, kind):
        assert kind == C.KIND
        return f'{d}_subset{seed}_{kind}_{variant}'

    def load_model(size, d, kind):
        assert kind == C.KIND and d == domain
        model = l1_fit.preimport(d, C.BODY)            # same env/import as fit_lora.load_model; appends body_r64 to VARIANTS
        original = model.build
        model.build = lambda k: build_joint64(model, original) if k == C.KIND else original(k)
        return paper_load(size, d, kind)               # l1_fit's load_model -> canonical load_model (imports the patched module)

    digest0 = mod.digest

    def capture_digest(value):
        if isinstance(value, dict) and 'anchors' in value and 'implementation' in value:
            RECORD['contract'] = json.loads(json.dumps(value))
        return digest0(value)

    mod.HERE = C.NODE_PKG
    mod.execution_guard = execution_guard
    mod.source_hashes = source_hashes
    mod.identity = identity
    mod.load_model = load_model
    mod.digest = capture_digest
    return mod


def main():
    i = sys.argv.index('--variant'); variant = sys.argv[i + 1]; del sys.argv[i:i + 2]
    assert variant in C.VARIANTS
    assert '--kind' not in sys.argv
    sys.argv += ['--kind', C.KIND]
    manifest = sys.argv[sys.argv.index('--manifest') + 1]
    assert sys.argv[sys.argv.index('--size') + 1] == '4b'
    mpath = (C.NODE_ROOT / manifest).resolve()
    assert mpath.parent == (C.L1_NODE / 'manifests').resolve(), 'manifest must be an L1 S1 manifest'
    m = C.read(mpath)
    domain, subset = m['domain'], m['subset_seed']
    assert domain in C.DOMAINS and subset in C.SUBSETS
    preflight = '--preflight' in sys.argv
    if variant == 'shared':
        assert C.MAPS_LR[domain] != C.BODY_LR[domain], 'shared == split on this target; the control is the primary fit'
    mod, rec = build_module(domain, variant)
    install(mod, domain, variant, preflight)
    import os
    mod.main()
    if int(os.environ.get('RANK', '0')) == 0:
        rid = C.run_id(domain, subset, variant)
        out = C.NODE_PKG / ('preflight' if preflight else 'fits') / rid
        if 'contract' in RECORD and out.exists():
            RECORD.update(run=rid, variant=variant, lr_record=rec, contract_key=C.digest(RECORD['contract']),
                          slurm_job=os.environ.get('SLURM_JOB_ID'))
            f = out / 'a9_record.json'
            if not f.exists():
                C.write_new(f, RECORD)
        print('A9_FIT_DONE', rid, json.dumps(RECORD.get('groups')), flush=True)


if __name__ == '__main__':
    main()
