#!/usr/bin/env python3
"""EAGLE-3 fit wrapper around the UNCHANGED paper trainer experiments/phase1_eagle_auf_20260916/train.py (custom recurrent
AUF over up to 8 draft predictions, 32 response anchors per example, 4,096 examples, one epoch = 512 updates, global batch 8
over 2 GPUs, AdamW wd 0, 5% warmup + cosine, clip 1, seed 42, TF32 off; the recipe behind Table 13).

  .venv-eagle/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 \
      rebuttal/runs/l7_eagle_lora_20261107/l7_train.py --arm {maps,lora_r128,lora_r302}[_lr<x>] --domain d
  .venv-eagle/bin/python rebuttal/runs/l7_eagle_lora_20261107/l7_train.py --arm <arm> --domain d --gate   (1 GPU, 2 updates)

train.py is read from its original path (SHA-256 pinned) and executed with __file__ = that path after exact,
single-occurrence text substitutions (the eagle_repeats_20260925/train_fit.py pattern; verify_contracts.py prints them):
  every arm (locations only)
    ;E=Path(__file__).resolve().parent                    -> ;E=L7_E                   (fit/<arm>/: runs/, gate/, validation/)
    cache=ROOT/'experiments/phase1_extensions_20260916/eagle/paired'/domain -> cache=L7_CACHE/domain   (capture/paired/)
  'maps' = the paper arm: nothing else. The compiled code IS the paper's trainer.
  'lora_rN' (drafter LoRA): the trainable part changes from the three maps to a LoRA on the EAGLE-3 midlayer, nothing else:
    draft.fc=Maps(draft.fc.weight);...                    -> draft.fc=L7_BUILD(draft,Maps);...   (LoRA injected; fc frozen)
    AdamW(draft.fc.parameters(),...)                      -> AdamW(L7_PARAMS(draft),...)
    clip_grad_norm_(draft.fc.parameters(),...)            -> clip_grad_norm_(L7_PARAMS(draft),...)
    grad=float(draft.fc.W.grad.norm())                    -> grad=L7_GRAD_NORM(draft)            (logging only)
    torch.save({'maps':...,'folded':...},dest/'mapper.pt') -> L7_SAVE(draft,dest)                 (adapter.pt)
    state['fc.weight']=draft.fc.folded()...               -> L7_MERGE(state,draft)               (7 merged midlayer weights)
    trainable_parameters=draft.fc.W.numel()               -> trainable_parameters=L7_COUNT(draft)
    seed=42,initializer='identity'                        -> seed=42,initializer=L7_INIT,arm=L7_ARM
  LoRA = the paper's body-LoRA config (assets.body_only / auf32 build): r, alpha 2r, dropout 0, bias none,
  q/k/v/o/gate/up/down (the only decoder layer of EAGLE-3), injected with peft.inject_adapter_in_model after the paper froze
  every drafter parameter; LoRA tensors cast to FP32 (= auf32 build). Merge = auf32 export formula.
  O2 learning rates only: the three float literals 1e-4 (AdamW lr, schedule peak, summary lr) become the name LR (AST
  transform; with LR = 1e-4 the tree equals the original, test_cpu.py T4).
Objective, anchors (random.Random(42+ix)), data order (random.Random(42) shuffle), batching, DDP, schedule, clipping,
precision and the export file layout are the paper's code for every arm.
"""
import ast
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l7 as C  # noqa: E402

SOURCE = C.P1A / 'train.py'
LOCATION = [
    (';E=Path(__file__).resolve().parent', ';E=L7_E'),
    ("cache=ROOT/'experiments/phase1_extensions_20260916/eagle/paired'/domain", 'cache=L7_CACHE/domain'),
]
LORA = [
    ('draft.fc=Maps(draft.fc.weight);draft.eval();draft.tree_mask=None', 'draft.fc=L7_BUILD(draft,Maps);draft.eval();draft.tree_mask=None'),
    ('opt=torch.optim.AdamW(draft.fc.parameters(),lr=1e-4,weight_decay=0,fused=True)',
     'opt=torch.optim.AdamW(L7_PARAMS(draft),lr=1e-4,weight_decay=0,fused=True)'),
    ('torch.nn.utils.clip_grad_norm_(draft.fc.parameters(),1,error_if_nonfinite=True)',
     'torch.nn.utils.clip_grad_norm_(L7_PARAMS(draft),1,error_if_nonfinite=True)'),
    ('grad=float(draft.fc.W.grad.norm())', 'grad=L7_GRAD_NORM(draft)'),
    ("torch.save({'maps':draft.fc.W.detach().cpu(),'folded':draft.fc.folded().detach().cpu()},dest/'mapper.pt')",
     'L7_SAVE(draft,dest)'),
    ("state['fc.weight']=draft.fc.folded().detach().cpu().to(torch.bfloat16).contiguous()", 'L7_MERGE(state,draft)'),
    ('trainable_parameters=draft.fc.W.numel()', 'trainable_parameters=L7_COUNT(draft)'),
    ("seed=42,initializer='identity'", 'seed=42,initializer=L7_INIT,arm=L7_ARM'),
]
LR_LITERALS = 3


def substituted_source(kind, text=None):
    text = SOURCE.read_text() if text is None else text
    for old, new in LOCATION + (LORA if kind == 'lora' else []):
        if text.count(old) != 1:
            raise RuntimeError(f'substitution target must occur exactly once: {old}')
        text = text.replace(old, new)
    return text


class _LR(ast.NodeTransformer):
    def __init__(self):
        self.lines = []

    def visit_Constant(self, node):
        if type(node.value) is float and node.value == 1e-4:
            self.lines.append(node.lineno)
            return ast.copy_location(ast.Name(id='LR', ctx=ast.Load()), node)
        return node


def compiled(kind, lr):
    """Code object: substituted source, plus the LR literal transform when lr != the paper's 1e-4."""
    text = substituted_source(kind)
    if lr == C.PAPER_LR:
        return compile(text, str(SOURCE), 'exec')
    t = _LR(); tree = ast.fix_missing_locations(t.visit(ast.parse(text)))
    assert len(t.lines) == LR_LITERALS, t.lines
    return compile(tree, str(SOURCE), 'exec')


def lora_helpers(aid):
    a = C.ARMS[C.base_arm(aid)]
    rank = a['rank']

    def L7_PARAMS(draft):
        return [p for p in draft.parameters() if p.requires_grad]

    def L7_BUILD(draft, Maps):   # Maps (the paper's map class) is left unused
        from peft import LoraConfig, inject_adapter_in_model
        inject_adapter_in_model(LoraConfig(**C.lora_config(rank)), draft)
        for p in draft.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        names = [n for n, p in draft.named_parameters() if p.requires_grad]
        assert names and all('.lora_' in n and n.startswith('midlayer.') for n in names), names[:4]
        assert sum(p.numel() for p in L7_PARAMS(draft)) == a['params'], sum(p.numel() for p in L7_PARAMS(draft))
        assert not draft.fc.weight.requires_grad
        return draft.fc

    def L7_GRAD_NORM(draft):
        import torch
        return float(torch.norm(torch.stack([p.grad.detach().float().norm() for p in L7_PARAMS(draft)])))

    def L7_SAVE(draft, dest):
        import torch
        torch.save({'lora': {n: p.detach().cpu() for n, p in draft.named_parameters() if p.requires_grad},
                    'config': C.lora_config(rank)}, dest / 'adapter.pt')

    def L7_MERGE(state, draft):
        import torch
        from peft.tuners.lora.layer import LoraLayer
        merged = {}
        for name, mod in draft.named_modules():
            if isinstance(mod, LoraLayer):
                key = name + '.weight'
                assert key in state and tuple(state[key].shape) == tuple(mod.base_layer.weight.shape), key
                merged[key] = (mod.base_layer.weight.float() + mod.get_delta_weight('default').float()).detach().to(
                    dtype=torch.bfloat16, device='cpu').contiguous()
        assert len(merged) == len(C.LORA_TARGETS), sorted(merged)
        state.update(merged)

    def L7_COUNT(draft):
        return sum(p.numel() for p in L7_PARAMS(draft))

    return dict(L7_BUILD=L7_BUILD, L7_PARAMS=L7_PARAMS, L7_GRAD_NORM=L7_GRAD_NORM, L7_SAVE=L7_SAVE, L7_MERGE=L7_MERGE,
                L7_COUNT=L7_COUNT, L7_ARM=aid,
                L7_INIT=f'peft LoRA default init (A kaiming-uniform, B zero), r {rank}, alpha {2 * rank}, FP32; frozen released fc')


def main():
    argv = sys.argv[1:]
    aid, d = argv[argv.index('--arm') + 1], argv[argv.index('--domain') + 1]
    gate = '--gate' in argv
    base = C.base_arm(aid)
    assert base in C.ARMS and d in C.DOMAINS, (aid, d)
    lr = C.lr_of(aid)
    flags = C.domain_flags(d) + ((C.ARMS[base]['flag'],) if C.ARMS[base]['flag'] else ()) + (
        ('o2_l1_lr_authorized',) if lr != C.PAPER_LR else ())
    C.guard('fit_preflight_authorized' if gate else 'fit_authorized', flags)
    C.verify_pins('train')
    if not gate:
        C.require_release(f'fit_{aid}_{d}_release.json', C.fit_contract(aid, d, C.capture_contract(d)))
    kind = C.ARMS[base]['kind']
    g = {'__name__': '__main__', '__file__': str(SOURCE), 'L7_E': C.fit_dir(aid), 'L7_CACHE': PKG / 'capture/paired', 'LR': lr}
    if kind == 'lora':
        g.update(lora_helpers(aid))
    C.provenance(f"fit{'_gate' if gate else ''}_{aid}_{d}", extra=dict(kind=kind, lr=lr, location=LOCATION,
                 lora=LORA if kind == 'lora' else [], source=str(SOURCE)))
    sys.argv = [str(SOURCE), '--domain', d] + (['--gate'] if gate else [])
    exec(compiled(kind, lr), g)


if __name__ == '__main__':
    main()
