#!/usr/bin/env python3
"""Reference AUF loss and the G1 equivalence check for the loss the E4 arms will train with. CPU only.

The paper's AUF (experiments/dflash_auf32_20260912/objectives.py, `_dflash_objective_chunk_terms`, pinned sha256 0e148eeb...):
    neg_log_q = CE(logits, target_ids) per position
    support   = cumprod over the block of [all earlier positions argmax-correct or invalid]   (detached; keeps the first failure)
    loss      = sum(neg_log_q * weight_mask * support) / sum(weight_mask * support)
`auf_terms` below is that formula as a pure function. `paper_terms` calls the paper's own function (stub `self`, SpecForge
types) so test_cpu.py proves auf_terms == paper code. At G1 the operator writes binding/auf_adapter.py exposing
    loss(logits[B, N, S, V] float32, target_ids[B, N, S] int64, weight_mask[B, N, S] float32) -> scalar tensor
that calls the partner's AUF implementation exactly as the partner trainer calls it, and runs
    python3 auf_reference.py --adapter binding/auf_adapter.py [--partner-root <local copy>]
which compares loss values and logits-gradients with the paper AUF on random blocks (incl. masked and all-correct rows).
"""
import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAPER_OBJECTIVES = ROOT / 'experiments/dflash_auf32_20260912/objectives.py'
PAPER_OBJECTIVES_SHA = '0e148eebd4b71a0c09aa0d5d9684027c1a5fc41a5fa6e5cc3a4986021d6acde6'
SPECFORGE = ROOT / 'experiments/dflash_lora_objective_20260907/upstream/SpecForge'


def auf_terms(logits, target_ids, weight_mask):
    import torch
    from torch.nn import functional as F
    neg_log_q = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1),
                                reduction='none').reshape_as(target_ids)
    with torch.no_grad():
        valid = weight_mask > 0
        correct = (logits.argmax(-1) == target_ids) | ~valid
        before = torch.cat([torch.ones_like(correct[..., :1]), correct[..., :-1]], dim=-1)
        support = before.to(torch.int64).cumprod(-1).to(weight_mask.dtype)
    w = weight_mask * support
    return (neg_log_q * w).sum(), w.sum()


def auf_loss(logits, target_ids, weight_mask):
    num, den = auf_terms(logits, target_ids, weight_mask)
    return num / den.clamp_min(1)


def paper_terms(hidden_logits, target_ids, weight_mask):
    """Call the paper's `_dflash_objective_chunk_terms` itself: identity lm_head so that `hidden` are the logits."""
    import hashlib
    import torch
    assert hashlib.sha256(PAPER_OBJECTIVES.read_bytes()).hexdigest() == PAPER_OBJECTIVES_SHA
    sys.path.insert(0, str(SPECFORGE))
    from specforge.algorithms.common.dflash_family_model import DFlashObjectiveTerms, SelectorTerms
    spec = importlib.util.spec_from_file_location('paper_objectives_e4', PAPER_OBJECTIVES)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.DFlashObjectiveTerms, mod.SelectorTerms = DFlashObjectiveTerms, SelectorTerms     # what configure(model, 'auf') sets
    stub = types.SimpleNamespace(lm_head=torch.nn.Identity(), draft_model=types.SimpleNamespace(),
                                 lk_loss_type='ce', _selector_objective_enabled=False)
    t = mod._dflash_objective_chunk_terms(stub, hidden_logits, target_ids, weight_mask, target_ids)
    return t.ce_loss_num, t.loss_den


def random_blocks(seed, B=2, N=4, S=16, V=64, sharp=True):
    """Random blocks where a share of the labels equals the argmax, so that support spans several positions."""
    import torch
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, N, S, V, generator=g)
    target = torch.randint(0, V, (B, N, S), generator=g)
    if sharp:   # make the first k positions of each block correct, k random, so the strict-prefix support is non-trivial
        k = torch.randint(0, S + 1, (B, N), generator=g)
        for b in range(B):
            for n in range(N):
                for s in range(int(k[b, n])):
                    logits[b, n, s, target[b, n, s]] += 20.0
    mask = (torch.rand(B, N, S, generator=g) > 0.15).float()
    mask[..., 0] = 0.0                                      # DFlash: no loss on the anchor position
    mask[0, 0] = 0.0                                        # one fully padded block
    return logits, target, mask


def compare(loss_fn, trials=24, atol=1e-5, rtol=1e-5):
    """loss_fn(logits, target, mask) -> scalar. Compares value and d loss / d logits with the paper AUF."""
    import torch
    worst = dict(value=0.0, grad=0.0)
    for t in range(trials):
        logits, target, mask = random_blocks(1000 + t, sharp=(t % 3 != 0))
        a = logits.clone().requires_grad_(True); b = logits.clone().requires_grad_(True)
        ref = auf_loss(a, target, mask); got = loss_fn(b, target, mask)
        ref.backward(); got.backward()
        dv = abs(ref.detach().item() - got.detach().item()); dg = float((a.grad - b.grad).abs().max())
        worst['value'] = max(worst['value'], dv); worst['grad'] = max(worst['grad'], dg)
        if not (torch.allclose(ref, got, atol=atol, rtol=rtol) and torch.allclose(a.grad, b.grad, atol=atol, rtol=rtol)):
            return dict(passed=False, trial=t, ref=ref.detach().item(), got=got.detach().item(), **worst)
    return dict(passed=True, trials=trials, **worst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', help='binding/auf_adapter.py exposing loss(logits, target_ids, weight_mask)')
    ap.add_argument('--partner-root', help='local copy of the partner tree (put on sys.path for the adapter)')
    ap.add_argument('--out', default=str(HERE / 'validation/auf_equivalence.json'))
    a = ap.parse_args()
    import torch  # noqa: F401
    # 1) the reference formula equals the paper's code
    for t in range(8):
        logits, target, mask = random_blocks(t)
        n1, d1 = auf_terms(logits, target, mask); n2, d2 = paper_terms(logits, target, mask)
        assert torch.allclose(n1, n2) and torch.equal(d1, d2), (t, n1, n2, d1, d2)
    print('reference AUF == paper objectives.py (8 random batches)')
    if not a.adapter:
        return
    if a.partner_root:
        sys.path.insert(0, a.partner_root)
    spec = importlib.util.spec_from_file_location('e4_auf_adapter', a.adapter)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    res = compare(mod.loss)
    import hashlib
    res.update(adapter=str(a.adapter), adapter_sha256=hashlib.sha256(Path(a.adapter).read_bytes()).hexdigest())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1))
    print('AUF_EQUIVALENT' if res['passed'] else 'AUF_NOT_EQUIVALENT')
    sys.exit(0 if res['passed'] else 1)


if __name__ == '__main__':
    main()
