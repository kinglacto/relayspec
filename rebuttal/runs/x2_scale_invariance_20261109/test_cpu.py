#!/usr/bin/env python3
"""X2 CPU checks (no GPU, no data): arm table, LR tags, run ids; power-of-two scaling is exact in bf16; the RMSNorm
lemma L(sM) = L(M) and grad L(sM) = grad L(M) / s on a toy fc -> RMSNorm -> linear model (FP64); Adam on the direct
update: training D at s*lr on sF reproduces training D at lr on F (D_s = s * D_1) with wd 0 and no clipping."""
import sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import torch
import x2_common as X


def test_arms():
    assert len(X.ARMS) == 18
    for k, a in X.ARMS.items():
        best = X.BEST['maps_full' if a['kind'] == 'maps_full' else 'fusion_delta'][a['domain']]
        want = a['scale'] * best if k.endswith('direct_scaled') else best
        assert abs(a['lr'] - want) <= 1e-15 and X.tag(a['lr']) == a['lr_tag']
        assert X.run_id(k).startswith(f"4b_{a['domain']}_subset43_{a['kind']}_lr")
    assert len({X.run_id(k) for k in X.ARMS}) == 18


def test_bf16_scaling():
    w = torch.randn(256, 512).to(torch.bfloat16)
    for s in X.SCALES.values():
        assert torch.equal((w * s) / s, w) and torch.equal((w * s).float(), w.float() * s)


def toy(M, h, y, g):
    z = h @ M.T
    z = z / torch.sqrt(z.pow(2).mean(-1, keepdim=True)) * g     # RMSNorm, eps = 0
    return ((z - y) ** 2).mean()


def test_lemma_and_adam():
    torch.manual_seed(0)
    h, y, g = torch.randn(64, 40, dtype=torch.float64), torch.randn(64, 16, dtype=torch.float64), torch.rand(16, dtype=torch.float64) + .5
    F = torch.randn(16, 40, dtype=torch.float64)
    for s in X.SCALES.values():
        M = F.clone().requires_grad_(); L1 = toy(M, h, y, g); L1.backward()
        Ms = (s * F).requires_grad_(); Ls = toy(Ms, h, y, g); Ls.backward()
        assert torch.allclose(L1, Ls, rtol=1e-12) and torch.allclose(Ms.grad, M.grad / s, rtol=1e-10, atol=1e-14)
        # maps: W enters as F W -> identical loss and gradient for any s
        W1 = torch.eye(40, dtype=torch.float64).requires_grad_(); toy(F @ W1, h, y, g).backward()
        Ws = torch.eye(40, dtype=torch.float64).requires_grad_(); toy(s * F @ Ws, h, y, g).backward()
        assert torch.allclose(W1.grad, Ws.grad, rtol=1e-10, atol=1e-14)
        # direct update, Adam (wd 0, no clipping, eps negligible): D_s(t) = s * D_1(t)
        D1 = torch.zeros_like(F, requires_grad=True); Ds = torch.zeros_like(F, requires_grad=True)
        o1 = torch.optim.Adam([D1], lr=1e-3, eps=1e-30); os_ = torch.optim.Adam([Ds], lr=s * 1e-3, eps=1e-30)
        for _ in range(50):
            for D, base, o in ((D1, F, o1), (Ds, s * F, os_)):
                o.zero_grad(); toy(base + D, h, y, g).backward(); o.step()
        assert torch.allclose(Ds.detach(), s * D1.detach(), rtol=1e-8, atol=1e-12)


if __name__ == '__main__':
    for t in (test_arms, test_bf16_scaling, test_lemma_and_adam):
        t(); print('PASS', t.__name__)
