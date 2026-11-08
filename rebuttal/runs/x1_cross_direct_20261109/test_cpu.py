#!/usr/bin/env python3
"""X1 CPU tests (local). 1) G0 = F[I|0] = [F_i | 0] per stream with the paper identity_maps; 2) the direct loss's context
term equals the paper Reconstruction's context term exactly when G = F W; 3) at G = F W the direct per-stream term
equals relmse(F_i W_i h_i, F_i h°_i) and both losses are finite with gradients; 4) arms/contracts/policy sanity."""
import sys
from pathlib import Path
import torch
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x1_common as X  # noqa: E402
sys.path.insert(0, str(X.ROOT / 'experiments/dflash_phase2_20260913'))
import interfaces  # noqa: E402
import x1_losses  # noqa: E402
ok = True
def check(name, cond, info=''):
    global ok
    ok &= bool(cond); print('PASS' if cond else 'FAIL', name, info)
torch.manual_seed(0)
ds, dt = 8, 12
fusion = torch.randn(ds, 5 * ds)
ident = X.identity_initializer()
orig = interfaces.initial_maps
interfaces.initial_maps = ident
g = interfaces.Interface(fusion, dt, 'fusion')
m = interfaces.Interface(fusion, dt, 'fivew')
interfaces.initial_maps = orig
Gb = g.G.detach().view(ds, 5, dt)
check('1 G0 = [F_i | 0] per stream', all(torch.equal(Gb[:, i, :ds], fusion[:, i*ds:(i+1)*ds]) and torch.count_nonzero(Gb[:, i, ds:]) == 0 for i in range(5)))
check('1b maps start at W = [I | 0] and fold to the same G0', torch.equal(m.folded(), g.folded()))
W = torch.randn(5, ds, dt) * 0.3
m.W.data.copy_(W)
g.G.data.copy_(m.folded().detach())
gain, eps = torch.rand(ds) + 0.5, 1e-6
rec = interfaces.Reconstruction(m, gain, eps)
drc = x1_losses.DirectReconstruction(g, gain, eps)
x, y, mask = torch.randn(2, 7, 5 * dt), torch.randn(2, 7, 5 * ds), torch.ones(2, 7)
z = m.map_features(x)
ctx_ref = interfaces.relative_mse(rec.norm(torch.nn.functional.linear(z, m.fusion)), rec.norm(torch.nn.functional.linear(y, m.fusion)))
layer_d, ctx_d = drc.terms(x, y)
check('2 context term identical at G = F W', torch.allclose(ctx_ref, ctx_d, rtol=1e-5, atol=1e-6), float((ctx_ref - ctx_d).abs().max().detach()))
c = torch.stack([(fusion[:, i*ds:(i+1)*ds] @ W[i] @ x.view(2, 7, 5, dt)[..., i, :].unsqueeze(-1)).squeeze(-1) for i in range(5)], -2)
t = torch.stack([(fusion[:, i*ds:(i+1)*ds] @ y.view(2, 7, 5, ds)[..., i, :].unsqueeze(-1)).squeeze(-1) for i in range(5)], -2)
check('3 per-stream term = relmse(F_i W_i h_i, F_i h°_i)', torch.allclose(interfaces.relative_mse(c, t).mean(-1), layer_d, rtol=1e-4, atol=1e-6))
loss = drc(x, y, mask); loss.backward()
check('3b direct loss finite with gradient on G', torch.isfinite(loss) and g.G.grad is not None and torch.isfinite(g.G.grad).all())
check('4 eight arms, two families', len(X.ARMS) == 8 and all(len(v) == 4 for v in X.FAMILIES.values()))
check('4b policy flags all false', not any(X.policy().values()) if all(isinstance(v, bool) for v in X.policy().values()) else False)
check('4c identity pin', X.sha(X.ROOT / X.IDENTITY_REL) == X.PINS[X.IDENTITY_REL])
print('ALL PASSED' if ok else 'FAILURES')
sys.exit(0 if ok else 1)
