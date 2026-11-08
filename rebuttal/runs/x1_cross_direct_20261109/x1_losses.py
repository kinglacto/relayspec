"""X1 direct-update loss: Eq. 5 written in the coordinates of a directly trained fusion projection G (README §3).

The paper's Reconstruction (experiments/dflash_phase2_20260913/interfaces.py) supervises the maps W_i:
    layer_i   = relmse(W_i h_i, h°_i)                     (per stream, source-feature space)
    context   = relmse(N(sum_i F_i W_i h_i), N(sum_i F_i h°_i))
For a direct projection G = [G_1 .. G_5] (G_i in R^{d_s x d_t}) there is no source-space output per stream, so the
per-stream term is written in the drafter's space, where each stream's contribution is defined:
    layer_i   = relmse(G_i h_i, F_i h°_i)
    context   = relmse(N(sum_i G_i h_i), N(sum_i F_i h°_i))   (identical to the paper's context term when G = F W)
Reduction, masking, RMSNorm (gain, eps) and relmse are the paper's own (imported unchanged).
"""
import torch
from torch import nn


class DirectReconstruction(nn.Module):
    def __init__(self, interface, gain, eps):
        super().__init__()
        assert interface.kind == 'fusion', 'X1 direct loss expects Interface(kind="fusion")'
        self.interface = interface
        self.register_buffer('gain', gain.detach().float())
        self.eps = eps

    def norm(self, x):  # = interfaces.Reconstruction.norm
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.gain

    def contributions(self, x, y):
        import interfaces
        i = self.interface
        ds, dt = i.ds, i.dt
        G = i.G.view(ds, 5, dt).permute(1, 0, 2)            # (5, ds, dt), stream-major columns as in initial_fused()
        Fz = i.fusion.view(ds, 5, ds).permute(1, 0, 2)      # (5, ds, ds)
        c = torch.einsum('...id,iod->...io', x.reshape(*x.shape[:-1], 5, dt).float(), G)
        t = torch.einsum('...id,iod->...io', y.reshape(*y.shape[:-1], 5, ds).float(), Fz)
        return c, t, interfaces.relative_mse

    def terms(self, x, y):
        c, t, relative_mse = self.contributions(x, y)
        layer = relative_mse(c, t).mean(-1)
        context = relative_mse(self.norm(c.sum(-2)), self.norm(t.sum(-2)))
        return layer, context

    def forward(self, x, y, mask):
        layer, context = self.terms(x, y)
        return (((layer + context) * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()   # = paper reduction
