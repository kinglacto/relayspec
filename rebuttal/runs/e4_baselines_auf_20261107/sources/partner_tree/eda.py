"""EDA (Lin et al., 2026, arXiv:2603.09527) shared/private FFN baseline,
ported onto the frozen DFlash drafter for the LoRA-fine-tuned-target
scenario -- a sibling of steering.py (SD^2) and relayspec.py (RelaySpec).

Mechanism: every drafter layer's FFN becomes shared + private,

    FFN'(x) = E_s(x) + E_p(x)

where E_s is the released DFlash SwiGLU FFN (frozen) and E_p is a new SwiGLU
expert of width 3,840 (trained). This follows EDA's released code
(cnets_eda.SPMoESparseMLP with num_shared=num_private=1, top_k=1): each router
takes a softmax over a single expert, so both routing weights are identically
1.0 and receive no gradient -- the paper's 2-way softmax gate (Eq. 4-5) is not
what the code computes. The routers are therefore omitted here; the forward is
mathematically identical to the released implementation.

Width 3,840 matches the paper's reported trainable share (127/462 MB = 27.5%)
of the 537M DFlash body: 5 layers x 3 x 2560 x 3840 = 147,456,000 params.

Init: E_p's gate/up projections use the default nn.Linear init (as in EDA's
code); its down projection starts at zero, so the drafter is exactly the
unadapted drafter at step 0 (a stated deviation from EDA's random init, same
no-op-at-init guarantee RelaySpec's identity maps and SD^2's W_s = 0 give).

Only the private experts are trained; attention, the shared FFNs, norms,
fusion (fc/hidden_norm), embeddings and the output head stay frozen. The
expert applies at every draft position in both training and inference, so no
forward-path patching beyond the MLPs is needed (unlike steering.py).
"""
from __future__ import annotations

import types

import torch
import torch.nn as nn
from torch.nn import functional as F

PRIVATE_WIDTH = 3840


class PrivateExpert(nn.Module):
    """SwiGLU expert, same structure as EDA's LlamaExpertMLP."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        with torch.no_grad():
            self.down_proj.weight.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _patched_mlp_forward(self, x):
    """Replaces the drafter layer's MLP forward: shared (original, frozen) +
    private. The original bound forward is kept in self._eda_shared_forward."""
    shared = self._eda_shared_forward(x)
    return shared + self._eda_private(x.to(self._eda_private.down_proj.weight.dtype)).to(shared.dtype)


def install_eda_experts(draft_model, hidden_size: int, intermediate_size: int = PRIVATE_WIDTH):
    """Attach one PrivateExpert per drafter layer (as draft_model.eda_experts)
    and patch each layer's MLP forward to shared + private. Call once, right
    after building the frozen draft model and before wrapping/training.
    Returns the ModuleList of private experts (the only trainables)."""
    device = next(draft_model.parameters()).device
    experts = nn.ModuleList(
        [PrivateExpert(hidden_size, intermediate_size) for _ in draft_model.layers]
    ).to(device=device, dtype=torch.float32)
    draft_model.eda_experts = experts
    for layer, expert in zip(draft_model.layers, experts):
        mlp = layer.mlp
        # object.__setattr__ keeps the expert out of mlp's own submodules, so
        # it is registered (and exported) exactly once, under eda_experts.
        object.__setattr__(mlp, "_eda_private", expert)
        object.__setattr__(mlp, "_eda_shared_forward", mlp.forward)
        mlp.forward = types.MethodType(_patched_mlp_forward, mlp)
    return experts
