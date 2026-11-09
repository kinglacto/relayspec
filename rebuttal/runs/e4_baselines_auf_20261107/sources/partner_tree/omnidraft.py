"""OmniDraft (Ramakrishnan et al., NeurIPS 2025) online-distillation baseline,
ported onto the frozen DFlash drafter for the LoRA-fine-tuned-target scenario
-- a sibling of steering.py (SD^2), eda.py (EDA) and relayspec.py (RelaySpec).

Published recipe (OmniDraft Sec. 3.2, App. A.2 / B.5): drafter LoRA, rank 32,
distilled with reverse KL, KL(q_drafter || p_target), constant LR, one online
pass. Here: rank 32, alpha 32 (scale 1) on every drafter attention projection
(q/k/v/o) and MLP projection (gate/up/down) in all 5 layers; A Kaiming-uniform,
B zero, so the drafter is exactly the unadapted drafter at step 0. Everything
else (base weights, norms, fusion fc/hidden_norm, embeddings, head) is frozen.
The n-gram cache is not needed (same tokenizer), and adaptive drafting does
not apply (DFlash proposes the whole block in one pass).

Note: DFlash's k_proj/v_proj also project the fused target context, so the
LoRA adapts how the drafter reads target features as well as draft tokens.
For evaluation, merge_lora() folds B@A into the base weights (one drafter per
target, no extra inference cost).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

LORA_RANK = 32
LORA_ALPHA = 32
TARGET_MODULES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


class LoRALinear(nn.Module):
    """y = base(x) + (alpha/r) * B(A(x)); base frozen, A/B trainable (FP32)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: int):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        delta = (x.to(self.lora_A.dtype) @ self.lora_A.t()) @ self.lora_B.t()
        return out + (self.scale * delta).to(out.dtype)


def _get_parent(root, dotted):
    *path, leaf = dotted.split(".")
    for p in path:
        root = getattr(root, p)
    return root, leaf


def install_omnidraft_lora(draft_model, rank: int = LORA_RANK, alpha: int = LORA_ALPHA):
    """Wrap every target projection of every drafter layer in LoRALinear.
    Returns a ModuleList holding exactly the trainable LoRA factors
    (registered once, under draft_model.omnidraft_lora, for export)."""
    wrappers = []
    for layer in draft_model.layers:
        for name in TARGET_MODULES:
            parent, leaf = _get_parent(layer, name)
            base = getattr(parent, leaf)
            assert isinstance(base, nn.Linear), f"{name} is {type(base)}"
            wrapped = LoRALinear(base, rank, alpha)
            setattr(parent, leaf, wrapped)
            wrappers.append(wrapped)
    holder = nn.Module()
    holder.factors = nn.ParameterList([p for w in wrappers for p in (w.lora_A, w.lora_B)])
    # object.__setattr__ keeps the holder out of draft_model's submodules (the
    # factors are already registered inside the wrapped layers).
    object.__setattr__(draft_model, "omnidraft_lora", holder)
    return holder


def lora_state(draft_model):
    return {n: p for n, p in draft_model.named_parameters() if "lora_" in n}


@torch.no_grad()
def merge_lora(draft_model):
    """Fold every LoRALinear back into a plain nn.Linear (W += scale * B @ A)."""
    for layer in draft_model.layers:
        for name in TARGET_MODULES:
            parent, leaf = _get_parent(layer, name)
            w = getattr(parent, leaf)
            if isinstance(w, LoRALinear):
                delta = w.scale * (w.lora_B.float() @ w.lora_A.float())
                w.base.weight.copy_((w.base.weight.float() + delta).to(w.base.weight.dtype))
                setattr(parent, leaf, w.base)
