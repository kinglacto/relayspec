"""RelaySpec's own frozen-drafter reuse mechanism (paper section 3.1-3.2),
ported onto DFlash for the LoRA-fine-tuned-target scenario -- distinct from
the separate SD^2 baseline already implemented in steering.py.

Mechanism (paper Eq. 1-2): K=5 bias-free per-stream linear maps W_i in
R^{dr x dt} (one per DFlash target-layer tap), applied to each tap's raw
hidden vector h_i,t BEFORE the existing frozen fusion+RMSNorm
(self.fc / self.hidden_norm) that already produces cross-attention K/V for
every drafter layer:

    ci_hat = N(sum_i F_i W_i h_i,t)   (Eq. 1, applied every token position)

Since fc is linear over the concatenated 5*dr context, transforming each
tap's slice by W_i before the existing fc call is mathematically identical
to the paper's inference-time fused projection G = [F_1 W_1 ... F_K W_K]
(Eq. 2) -- fc/hidden_norm never need to be touched or re-fused separately.

For same-width targets (LoRA fine-tuning: dt == dr, the only scenario this
baseline run needs) each W_i is square and identity-initialized ("Each
square map starts at W_i = I, preserving the unadapted drafter's initial
computation with that target", paper section 3.2) -- exact no-op at init,
same guarantee SD^2's steering module gives at init.

Only the K maps are trained; target, fusion blocks F_i, RMSNorm, drafter
transformer, embeddings and output head all stay frozen (paper section 3.1).
No anchor-position plumbing is needed (unlike SD^2): the maps apply
uniformly to every token position, so only DFlashDraftModel.forward needs
patching -- OnlineDFlashModel._forward_draft_blocks is used unpatched.
"""
from __future__ import annotations

import types
from typing import Optional

import torch
import torch.nn as nn

PRIMARY_TAP_INDICES = (0, 1, 2, 3, 4)  # RelaySpec's own maps cover all K=5 taps (not a 3-of-5 subset like SD^2)


class RelaySpecMaps(nn.Module):
    """K bias-free per-stream linear maps W_i: R^{dt} -> R^{dr} (Eq. 1)."""

    def __init__(self, dr: int, dt: int, k: int = 5):
        super().__init__()
        self.dr = dr
        self.dt = dt
        self.k = k
        self.maps = nn.ModuleList([nn.Linear(dt, dr, bias=False) for _ in range(k)])
        self._init_maps()

    def _init_maps(self):
        with torch.no_grad():
            for m in self.maps:
                if self.dr == self.dt:
                    # "Each square map starts at W_i = I" (paper section 3.2).
                    m.weight.copy_(torch.eye(self.dr, dtype=m.weight.dtype))
                else:
                    nn.init.xavier_uniform_(m.weight)

    def forward(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """target_hidden: (bsz, seq_len, k*dt) raw pre-fusion context.
        Returns (bsz, seq_len, k*dr) -- same shape self.fc already expects.
        """
        chunks = target_hidden.split(self.dt, dim=-1)
        mapped = [self.maps[i](chunks[i].to(self.maps[i].weight.dtype)) for i in range(self.k)]
        return torch.cat(mapped, dim=-1).to(target_hidden.dtype)


def _patched_draft_model_forward(
    self,
    position_ids: torch.LongTensor,
    attention_mask: Optional[torch.Tensor] = None,
    noise_embedding: Optional[torch.Tensor] = None,
    target_hidden: Optional[torch.Tensor] = None,
    past_key_values=None,
    use_cache: bool = False,
    **kwargs,
):
    """Replaces DFlashDraftModel.forward. Identical to upstream except
    target_hidden is passed through the trained per-stream maps before the
    existing frozen fusion+RMSNorm (both training and inference paths use
    this same forward, so one patch point covers both -- no anchor threading
    needed, unlike SD^2's steering.py).
    """
    hidden_states = noise_embedding

    if target_hidden is not None and hasattr(self, "relayspec_maps"):
        target_hidden = self.relayspec_maps(target_hidden)

    fused_target_hidden = self.hidden_norm(self.fc(target_hidden))
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    for layer in self.layers:
        hidden_states = layer(
            hidden_states=hidden_states,
            target_hidden=fused_target_hidden,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
    return self.norm(hidden_states)


def install_relayspec_maps(draft_model, dr: int, dt: int, k: int = 5):
    """Attach RelaySpecMaps to draft_model and monkeypatch its forward.
    Call once, right after building the frozen draft model and before
    wrapping/training. dr/dt default to Qwen3-4B's shared width (2560) for
    the LoRA-target scenario this baseline uses (dt == dr, identity init).
    """
    device = next(draft_model.parameters()).device
    draft_model.relayspec_maps = RelaySpecMaps(dr=dr, dt=dt, k=k).to(device=device, dtype=torch.float32)
    draft_model.forward = types.MethodType(_patched_draft_model_forward, draft_model)
    return draft_model.relayspec_maps
