"""SD^2 frozen-drafter steering mechanism, ported onto DFlash.

Injection point: a shared bias Ws @ g_t added into every drafter MLP's
up-projection, before the SiLU gate (SD^2 Eq. 2). g_t is computed once per
block from the anchor position (SD^2's "position of the first rejected
token" == DFlash's anchor), using 3 of DFlash's existing 5 target-layer taps
(primary choice: taps 1/17/33, i.e. tap indices 0/2/4 of the 12,800-dim
5x2560 concatenation DFlash already builds).

DFlash's own training wrapper (OnlineDFlashModel._forward_draft_blocks)
samples anchor positions internally and never passes them down into
DFlashDraftModel.forward -- it only passes the pre-fused 12,800-dim context
tensor. Both methods are monkeypatched here (mirroring the existing AUF
harness's own pattern for _dflash_objective_chunk_terms) so anchor positions
reach the draft model without touching upstream SpecForge source.
"""
from __future__ import annotations

import types
from typing import Optional

import torch
import torch.nn as nn
from torch.nn import functional as F

# Tap indices (0-based) into the 5x2560 = 12,800-dim concatenated context,
# for DFlash's existing taps [1, 9, 17, 25, 33]. Primary SD^2 choice reuses
# taps 1/17/33 -> indices 0/2/4 (low/mid/high of the existing 5).
PRIMARY_TAP_INDICES = (0, 2, 4)
DR = 2560  # drafter/target hidden width for Qwen3-4B


class SteeringModule(nn.Module):
    """Computes g_t = LayerNorm(W_hml [h, m, l]) and Ws @ g_t."""

    def __init__(self, dr: int = DR, ffn_dim: int = 9728, tap_indices=PRIMARY_TAP_INDICES):
        super().__init__()
        self.dr = dr
        self.tap_indices = tap_indices
        self.w_hml = nn.Linear(3 * dr, dr, bias=False)
        self.norm = nn.LayerNorm(dr)
        self.w_s = nn.Linear(dr, ffn_dim, bias=False)
        self._init_identity()

    def _init_identity(self):
        with torch.no_grad():
            eye = torch.eye(self.dr, dtype=self.w_hml.weight.dtype)
            # W_hml = [I I I] so g_t = h_t + m_t + l_t initially (doc section 3.3).
            self.w_hml.weight.copy_(torch.cat([eye, eye, eye], dim=1))
            # Ws = 0: exact no-op at init (doc section 3.3).
            self.w_s.weight.zero_()

    def steering_bias(self, target_hidden: torch.Tensor, anchor_positions: torch.Tensor) -> torch.Tensor:
        """target_hidden: (bsz, seq_len, 5*dr) pre-fusion context.
        anchor_positions: (bsz, n_blocks) indices into seq_len.
        Returns (bsz, n_blocks, ffn_dim) -- the per-block bias Ws @ g_t.
        """
        bsz, n_blocks = anchor_positions.shape
        hidden_size = target_hidden.shape[-1]
        gather_idx = anchor_positions.unsqueeze(-1).expand(-1, -1, hidden_size)
        anchor_ctx = torch.gather(target_hidden, 1, gather_idx)  # (bsz, n_blocks, 5*dr)
        i, j, k = self.tap_indices
        dr = self.dr
        h = anchor_ctx[..., i * dr:(i + 1) * dr]
        m = anchor_ctx[..., j * dr:(j + 1) * dr]
        l = anchor_ctx[..., k * dr:(k + 1) * dr]
        hml = torch.cat([h, m, l], dim=-1).to(self.w_hml.weight.dtype)
        g_t = self.norm(self.w_hml(hml))
        return self.w_s(g_t)  # (bsz, n_blocks, ffn_dim)


def _patched_mlp_forward(self, x):
    """Replaces Qwen3MLP.forward. self._sd2_bias, if set, is (bsz, seq_len,
    ffn_dim) and gets added to up_proj(x) before the SiLU gate (SD^2 Eq. 2).
    """
    bias = getattr(self, "_sd2_bias", None)
    up = self.up_proj(x)
    if bias is not None:
        up = up + bias.to(up.dtype)
    return self.down_proj(self.act_fn(self.gate_proj(x)) * up)


def _patched_draft_model_forward(
    self,
    position_ids: torch.LongTensor,
    attention_mask: Optional[torch.Tensor] = None,
    noise_embedding: Optional[torch.Tensor] = None,
    target_hidden: Optional[torch.Tensor] = None,
    past_key_values=None,
    use_cache: bool = False,
    anchor_positions: Optional[torch.Tensor] = None,
    block_keep_mask: Optional[torch.Tensor] = None,
    **kwargs,
):
    """Replaces DFlashDraftModel.forward. Identical to upstream except it also
    computes the SD^2 steering bias from anchor_positions (raw pre-fusion
    target_hidden) and broadcasts it across each block's positions before the
    decoder-layer loop.
    """
    hidden_states = noise_embedding

    steer_bias = None
    if anchor_positions is not None:
        # Training path (OnlineDFlashModel._forward_draft_blocks): many blocks
        # in one call, each with its own sampled anchor position.
        block_bias = self.steering.steering_bias(target_hidden, anchor_positions)  # (bsz, n_blocks, ffn)
        bsz, n_blocks, ffn = block_bias.shape
        block_size = self.block_size
        steer_bias = block_bias.unsqueeze(2).expand(bsz, n_blocks, block_size, ffn).reshape(
            bsz, n_blocks * block_size, ffn
        )
        if block_keep_mask is not None:
            keep = block_keep_mask.unsqueeze(-1).unsqueeze(-1).expand(bsz, n_blocks, block_size, 1)
            keep = keep.reshape(bsz, n_blocks * block_size, 1).to(steer_bias.dtype)
            steer_bias = steer_bias * keep
    elif target_hidden is not None and hasattr(self, "steering"):
        # Inference path (spec_generate): one block per call, no anchor_positions
        # kwarg exists in that call signature. The anchor is "the last token
        # already committed by the target" (paper section 3.1) -- i.e. the last
        # position of the running cross-attention context -- matching SD^2's
        # "position of the first rejected token" (doc section 2). g_t is constant
        # across every position of this single block.
        bsz, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        anchor_idx = target_hidden.shape[1] - 1
        single_anchor = torch.full((bsz, 1), anchor_idx, dtype=torch.long, device=target_hidden.device)
        block_bias = self.steering.steering_bias(target_hidden, single_anchor)  # (bsz, 1, ffn)
        steer_bias = block_bias.expand(bsz, seq_len, block_bias.shape[-1])

    fused_target_hidden = self.hidden_norm(self.fc(target_hidden))
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    for layer in self.layers:
        layer.mlp._sd2_bias = steer_bias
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
    for layer in self.layers:
        layer.mlp._sd2_bias = None
    return self.norm(hidden_states)


def _patched_forward_draft_blocks(self, input_ids, hidden_states, loss_mask, max_valid_anchors=None):
    """Replaces OnlineDFlashModel._forward_draft_blocks. Verbatim copy of the
    upstream method (specforge.algorithms.common.dflash_family_model,
    OnlineDFlashModel._forward_draft_blocks) with one addition: anchor
    positions and the block-keep mask are threaded through to draft_model()
    so the steering module can read g_t at the right position.
    """
    import torch
    from specforge.modeling.draft.flex_attention_backend import flex_attention_backend

    bsz, seq_len = input_ids.shape
    device = input_ids.device

    anchor_positions, block_keep_mask = self._sample_anchor_positions(
        seq_len, loss_mask, device, max_valid_anchors=max_valid_anchors,
    )
    noise_embedding = self._create_noise_embed(input_ids, anchor_positions, block_keep_mask)

    context_position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
    draft_position_ids = self._create_position_ids(anchor_positions)
    full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)

    from specforge.algorithms.common.dflash_family_model import create_dflash_sdpa_mask
    try:
        from specforge.algorithms.common.dflash_family_model import create_dflash_block_mask
    except ImportError:
        create_dflash_block_mask = None

    mask_builder = (
        create_dflash_block_mask
        if self.attention_backend == "flex_attention" and create_dflash_block_mask is not None
        else create_dflash_sdpa_mask
    )
    mask_args = {
        "anchor_positions": anchor_positions,
        "block_keep_mask": block_keep_mask,
        "S": seq_len,
        "block_size": self.block_size,
        "device": device,
    }
    if self.attention_backend == "flex_attention" and flex_attention_backend() == "FLASH":
        mask_args["flex_block_size"] = (256, 128)
    full_attn_mask = mask_builder(**mask_args)
    sliding_window = self.draft_model.sliding_window
    dflash_attn_mask = full_attn_mask
    if sliding_window is not None:
        dflash_attn_mask = {
            "full_attention": full_attn_mask,
            "sliding_attention": mask_builder(**mask_args, sliding_window=sliding_window),
        }

    draft_kwargs = {}
    if self.attention_backend == "flex_attention":
        if torch.__version__ >= "2.11":
            draft_kwargs["kernel_options"] = {"BACKEND": "TRITON"}
        else:
            draft_kwargs["kernel_options"] = {"FORCE_USE_FLEX_ATTENTION": True}

    output_hidden = self.draft_model(
        position_ids=full_position_ids,
        noise_embedding=noise_embedding,
        target_hidden=hidden_states,
        attention_mask=dflash_attn_mask,
        anchor_positions=anchor_positions,
        block_keep_mask=block_keep_mask,
        **draft_kwargs,
    )
    return anchor_positions, block_keep_mask, output_hidden


def install_sd2_steering(draft_model, wrapper=None, ffn_dim: int = 9728, dr: int = DR):
    """Attach a SteeringModule to draft_model and monkeypatch the forward
    paths that need to know about it. If wrapper (an OnlineDFlashModel) is
    given, also patches its _forward_draft_blocks so anchors reach the draft
    model during training. Call this once, right after building the frozen
    draft model and before wrapping/training.

    dr/ffn_dim default to Qwen3-4B's dims (2560 / 9728); pass dr=4096,
    ffn_dim=12288 for the Qwen3-8B native drafter.
    """
    device = next(draft_model.parameters()).device
    # FP32 trainables per the training protocol (BF16 autocast covers the frozen body);
    # steering_bias() casts its output to whatever dtype the frozen forward needs.
    draft_model.steering = SteeringModule(dr=dr, ffn_dim=ffn_dim).to(device=device, dtype=torch.float32)
    draft_model.forward = types.MethodType(_patched_draft_model_forward, draft_model)
    for layer in draft_model.layers:
        layer.mlp.forward = types.MethodType(_patched_mlp_forward, layer.mlp)
        layer.mlp._sd2_bias = None
    if wrapper is not None:
        wrapper._forward_draft_blocks = types.MethodType(_patched_forward_draft_blocks, wrapper)
    return draft_model.steering
