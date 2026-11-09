"""SD^2-native KL-to-verifier objective (planning doc section 4.2): dense
forward KL D_KL(pi_V(.|x_{1:t-1}) || pi_D(.|x_{1:t-1}, g_t)) over every valid
response position -- no first-failure truncation (that is AUF's mechanism,
not SD^2's; confirmed with the user this must stay a genuinely different
sparsity pattern from AUF, not "AUF with soft labels").

pi_V is recovered exactly from the target's own final hidden state (no
separate logits cache needed): _aligned_target_hidden gathers the frozen
target's last-layer state that predicts each hard label (same alignment
"(label_index - 1).clamp(min=0)" DFlash's own teacher-diagnostics already
use), then self.lm_head (the SAME head objectives_auf.py's CE uses, and
after the tie_word_embeddings fix, the target's real output head) recovers
the full distribution.

Only the model's forward() needs a small patch to thread that target hidden
state into the loss (upstream only computes it when collect_detailed_metrics
is on, which our training loop runs with False for speed) -- _dflash_
objective_chunk_terms itself is a normal monkeypatch, same pattern as
objectives_auf.py.
"""
from __future__ import annotations
import types
from typing import Dict, Optional, Tuple

import torch
from torch.nn import functional as F


def configure(model, objective):
    """objective: "kl" = forward KL(p_target || q_drafter) (SD^2);
    "rkl" = reverse KL(q_drafter || p_target) (OmniDraft's distillation loss)."""
    if objective not in ("kl", "rkl"):
        raise ValueError(objective)
    model._kl_direction = objective
    global DFlashObjectiveTerms, SelectorTerms, checkpointed_chunk_reduce
    from specforge.algorithms.common.dflash_family_model import (
        DFlashObjectiveTerms, SelectorTerms,
    )
    from specforge.core.chunking import checkpointed_chunk_reduce
    model.loss_decay_gamma = None
    model._dflash_objective_chunk_terms = types.MethodType(_dflash_objective_chunk_terms, model)
    model.forward = types.MethodType(_patched_forward, model)


def _dflash_objective_chunk_terms(
    self,
    hidden: torch.Tensor,
    target_ids: torch.Tensor,
    weight_mask: torch.Tensor,
    predecessor_ids: torch.Tensor,
    aligned_target_hidden: torch.Tensor,
) -> "DFlashObjectiveTerms":
    """Dense forward-KL chunk terms. aligned_target_hidden is required (not
    Optional) -- KL has no meaning without the target's distribution, unlike
    AUF/decaying-CE's hard-label formulations."""
    assert aligned_target_hidden is not None, "KL objective requires target_last_hidden_states"

    batch_size, num_blocks, block_size, hidden_size = hidden.shape
    logits = self.lm_head(
        hidden.reshape(batch_size, num_blocks * block_size, hidden_size)
    ).reshape(batch_size, num_blocks, block_size, -1)
    candidate_selector = getattr(self.draft_model, "candidate_selector", None)
    objective_logits = (
        self.draft_model.transform_unary_logits(logits)
        if candidate_selector is not None
        else logits
    )
    log_q = F.log_softmax(objective_logits.float(), dim=-1)  # drafter's own log-distribution (grad flows here)

    with torch.no_grad():
        t_bsz, t_blocks, t_bs, t_hidden = aligned_target_hidden.shape
        teacher_logits = self.lm_head(
            aligned_target_hidden.reshape(t_bsz, t_blocks * t_bs, t_hidden)
        ).reshape(t_bsz, t_blocks, t_bs, -1)
        log_p = F.log_softmax(teacher_logits.float(), dim=-1)
        p = log_p.exp()

    # Forward KL per position: sum_v p(v) * (log p(v) - log q(v)). Target
    # distribution is detached (frozen verifier); gradient only flows through
    # log_q, i.e. through the steered drafter's own logits.
    if getattr(self, "_kl_direction", "kl") == "rkl":
        # Reverse KL per position: sum_v q(v) * (log q(v) - log p(v)); gradient
        # flows through both q and log q (OmniDraft Eq. 4, direct-mapping term).
        kl_per_position = (log_q.exp() * (log_q - log_p)).sum(dim=-1)
    else:
        kl_per_position = (p * (log_p - log_q)).sum(dim=-1)

    valid = weight_mask > 0
    loss_weights = weight_mask  # dense: every valid response position, no support/stopgrad mask
    loss_den = loss_weights.sum()
    ce_loss_num = (kl_per_position * loss_weights).sum()
    tv_loss_num = ce_loss_num.new_zeros(())

    # Diagnostics kept in the same shape as objectives_auf.py for comparable
    # logging: "target_probability" here is the *target's own* probability
    # mass on the hard label (not the drafter's, since KL has no natural
    # analogue of AUF's "P(correct)" for the trained side).
    with torch.no_grad():
        target_probability = p.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        target_probability_num = (target_probability * weight_mask).sum()
        predicted_ids = objective_logits.argmax(dim=-1)
        correct_num = ((predicted_ids == target_ids) & valid).sum().float()
        accuracy_den = weight_mask.sum()

    selector_terms = SelectorTerms.zeros(ce_loss_num)  # selector objective unused in this build
    return DFlashObjectiveTerms(
        ce_loss_num=ce_loss_num,
        tv_loss_num=tv_loss_num,
        loss_den=loss_den,
        target_probability_num=target_probability_num,
        correct_num=correct_num,
        accuracy_den=accuracy_den,
        selector_ce_num=selector_terms.ce_num,
        selector_probability_num=selector_terms.probability_num,
        selector_correct_num=selector_terms.correct_num,
        selector_weight_den=selector_terms.weight_den,
        selector_covered_num=selector_terms.covered_num,
    )


def _patched_forward(
    self,
    input_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    loss_mask: torch.Tensor,
    target_last_hidden_states: Optional[torch.Tensor] = None,
    max_valid_anchors: Optional[int] = None,
    selector_loss_alpha: Optional[float] = None,
    collect_detailed_metrics: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
    """Verbatim copy of OnlineDFlashModel.forward with exactly two changes,
    both marked below: aligned_target_hidden is computed whenever
    target_last_hidden_states is given (not gated on collect_detailed_metrics,
    which our training loop runs with False for speed -- upstream only needed
    it there for optional metric logging, but KL's loss itself needs it every
    step), and it is threaded into the objective chunk-reduce call as a 5th
    aligned tensor (checkpointed_chunk_reduce forwards None unchanged, so
    AUF's unrelated 4-argument chunk-terms function is untouched by this
    patch -- only KL-configured models ever install this forward).
    """
    if self.attention_backend == "flex_attention":
        from specforge.algorithms.common.dflash_family_model import FLEX_ATTENTION_AVAILABLE
        if not FLEX_ATTENTION_AVAILABLE:
            raise ValueError(
                "flex_attention is not available on this device; use sdpa/eager."
            )
    bsz, seq_len = input_ids.shape
    device = input_ids.device

    anchor_positions, block_keep_mask, output_hidden = self._forward_draft_blocks(
        input_ids=input_ids,
        hidden_states=hidden_states,
        loss_mask=loss_mask,
        max_valid_anchors=max_valid_anchors,
    )

    label_offsets = torch.arange(0, self.block_size, device=device).view(1, 1, -1)
    label_indices = anchor_positions.unsqueeze(-1) + label_offsets
    valid_label_mask = label_indices < seq_len
    safe_label_indices = label_indices.clamp(max=seq_len - 1)

    target_ids = torch.gather(
        input_ids.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
        2,
        safe_label_indices,
    )
    predecessor_ids = torch.cat(
        [target_ids[:, :, :1], target_ids[:, :, :-1]],
        dim=-1,
    )

    weight_mask = (
        block_keep_mask.unsqueeze(-1).expand(-1, -1, self.block_size).float()
    )
    weight_mask = weight_mask * valid_label_mask.float()

    pos_in_block = torch.arange(self.block_size, device=device).view(1, 1, -1)
    weight_mask = weight_mask * (pos_in_block > 0).float()

    original_loss_mask_gathered = torch.gather(
        loss_mask.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
        2,
        safe_label_indices,
    )
    weight_mask = weight_mask * original_loss_mask_gathered

    hidden_4d = output_hidden.reshape(
        bsz,
        anchor_positions.shape[1],
        self.block_size,
        -1,
    )
    # CHANGE 1: compute aligned_target_hidden whenever the target hidden
    # state is available -- KL's loss itself (not just optional metrics)
    # needs it, so it cannot be gated on collect_detailed_metrics.
    aligned_target_hidden = (
        self._aligned_target_hidden(
            target_last_hidden_states,
            safe_label_indices,
        )
        if target_last_hidden_states is not None
        else None
    )
    (
        ce_loss_num,
        tv_loss_num,
        loss_den,
        target_probability_num,
        correct_num,
        accuracy_denom,
        selector_ce_num,
        selector_probability_num,
        selector_correct_num,
        selector_weight_den,
        selector_covered_num,
    ) = checkpointed_chunk_reduce(
        self._dflash_objective_chunk_terms,
        hidden_4d,
        target_ids,
        weight_mask,
        predecessor_ids,
        aligned_target_hidden,  # CHANGE 2: threaded in as a 5th aligned tensor
        chunk_size=self.objective_chunk_blocks,
        dim=1,
    )
    token_loss_num = self._compose_token_objective(
        ce_loss_num,
        tv_loss_num,
        target_probability_num,
        accuracy_denom,
    )
    loss_num = token_loss_num
    effective_selector_alpha = (
        self.selector_loss_alpha
        if selector_loss_alpha is None
        else float(selector_loss_alpha)
    )
    if effective_selector_alpha < 0:
        raise ValueError("selector_loss_alpha must be >= 0")
    selector_loss_num = loss_num.new_zeros(())
    has_selector_objective = self._selector_objective_enabled
    if has_selector_objective:
        selector_loss_num = selector_ce_num
        loss_num = loss_num + effective_selector_alpha * selector_loss_num

    loss_denominator = loss_den
    ratio_metrics = {
        "acc": (correct_num.detach(), accuracy_denom.detach()),
        "target_probability": (
            target_probability_num.detach(),
            accuracy_denom.detach(),
        ),
        "kl_loss": (token_loss_num.detach(), loss_denominator.detach()),
    }
    metrics: Dict[str, object] = {
        "accuracy_denom": accuracy_denom.detach(),
        "ratio_metrics": ratio_metrics,
    }
    denominator_floor = torch.finfo(loss_denominator.dtype).tiny
    loss = loss_num / loss_denominator.clamp_min(denominator_floor)
    metrics["loss_terms"] = (loss_num, loss_denominator.detach())
    accuracy = correct_num / accuracy_denom
    return loss, accuracy, metrics
