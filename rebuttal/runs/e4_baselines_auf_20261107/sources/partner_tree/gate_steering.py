"""Gate test for the SD^2 steering injection: shape correctness, exact
zero-init no-op, and gradient isolation (only steering params get grad).
Uses randomly initialized weights -- no checkpoint needed -- since this only
tests the mechanism's wiring, not learned behavior.
"""
import sys
import time
import resource
import torch

sys.path.insert(0, "SpecForge")
sys.path.insert(0, ".")
from steering import install_sd2_steering, DR

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device={device}")

    from transformers import Qwen3Config
    from specforge.modeling.draft.dflash import DFlashDraftModel
    from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel

    cfg = Qwen3Config(
        hidden_size=DR, intermediate_size=9728, num_hidden_layers=5,
        num_attention_heads=20, num_key_value_heads=4, head_dim=128,
        vocab_size=1000, num_target_layers=36,
    )
    cfg.block_size = 16
    torch.manual_seed(0)
    draft = DFlashDraftModel(cfg).to(device=device, dtype=torch.bfloat16)
    draft.requires_grad_(False)
    log(f"built DFlashDraftModel: {sum(p.numel() for p in draft.parameters())} params, all frozen")

    embed = torch.nn.Embedding(1000, DR).to(device=device, dtype=torch.bfloat16)
    head = torch.nn.Linear(DR, 1000, bias=False).to(device=device, dtype=torch.bfloat16)
    head.weight = embed.weight

    wrapper = OnlineDFlashModel(
        draft, head, embed, mask_token_id=999, block_size=16,
        attention_backend="sdpa", num_anchors=4, loss_decay_gamma=None,
        objective_chunk_blocks=1, loss_type="dflash",
    ).to(device)

    bsz, seq_len = 2, 64
    torch.manual_seed(1)
    input_ids = torch.randint(0, 1000, (bsz, seq_len), device=device)
    loss_mask = torch.ones(bsz, seq_len, device=device)
    hidden_states = torch.randn(bsz, seq_len, 5 * DR, device=device, dtype=torch.bfloat16)

    log("=== forward pass BEFORE installing steering (baseline) ===")
    torch.manual_seed(42)
    with torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
        anchors0, keep0, out0 = wrapper._forward_draft_blocks(input_ids, hidden_states, loss_mask)
    log(f"baseline output shape {tuple(out0.shape)}, anchors shape {tuple(anchors0.shape)}")

    steering = install_sd2_steering(draft, wrapper=wrapper, ffn_dim=cfg.intermediate_size)
    n_steer = sum(p.numel() for p in steering.parameters())
    log(f"installed steering module: {n_steer} trainable params "
        f"(expect w_hml={3*DR*DR}, w_s={DR*cfg.intermediate_size}, "
        f"total={3*DR*DR + DR*cfg.intermediate_size + 2*DR})")

    log("=== forward pass AFTER installing steering, Ws=0 (must match baseline exactly) ===")
    torch.manual_seed(42)
    with torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
        anchors1, keep1, out1 = wrapper._forward_draft_blocks(input_ids, hidden_states, loss_mask)
    assert torch.equal(anchors0, anchors1), "anchor sampling changed after patching!"
    max_diff = (out0.float() - out1.float()).abs().max().item()
    log(f"max abs diff vs baseline: {max_diff:.6e} (must be 0.0 exactly for a true no-op)")
    assert max_diff == 0.0, "Ws=0 steering is NOT a no-op -- injection point is wrong!"
    log("PASS: zero-init steering is an exact no-op")

    log("=== gradient isolation: perturb Ws away from zero, check only steering params get grad ===")
    with torch.no_grad():
        steering.w_s.weight.normal_(0, 0.01)
    for p in draft.parameters():
        p.requires_grad_(False)
    for p in steering.parameters():
        p.requires_grad_(True)

    with torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
        _, _, out2 = wrapper._forward_draft_blocks(input_ids, hidden_states, loss_mask)
    loss = out2.float().pow(2).mean()
    loss.backward()

    steer_grad_norms = {n: p.grad.norm().item() for n, p in steering.named_parameters() if p.grad is not None}
    frozen_has_grad = any(p.grad is not None for p in draft.parameters() if p is not steering.w_hml.weight
                           and p is not steering.norm.weight and p is not steering.norm.bias
                           and p is not steering.w_s.weight)
    log(f"steering param grad norms: {steer_grad_norms}")
    log(f"any frozen (non-steering) drafter param received a gradient: {frozen_has_grad}")
    assert not frozen_has_grad, "frozen drafter body received a gradient -- leak!"
    assert all(v > 0 for v in steer_grad_norms.values()), "some steering param got zero gradient"
    log("PASS: gradients isolated to steering module only")

    dt = time.perf_counter() - t0
    log(f"=== GATE PASSED in {dt:.1f}s, peak RSS {peak_rss_mb():.0f} MB, "
        f"peak CUDA mem {torch.cuda.max_memory_allocated()/2**20:.0f} MB ===" if device == "cuda"
        else f"=== GATE PASSED in {dt:.1f}s, peak RSS {peak_rss_mb():.0f} MB ===")


if __name__ == "__main__":
    main()
