#!/usr/bin/env python3
"""CPU smoke tests (README gate 1).
T1: batched block-masked drafting (x7_gaps.draft_tokens) == one block at a time (generation semantics) on a random tiny
    upstream DFlashDraftModel in FP32 (argmax identical, max |logit diff| small).
T2: the optimizer post-step checkpoint hook does not change an AdamW trajectory (bit-identical parameters).
T3: gap_counts / accept / replay arithmetic on a hand-made example.
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
import common_x7 as X  # noqa: E402
import x7_gaps as G  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(X.UPSTREAM))


def t1():
    from transformers import Qwen3Config
    from dflash.model import DFlashDraftModel
    torch.manual_seed(0)
    cfg = Qwen3Config(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                      num_hidden_layers=2, vocab_size=97, max_position_embeddings=512, rms_norm_eps=1e-6)
    cfg.num_target_layers = 8
    cfg.dflash_config = dict(mask_token_id=96, target_layer_ids=[1, 2, 3, 4, 5])
    cfg._attn_implementation = 'sdpa'
    d = DFlashDraftModel(cfg).eval()
    with torch.no_grad():
        for p in d.parameters():
            p.normal_(0, 0.2)
    embed = torch.randn(97, 64)
    head = torch.nn.Linear(64, 97, bias=False)
    L, n = 70, 23
    ids = torch.randint(0, 96, (L,))
    feats = torch.randn(L, 5 * 64)
    with torch.no_grad():
        D = G.draft_tokens(d, embed, head, feats, ids, n, chunk=7)
        bad, worst = 0, 0.
        for s in range(n, L - 1):
            one = G.single_block(d, embed, head, feats, ids, s)
            bad += int((one != D[s - n]).sum())
        # logits-level check for a few anchors
        from torch.nn import functional as F
        S = torch.arange(n, n + 7)
        smax = int(S[-1])
        noise = torch.full((7, 16), 96)
        noise[:, 0] = ids[S]
        pos = torch.cat([torch.arange(smax), (S[:, None] + torch.arange(16)).reshape(-1)])
        h = d(target_hidden=feats[None, :smax], noise_embedding=F.embedding(noise.reshape(1, -1), embed), position_ids=pos[None],
              attention_mask=G.block_mask(S, smax, torch)[None, None]).reshape(7, 16, -1)
        for b, s in enumerate(S.tolist()):
            n2 = torch.full((1, 16), 96)
            n2[0, 0] = ids[s]
            h1 = d(target_hidden=feats[None, :s], noise_embedding=F.embedding(n2, embed), position_ids=torch.arange(s + 16)[None])
            worst = max(worst, float((h1[0] - h[b]).abs().max()))
    assert bad == 0 and worst < 1e-4, (bad, worst)
    print('T1 ok: batched == single-block on', (L - 1 - n) * 15, 'proposals; max |hidden diff|', worst)


def t2():
    def run(hook):
        torch.manual_seed(1)
        w = torch.nn.Parameter(torch.randn(8, 8))
        opt = torch.optim.AdamW([w], lr=1e-2, weight_decay=0)
        h = __import__("torch.optim.optimizer", fromlist=["x"]).register_optimizer_step_post_hook(hook) if hook else None
        x = torch.randn(32, 8)
        for _ in range(20):
            opt.zero_grad()
            (x @ w).square().mean().backward()
            torch.nn.utils.clip_grad_norm_([w], 1.)
            opt.step()
        if h:
            h.remove()
        return w.detach().clone()
    seen = []

    def hook(opt, args, kwargs):
        p0 = opt.param_groups[0]['params'][0]
        seen.append(int(opt.state[p0]['step']))
        _ = (p0.detach() @ p0.detach().T).cpu()     # read-only use, like folded()
    a, b = run(None), run(hook)
    assert torch.equal(a, b) and seen == list(range(1, 21)), seen
    print('T2 ok: hook leaves AdamW bit-identical; step counter', seen[:3], '...', seen[-1])


def t3():
    # L=8, n=3 -> anchors s=3..6 (A=4)
    arg_p = torch.tensor([0, 0, 0, 5, 6, 7, 8, 9])
    arg_p0 = torch.tensor([0, 0, 0, 5, 1, 7, 8, 9])
    D0 = torch.zeros(4, 15, dtype=torch.long)
    Dc = torch.zeros(4, 15, dtype=torch.long)
    # j=1 refs at t=s: s=3..6 -> arg_p 5,6,7,8 ; arg_p0 5,1,7,8
    D0[:, 0] = torch.tensor([5, 1, 0, 8])
    Dc[:, 0] = torch.tensor([5, 6, 0, 3])
    g = G.gap_counts(arg_p, arg_p0, D0, Dc, 3, 8)
    assert g[1] == dict(n=4, out=1, native=1, iface=2, total=2), g[1]
    assert g[4]['n'] == 1
    acc = G.accept(Dc, arg_p, 3, 8)
    assert acc[0] == 1 and acc[1] == 1 and acc[2] == 0 and acc[3] == 0, acc
    r = G.replay(acc, [2, 1, 2, 1], 3)   # anchors 3, 5, 6, (7 last, skipped)
    assert r == dict(steps=3, exact=2, rec_accepted=2, tf_accepted=1), r
    print('T3 ok: gap/accept/replay arithmetic')


if __name__ == '__main__':
    t1()
    t2()
    t3()
    print('ALL CPU TESTS PASSED')
