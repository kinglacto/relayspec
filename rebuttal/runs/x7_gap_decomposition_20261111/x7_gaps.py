#!/usr/bin/env python3
"""X7 gap measurement (README Parts A and B). Forward passes only, teacher-forced, greedy, BF16 SDPA (the evaluator's settings).

  x7_gaps.py --part A --set t1 [--preflight]
  x7_gaps.py --part A --set lora --domain {math,kicad,nanocoder} [--preflight]
  x7_gaps.py --part B --arms e5_hybrid_l0.1[,e5_hybrid_l1,...] [--preflight]

Targets are loaded exactly as experiments/paper_expansion_20260919/evaluate.py loads them (AutoModelForCausalLM BF16 SDPA,
PEFT adapter merged with merge_and_unload). The drafter is the pinned upstream DFlashDraftModel; its forward is called
unchanged on many anchors at once with a block mask (README 'Drafter definition'); fc is swapped exactly as the evaluator does
(nn.Linear BF16 with the export's fc.weight).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x7 as X  # noqa: E402

BLOCK = 16
JMAX = 4


# --------------------------------------------------------------------------------------------------------------- drafter
def block_mask(S, smax, torch):
    """Bool mask [K*16, smax + K*16]: block b sees context positions < S[b] and only its own 16 noise tokens."""
    k = S.shape[0]
    rows = S.repeat_interleave(BLOCK)
    m_ctx = torch.arange(smax, device=S.device)[None, :] < rows[:, None]
    blk = torch.arange(k, device=S.device).repeat_interleave(BLOCK)
    m_noise = blk[:, None] == blk[None, :]
    return torch.cat([m_ctx, m_noise], 1)


def draft_tokens(drafter, embed_w, head, feats, ids, n, chunk=96, scale=1.0):
    """Greedy proposals of every block position (1..15) for every anchor s in [n, L-2]. Returns LongTensor [L-1-n, 15]."""
    import torch
    from torch.nn import functional as F
    L = ids.shape[0]
    anchors = torch.arange(n, L - 1, device=ids.device)
    out = torch.empty(anchors.shape[0], BLOCK - 1, dtype=torch.long, device=ids.device)
    mask_id = drafter.mask_token_id
    for i in range(0, anchors.shape[0], chunk):
        S = anchors[i:i + chunk]
        k, smax = S.shape[0], int(S[-1])
        noise = torch.full((k, BLOCK), mask_id, dtype=torch.long, device=ids.device)
        noise[:, 0] = ids[S]
        emb = F.embedding(noise.reshape(1, -1), embed_w) * scale          # = upstream _raw_input_embeddings
        pos = torch.cat([torch.arange(smax, device=ids.device), (S[:, None] + torch.arange(BLOCK, device=ids.device)).reshape(-1)])
        h = drafter(target_hidden=feats[None, :smax], noise_embedding=emb, position_ids=pos[None],
                    attention_mask=block_mask(S, smax, torch)[None, None])
        h = h.reshape(k, BLOCK, -1)[:, 1:, :]
        out[i:i + k] = drafter.compute_logits(h, head).argmax(-1)
    return out


def single_block(drafter, embed_w, head, feats, ids, s, scale=1.0):
    """One block exactly as dflash_generate drafts it without a cache: context feats[:s], noise at s..s+15, no mask."""
    import torch
    from torch.nn import functional as F
    noise = torch.full((1, BLOCK), drafter.mask_token_id, dtype=torch.long, device=ids.device)
    noise[0, 0] = ids[s]
    emb = F.embedding(noise, embed_w) * scale
    h = drafter(target_hidden=feats[None, :s], noise_embedding=emb, position_ids=torch.arange(s + BLOCK, device=ids.device)[None])
    return drafter.compute_logits(h[:, 1:, :], head).argmax(-1)[0]


# --------------------------------------------------------------------------------------------------------------- metrics
def gap_counts(arg_p, arg_p0, D0, Dc, n, L):
    """Per block position j=1..JMAX: anchors, output gap, native error, interface gap, total (counts)."""
    import torch
    res = {}
    for j in range(1, JMAX + 1):
        A = L - 1 - n - (j - 1)                     # anchors s in [n, L-1-j]
        if A <= 0:
            res[j] = dict(n=0, out=0, native=0, iface=0, total=0)
            continue
        t = torch.arange(n, n + A, device=arg_p.device) + (j - 1)
        d0, dc = D0[:A, j - 1], Dc[:A, j - 1]
        out = arg_p[t] != arg_p0[t]
        nat = d0 != arg_p0[t]
        ifc = d0 != dc
        tot = dc != arg_p[t]
        assert bool((tot <= (out.int() + nat.int() + ifc.int()).bool()).all()), 'triangle inequality violated'
        res[j] = dict(n=A, out=int(out.sum()), native=int(nat.sum()), iface=int(ifc.sum()), total=int(tot.sum()))
    return res


def accept(D, ref, n, L):
    """Teacher-forced greedy acceptance per anchor: leading block positions whose proposal equals ref[s+j-1]."""
    import torch
    A = L - 1 - n
    s = torch.arange(n, L - 1, device=D.device)
    j = torch.arange(1, BLOCK, device=D.device)
    t = s[:, None] + j[None, :] - 1
    valid = (s[:, None] + j[None, :]) <= (L - 1)
    match = (D == ref[t.clamp(max=L - 1)]) & valid
    return match.int().cumprod(1).sum(1)               # [A]


def replay(acc, acceptance_lengths, n):
    """Compare teacher-forced acceptance at the anchors visited by the recorded decoding with the recorded acceptance."""
    s, rows = n, []
    for k, produced in enumerate(acceptance_lengths):
        if k < len(acceptance_lengths) - 1:             # the last step may be truncated by a stop token or the cap
            rows.append((produced - 1, int(acc[s - n])))
        s += produced
    exact = sum(a == b for a, b in rows)
    return dict(steps=len(rows), exact=exact, rec_accepted=sum(a for a, _ in rows), tf_accepted=sum(b for _, b in rows))


# --------------------------------------------------------------------------------------------------------------- models
def load_target(path, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(X.ROOT / path, dtype=torch.bfloat16, attn_implementation='sdpa',
                                             local_files_only=True).cuda().eval()
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, X.ROOT / adapter, is_trainable=False).merge_and_unload().eval()
    return m


def target_pass(model, ids):
    import torch
    out = model(ids[None], output_hidden_states=True, use_cache=False)
    arg = out.logits[0].argmax(-1)
    feats = torch.cat([out.hidden_states[l + 1][0] for l in X.LAYERS], -1)   # = upstream extract_context_feature
    del out
    return arg, feats


def fc_from(path, expect_sha=None, base_state=None, checks=None):
    """fc of an export. T1 exports hold only fc.weight. L1 maps_full exports hold the whole drafter state (the evaluator
    loads it with load_state_dict(strict=False)); every non-fc tensor must equal the base drafter's, so swapping fc alone is
    identical to the evaluator's load (checked here, recorded in checks)."""
    import torch
    from safetensors.torch import load_file
    p = X.ROOT / path
    digest = X.sha(p)
    if expect_sha and digest != expect_sha:
        raise RuntimeError(f'{p} sha256 {digest} != {expect_sha}')
    w = load_file(str(p))
    others = sorted(k for k in w if k != 'fc.weight')
    if others:
        assert base_state is not None, others[:5]
        same = all(k in base_state and torch.equal(w[k].to(base_state[k].device, base_state[k].dtype), base_state[k]) for k in others)
        assert all(w[k].dtype == base_state[k].dtype for k in others)
        if checks is not None:
            checks[f'{path}: non-fc tensors equal base drafter ({len(others)})'] = bool(same)
        if not same:
            raise RuntimeError(f'{path}: non-fc tensors differ from the base drafter')
    w = w['fc.weight']
    fc = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, device='cuda', dtype=torch.bfloat16)
    with torch.no_grad():
        fc.weight.copy_(w.to('cuda', torch.bfloat16))
    return fc, digest


# --------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['A', 'B'], required=True)
    ap.add_argument('--set', choices=['t1', 'lora'])
    ap.add_argument('--domain', choices=list(X.LORA))
    ap.add_argument('--arms', default='')
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--chunk', type=int, default=96)
    ap.add_argument('--auf', action='store_true', help='Part A t1: measure the Table 22 AUF maps instead of the canonical maps')
    a = ap.parse_args()
    X.guard('preflight_authorized' if a.preflight else ('gaps_authorized' if a.part == 'A' else 'ckpt_gaps_authorized'))
    import torch
    torch.manual_seed(0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(X.UPSTREAM))
    from dflash.model import DFlashDraftModel

    seqdata = X.read(PKG / 'data/sequences.json')
    setting = 't1' if a.part == 'B' else a.set
    if setting == 't1':
        names = [f't1/{t}' for t in X.T1_TASKS]
        p_path, p_adapter, p0_path = X.M8, None, X.M4
    else:
        assert a.domain
        names = [f'lora/{a.domain}']
        p_path, p_adapter, p0_path = X.M4, X.ADAPTERS[a.domain], X.M4
    seqs = []
    for nm in names:
        rows = seqdata['sets'][nm]
        if a.part == 'B':
            rows = rows[0::2]                                  # rows[0::8] of each development file (16 per task)
        if a.preflight:
            rows = rows[:2]
        seqs += [(nm, r) for r in rows]

    t0 = time.time()
    p = load_target(p_path, p_adapter)
    p0 = load_target(p0_path)
    drafter = DFlashDraftModel.from_pretrained(X.ROOT / X.D4, dtype=torch.bfloat16, attn_implementation='sdpa',
                                               local_files_only=True).cuda().eval()
    assert list(drafter.target_layer_ids) == X.LAYERS, drafter.target_layer_ids
    native_fc = drafter.fc
    from dflash.model import _draft_value
    scale = float(_draft_value(drafter.config, 'input_embedding_scale', 1.0))
    embed_w = p0.get_input_embeddings().weight          # Qwen3-4B embedding (= the evaluator's source facade for T1 mapped)
    head = p0.lm_head
    checks = {}
    if setting == 'lora':   # adapters leave embedding/head untouched -> the raw-feature drafter's embedding/head = base's
        checks['lora_embed_equal'] = bool(torch.equal(p.get_input_embeddings().weight, embed_w))
        checks['lora_head_equal'] = bool(torch.equal(p.lm_head.weight, head.weight))
        assert checks['lora_embed_equal'] and checks['lora_head_equal']
    else:                   # the evaluator's T1 facade: assets.embeddings_head(source_model)
        sys.path.insert(0, str(X.PHASE2))
        from assets import embeddings_head
        e, h = embeddings_head(X.ROOT / X.M4)
        checks['facade_embed_equal'] = bool(torch.equal(e.weight, embed_w))
        checks['facade_head_equal'] = bool(torch.equal(h.weight, head.weight))
        assert checks['facade_embed_equal'] and checks['facade_head_equal']
        del e, h

    # configs: name -> (feature source, fc module, info)
    configs = {}
    if a.part == 'A' and setting == 't1' and a.auf:
        fc, d = fc_from(X.T1_AUF)
        configs['auf_table22'] = ('p', fc, dict(fc=X.T1_AUF, sha256=d))
        recorded = None
    elif a.part == 'A' and setting == 't1':
        fc, d = fc_from(X.CANONICAL, X.CANONICAL_SHA)
        configs['mapped_e6_both'] = ('p', fc, dict(fc=X.CANONICAL, sha256=d))
        recorded = 'mapped_e6_both'
    elif a.part == 'A':
        configs['raw'] = ('p', native_fc, dict(fc='native'))
        fc, d = fc_from(X.maps_full(a.domain), base_state=drafter.state_dict(), checks=checks)
        configs['maps_full'] = ('p', fc, dict(fc=X.maps_full(a.domain), sha256=d))
        recorded = 'raw'
    else:
        recorded = None
        fc, d = fc_from(X.CANONICAL, X.CANONICAL_SHA)
        configs['mapped_e6_both'] = ('p', fc, dict(fc=X.CANONICAL, sha256=d))
        for arm in [x for x in a.arms.split(',') if x]:
            cell, orig_sha = X.B_ARMS[arm]
            rel = f'rebuttal/runs/t1_objectives_20261107/runs/{cell}/export/overrides.safetensors'
            fc, d = fc_from(rel, orig_sha)
            configs[f'{arm}/original_final'] = ('p', fc, dict(fc=rel, sha256=d))
            ckdir = X.run_dir(arm, a.preflight) / 'x7_checkpoints'
            for u in (X.CKPTS_PREFLIGHT if a.preflight else X.CKPTS):
                f = ckdir / f'update_{u:04d}_fc.safetensors'
                rel = str(f.relative_to(X.ROOT))
                fc, d = fc_from(rel)
                configs[f'{arm}/u{u:04d}'] = ('p', fc, dict(fc=rel, sha256=d, update=u))
            ex = X.run_dir(arm, a.preflight) / 'export/overrides.safetensors'
            if ex.exists():
                fc, d = fc_from(str(ex.relative_to(X.ROOT)))
                configs[f'{arm}/rerun_final_export'] = ('p', fc, dict(fc=str(ex.relative_to(X.ROOT)), sha256=d))
    print('loaded', round(time.time() - t0, 1), 's;', len(seqs), 'sequences;', len(configs), 'configs', flush=True)

    records, equiv = [], dict(checked=0, agree=0, per_config={})
    raw_dump = {}
    with torch.inference_mode():
        for qi, (nm, r) in enumerate(seqs):
            ids = torch.tensor(r['input_ids'] + r['output_ids'], dtype=torch.long, device='cuda')
            n, L = len(r['input_ids']), ids.shape[0]
            arg_p, F_p = target_pass(p, ids)
            arg_p0, F_p0 = target_pass(p0, ids)
            drafter.fc = native_fc
            D0 = draft_tokens(drafter, embed_w, head, F_p0, ids, n, a.chunk, scale)
            rec = dict(set=nm, id=r['id'], n=n, L=L, anchors=L - 1 - n,
                       text_vs_argmax_p=int((ids[n + 1:] != arg_p[n:L - 1]).sum()),   # numerics check: p's text vs teacher-forced argmax p
                       native=dict(tau_tf_vs_p0=float((1 + accept(D0, arg_p0, n, L).float()).sum()),
                                   tau_tf_vs_p=float((1 + accept(D0, arg_p, n, L).float()).sum())),
                       configs={})
            dump = dict(arg_p=arg_p[n:].int().cpu(), arg_p0=arg_p0[n:].int().cpu(), D0=D0[:, :JMAX].int().cpu())
            for cname, (src, fc, info) in configs.items():
                drafter.fc = fc
                Dc = draft_tokens(drafter, embed_w, head, F_p if src == 'p' else F_p0, ids, n, a.chunk, scale)
                acc = accept(Dc, arg_p, n, L)
                c = dict(gaps=gap_counts(arg_p, arg_p0, D0, Dc, n, L), tau_tf_vs_p=float((1 + acc.float()).sum()))
                if cname == recorded:
                    c['replay'] = replay(acc, r['acceptance_lengths'], n)
                rec['configs'][cname] = c
                if a.part == 'A':
                    dump[cname] = Dc[:, :JMAX].int().cpu()
                if a.preflight:   # batched vs one-block-at-a-time (generation semantics), for native and this config
                    A = L - 1 - n
                    for s in sorted({n, n + A // 3, n + 2 * A // 3, L - 2}):
                        for tag, DD, FF, ff in (('native', D0, F_p0, native_fc), (cname, Dc, F_p if src == 'p' else F_p0, fc)):
                            drafter.fc = ff
                            one = single_block(drafter, embed_w, head, FF, ids, s, scale)
                            eq = (one == DD[s - n])
                            agree = int(eq.sum())
                            equiv['checked'] += BLOCK - 1
                            equiv['agree'] += agree
                            pj = equiv.setdefault('per_j_disagree', [0] * (BLOCK - 1))
                            for jj in torch.nonzero(~eq).flatten().tolist():
                                pj[jj] += 1
                            pc = equiv['per_config'].setdefault(tag, [0, 0])
                            pc[0] += BLOCK - 1
                            pc[1] += agree
            records.append(rec)
            raw_dump[f"{nm}/{r['id']}"] = dump
            del F_p, F_p0
            if qi % 8 == 0:
                print('seq', qi, nm, 'L', L, 'n', n, round(time.time() - t0, 1), 's', flush=True)

    tag = f"part{a.part}_{setting}" + ('_auf' if a.auf else '') + (f'_{a.domain}' if a.domain else '') + (f"_{a.arms.replace(',', '+')}" if a.arms else '')
    tag += f"_preflight_{os.environ.get('SLURM_JOB_ID')}" if a.preflight else ''
    out = PKG / 'results_node' / f'{tag}.json'
    value = dict(part=a.part, setting=setting, domain=a.domain, arms=a.arms, preflight=a.preflight, recorded_config=recorded,
                 configs={k: dict(feature_source=v[0], **v[2]) for k, v in configs.items()}, checks=checks, equivalence=equiv,
                 records=records, seconds=time.time() - t0, job_id=os.environ.get('SLURM_JOB_ID'),
                 gpu=torch.cuda.get_device_name(), peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                 sequences_sha256=X.sha(PKG / 'data/sequences.json'),
                 code_sha256={n: X.sha(PKG / n) for n in ('x7_gaps.py', 'common_x7.py')},
                 upstream_model_sha256=X.sha(X.UPSTREAM / 'dflash/model.py'),
                 versions={m: __import__(m).__version__ for m in ('torch', 'transformers', 'peft')})
    if out.exists():
        raise RuntimeError(f'{out} exists; refusing to overwrite')
    X.write(out, value)
    torch.save(raw_dump, PKG / 'results_node' / f'{tag}_tokens.pt')
    if a.preflight:
        frac = equiv['agree'] / max(1, equiv['checked'])
        print('EQUIVALENCE', equiv, 'fraction', frac, flush=True)
    print('DONE', out, round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
