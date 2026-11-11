#!/usr/bin/env python3
"""S4: where do the per-stream-only spikes come from? (CPU job on node08; reads the S4 rerun's per-position shards.)

The S4 rerun is e6_perstream at seed 42 through the paper loop (fit_x6.py, arm s4_perstream_s42), stopped after the
first 2,048 updates, recording for every supervised position p and stream i (both ranks, detached, after the loss):
||y_i||^2, ||W_i h_i - y_i||^2, ||h_i||^2, the fused-context error, ||F y||^2 and ||F z||^2.

Definitions (fixed before the rerun):
  e_pi   = ||W_i h_i - y_i||^2 / (||y_i||^2 + 1e-6)                  (interfaces.relative_mse)
  c_p    = e_p,mean-over-streams / (n_micro * n_examples_per_micro * npos(example))   so that sum_p c_p = rank-0 update loss
  g_pi   = 2 ||W_i h_i - y_i|| ||h_i|| / (||y_i||^2 + 1e-6) / (5 * 4 * npos)           exact Frobenius norm of position p's
           rank-one contribution to the gradient of the rank-0 update loss w.r.t. W_i
  spike  = rank-0 update loss > 2 x median of the previous 100 updates, update index >= 400 (as in the notes / S2)
Reported: reproduction of the reference e6_perstream run (seed 42) over the same updates; for spike vs non-spike updates
the share of the update loss carried by the top-1 / top-10 positions, the ||y_i|| and ||h_i|| percentiles (population =
every logged position-stream pair) of the top contributors, their token types; counterfactual spike counts when the
bottom-1% ||y_i|| position-streams (or the top-1% ||h_i|| ones) are removed from every update's loss.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6 as X  # noqa: E402
import features_x6 as FX  # noqa: E402

ARM = 's4_perstream_s42'


def spikes(loss, start=400, window=100, factor=2.0):
    import numpy as np
    out, ratios = [], []
    for k in range(start, len(loss)):
        med = float(np.median(loss[k - window:k]))
        ratios.append(loss[k] / med)
        if loss[k] > factor * med:
            out.append(k)
    return out, ratios


def token_type(tok, tid, pos, prompt_length):
    region = 'prompt' if pos < prompt_length else 'response'
    if pos == 0:
        return region, 'position_0'
    if tid >= 151643:
        return region, 'special'
    s = tok.decode([tid])
    st = s.strip()
    if not st:
        return region, 'newline' if '\n' in s else 'whitespace'
    if st.isdigit():
        return region, 'digit'
    if st.isalpha():
        return region, 'word'
    if all(not ch.isalnum() for ch in st):
        return region, 'punct_symbol'
    return region, 'mixed'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    X.guard('preflight_authorized' if a.preflight else 's4_analysis_authorized')
    if not a.preflight:
        X.require_release('s4_analysis_release.json', X.stage_contract('s4_analysis'))
    X.provenance('s4_analysis' + ('_preflight' if a.preflight else ''))
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    common, _ = FX.phase2()
    sampling = FX.mse25_sampling()
    c = FX.config()
    rows = common.read(common.path(c['cohort_manifest']))['rows']
    run = X.run_dir(ARM, a.preflight)
    recs = {}
    for rank in (0, 1):
        items = []
        for f in sorted((run / 's4').glob(f's4_rank{rank}_shard*.pt')):
            items.extend(torch.load(f, weights_only=False))
        assert [it['call'] for it in items] == list(range(len(items))), f'rank {rank}: calls not contiguous'
        recs[rank] = items
    n_calls = len(recs[0])
    assert n_calls == len(recs[1]) and n_calls % 2 == 0
    U = n_calls // 2
    # per-micro loss recomputed from positions; compare with the run's own instrumentation (rank 0 terms)
    inst = X.read(next(run.glob('instrumentation_*.json')))
    logged = np.array(inst['eq5_terms']['values'])[:, 0]
    pos_rows = []      # rank, update, micro, example slot, global index, k (position slot), npos
    E, Y, H, CTX = [], [], [], []
    micro_loss = {0: np.zeros(n_calls), 1: np.zeros(n_calls)}
    for rank in (0, 1):
        for it in recs[rank]:
            ysq, rsq, hsq = it['ysq'].double().numpy(), it['rsq'].double().numpy(), it['hsq'].double().numpy()
            e = rsq / (ysq + 1e-6)
            start = 0
            per_ex = []
            for slot, n in enumerate(it['npos']):
                per_ex.append(e[start:start + n].mean(1).mean())
                for k in range(n):
                    pos_rows.append((rank, it['call'] // 2, it['call'] % 2, slot, it['idx'][slot], k, n))
                start += n
            micro_loss[rank][it['call']] = float(np.mean(per_ex))
            E.append(e), Y.append(np.sqrt(ysq)), H.append(np.sqrt(hsq)), CTX.append(it['ctx'].double().numpy())
    E, Y, H = np.concatenate(E), np.concatenate(Y), np.concatenate(H)
    P = np.array(pos_rows, dtype=np.int64)
    recompute_err = float(np.max(np.abs(micro_loss[0] - logged[:n_calls]) / np.abs(logged[:n_calls])))
    upd_loss0 = micro_loss[0].reshape(U, 2).mean(1)
    upd_loss_all = (micro_loss[0].reshape(U, 2) + micro_loss[1].reshape(U, 2)).mean(1) / 2
    out = dict(preflight=a.preflight, updates=U, positions_logged=int(len(P)), recompute_vs_logged_max_rel=recompute_err)
    # reproduction of the reference T1o e6_perstream run (seed 42)
    ref_dir = X.fit_dirs()[('perstream', 42)]
    ref = np.array(X.read(next(ref_dir.glob('instrumentation_*.json')))['eq5_terms']['values'])[:, 0]
    ref_upd = ref.reshape(-1, 2).mean(1)
    rel = np.abs(upd_loss0 - ref_upd[:U]) / np.abs(ref_upd[:U])
    out['reproduction'] = dict(first_update_loss=float(upd_loss0[0]), reference_first_update_loss=float(ref_upd[0]),
                               first_update_rel_diff=float(rel[0]), max_rel_diff_first10=float(rel[:10].max()),
                               max_rel_diff_first100=float(rel[:min(100, U)].max()), median_rel_diff_all=float(np.median(rel)))
    if U <= 400:
        X.write(PKG / 'validation_s4' / 's4_attribution.json', out)
        print('S4_PREFLIGHT_DONE', json.dumps(out), flush=True)
        return
    sp0, ratio0 = spikes(upd_loss0)
    sp_ref, _ = spikes(ref_upd[:U])
    sp_all, _ = spikes(upd_loss_all)
    out['spikes'] = dict(rank0=sp0, reference_same_updates=sp_ref, overlap_with_reference=sorted(set(sp0) & set(sp_ref)),
                         global_8_examples=sp_all, largest_jump_rank0=float(max(ratio0)))
    # per position contributions to the rank-0 update loss
    r0 = P[:, 0] == 0
    npos = P[:, 6].astype(np.float64)
    c_p = E.mean(1) / (2 * 2 * npos)
    g_pi = 2 * np.sqrt(E) * H / np.maximum(Y, 1e-30) / (5 * 4 * npos[:, None])     # ||r|| ||h|| / ||y||^2 = sqrt(e) ||h|| / ||y||
    y_pct = {i: np.percentile(Y[:, i], [1, 10, 50]) for i in range(5)}
    h_pct = {i: np.percentile(H[:, i], [50, 90, 99]) for i in range(5)}
    out['population'] = dict(y_norm_p1_p10_p50=[list(map(float, y_pct[i])) for i in range(5)],
                             h_norm_p50_p90_p99=[list(map(float, h_pct[i])) for i in range(5)])
    upd = P[:, 1]
    order = np.argsort(upd[r0], kind='stable')
    idx0 = np.nonzero(r0)[0][order]
    bounds = np.searchsorted(upd[idx0], np.arange(U + 1))
    spike_set = set(sp0)
    nonspike = [u for u in range(400, U) if u not in spike_set and (u - 1) not in spike_set]
    tok = AutoTokenizer.from_pretrained(common.path(c['target_model']), local_files_only=True)
    tokens_cache = {}

    def tokinfo(gidx, k):
        if gidx not in tokens_cache:
            saved = common.read(common.path(rows[gidx]['tokens_file']))
            ids, pl = saved['full_ids'], saved['prompt_length']
            pos = sampling.select_positions(common.digest(ids), pl, len(ids), 'prompt_response')
            tokens_cache[gidx] = (ids, pl, pos)
        ids, pl, pos = tokens_cache[gidx]
        p = pos[k]
        return token_type(tok, ids[p], p, pl) + (p, tok.decode([ids[p]]))

    def update_stats(u, top=10, with_tokens=False):
        sel = idx0[bounds[u]:bounds[u + 1]]
        cu = c_p[sel]
        tot = cu.sum()
        o = np.argsort(-cu)
        res = dict(update=u, loss=float(upd_loss0[u]), recomputed=float(tot), top1_share=float(cu[o[0]] / tot),
                   top10_share=float(cu[o[:top]].sum() / tot), positions=int(len(sel)))
        # stream-level: which (position, stream) pairs carry the loss
        ce = E[sel] / (2 * 2 * npos[sel, None] * 5)
        flat = np.argsort(-ce, axis=None)[:top]
        pr, st = np.unravel_index(flat, ce.shape)
        res['top_pairs_share'] = float(ce[pr, st].sum() / tot)
        res['top_pairs_y_below_p1'] = float(np.mean([Y[sel[p], s] < y_pct[s][0] for p, s in zip(pr, st)]))
        res['top_pairs_y_below_p10'] = float(np.mean([Y[sel[p], s] < y_pct[s][1] for p, s in zip(pr, st)]))
        res['top_pairs_h_above_p99'] = float(np.mean([H[sel[p], s] > h_pct[s][2] for p, s in zip(pr, st)]))
        res['top_pairs_streams'] = [int(s) + 1 for s in st]
        gs = g_pi[sel]
        res['grad_top10_share'] = float(np.sort(gs, axis=None)[::-1][:top].sum() / gs.sum())
        if with_tokens:
            res['top_pairs_tokens'] = [dict(stream=int(s) + 1, rel_err=float(E[sel[p], s]), y_norm=float(Y[sel[p], s]),
                                            h_norm=float(H[sel[p], s]), example=int(P[sel[p], 4]), npos=int(P[sel[p], 6]),
                                            **dict(zip(('region', 'type', 'position', 'text'), tokinfo(int(P[sel[p], 4]), int(P[sel[p], 5])))))
                                       for p, s in zip(pr, st)]
        return res

    spike_stats = [update_stats(u, with_tokens=True) for u in sp0]
    rng = np.random.default_rng(20261110)
    ns_sample = sorted(rng.choice(nonspike, size=min(200, len(nonspike)), replace=False).tolist())
    ns_stats = [update_stats(u, with_tokens=True) for u in ns_sample]

    def summarize(stats):
        keys = ('top1_share', 'top10_share', 'top_pairs_share', 'top_pairs_y_below_p1', 'top_pairs_y_below_p10',
                'top_pairs_h_above_p99', 'grad_top10_share')
        return {k: dict(median=float(np.median([s[k] for s in stats])), mean=float(np.mean([s[k] for s in stats])))
                for k in keys} | dict(n=len(stats))

    out['spike_updates'] = spike_stats
    out['summary_spike'] = summarize(spike_stats) if spike_stats else None
    out['summary_nonspike_sample'] = summarize(ns_stats)
    for name, stats in (('spike', spike_stats), ('nonspike', ns_stats)):
        cnt = collections.Counter()
        for s in stats:
            for t in s['top_pairs_tokens']:
                cnt[f"{t['region']}:{t['type']}"] += 1
        out[f'token_types_top_pairs_{name}'] = dict(cnt)
    # population token-type distribution (rank-0 positions, 20,000 random)
    sample = rng.choice(idx0, size=min(20000, len(idx0)), replace=False)
    pop = collections.Counter()
    for j in sample:
        info = tokinfo(int(P[j, 4]), int(P[j, 5]))
        pop[f'{info[0]}:{info[1]}'] += 1
    out['token_types_population_sample'] = dict(pop)
    # counterfactuals: remove bottom-1% ||y_i|| pairs / top-1% ||h_i|| pairs from every rank-0 loss, recount spikes
    for name, keep in (('drop_y_below_p1', np.stack([Y[:, i] >= y_pct[i][0] for i in range(5)], 1)),
                       ('drop_h_above_p99', np.stack([H[:, i] <= h_pct[i][2] for i in range(5)], 1)),
                       ('drop_rel_err_above_p99_9', E <= np.percentile(E, 99.9))):
        cf = np.zeros(U)
        Ek = np.where(keep, E, 0.0).mean(1) / (2 * 2 * npos)
        np.add.at(cf, upd[r0], Ek[r0])
        s_cf, r_cf = spikes(cf)
        out[f'counterfactual_{name}'] = dict(spikes=len(s_cf), largest_jump=float(max(r_cf)), spike_updates=s_cf,
                                             removed_fraction=float(1 - keep.mean()))
    # relation of the per-position relative error with target norm (rank-0, all positions, per stream)
    out['corr_logerr_logy'] = [float(np.corrcoef(np.log(E[r0, i] + 1e-12), np.log(Y[r0, i]))[0, 1]) for i in range(5)]
    grad = np.array(inst['grad_norm']['values'])[:, 0][:U]
    out['grad_norm_spike_vs_nonspike'] = dict(spike_median=float(np.median(grad[sp0])) if sp0 else None,
                                              nonspike_median=float(np.median(grad[nonspike])))
    X.write(PKG / 's4' / 's4_attribution.json', out)
    print('S4_DONE', json.dumps({k: out[k] for k in ('reproduction', 'summary_spike', 'summary_nonspike_sample')}), flush=True)


if __name__ == '__main__':
    main()
