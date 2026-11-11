#!/usr/bin/env python3
"""S1: conditioning of the per-stream vs fused (joint) problem on the new target's fitting features. No training.

Data: the canonical T1 fit's 25% positions (paper cache_view on T1o's S2 half cache), new target Qwen3-8B features
h = [h_1..h_5] (5 x 4096) and original Qwen3-4B features y = [y_1..y_5] (5 x 2560). Examples: a fixed random subset of the
16,384 trajectories (random.Random(20261110) permutation, taken in that order until >= MIN_POSITIONS positions; preflight:
16 examples). Weighting = the loss's example-equal weighting: each position weighs 1/(n_positions(example) * n_examples).

All accumulation and eigen-decompositions in FP64 on the GPU (torch.linalg.eigvalsh / eigh, cuSOLVER):
  M     = sum_p w_p x_p x_p^T           (uncentered second moment = the data factor of the Hessian of a bias-free linear map)
  C     = M - mu mu^T                    (centered covariance, for canonical correlations)
  M_P,i = sum_p w_p/(5 (||y_ip||^2+1e-6)) h_ip h_ip^T     (exact data factor of the per-stream term's Hessian, stream i)
  M_C   = sum_p w_p * d/(||F y_p||^2 ||N(F y_p)||^2) x_p x_p^T  (Gauss-Newton data factor of the fused term at the target,
          ignoring the RMSNorm projection; d = 2560)
Reported: lambda_max, lambda_min, condition number, entropy effective rank, counts below 1e-4/1e-6/1e-8 of lambda_max;
interlacing lambda_min(M) <= min_i lambda_min(M_ii); joint eigenvalues below min_i lambda_min(M_ii); adjacent-stream
canonical correlations (ridge 1e-6 * mean eigenvalue of each block) and linear predictability R^2 of h_{i+1} from h_i.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6 as X  # noqa: E402
import features_x6 as FX  # noqa: E402

MIN_POSITIONS = 250_000
THRESHOLDS = (1e-4, 1e-6, 1e-8)


def spectrum_stats(ev, label):
    import torch
    ev = ev.double().cpu()
    lmax, lmin = float(ev.max()), float(ev.min())
    pos = ev.clamp_min(0)
    p = pos / pos.sum()
    h = float(-(p[p > 0] * p[p > 0].log()).sum())
    out = dict(label=label, dim=int(ev.numel()), lambda_max=lmax, lambda_min=lmin,
               condition=(lmax / lmin) if lmin > 0 else float('inf'), negative_eigenvalues=int((ev < 0).sum()),
               effective_rank_entropy=math.exp(h), trace=float(ev.sum()))
    for t in THRESHOLDS:
        out[f'count_below_{t:g}_lmax'] = int((ev < t * lmax).sum())
    qs = torch.tensor([0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0], dtype=torch.float64)
    out['quantiles'] = {f'{float(q):g}': float(v) for q, v in zip(qs, torch.quantile(ev, qs))}
    return out


def inv_sqrt(a, ridge):
    import torch
    ev, vec = torch.linalg.eigh(a)
    ev = ev.clamp_min(0) + ridge
    return (vec * ev.rsqrt()) @ vec.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    X.guard('preflight_authorized' if a.preflight else 's1_authorized')
    if not a.preflight:
        X.require_release('s1_release.json', X.stage_contract('s1'))
    X.T.verify_pins('fit')
    X.provenance('s1' + ('_preflight' if a.preflight else ''))
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = 'cuda'
    c = FX.config()
    cache = FX.quarter(c)
    rec = FX.reconstruction(c)
    fusion = rec.interface.fusion.double()          # (2560, 12800)
    gain, eps = rec.gain.double(), rec.eps
    order = list(range(X.T.N_ALL))
    random.Random(20261110).shuffle(order)
    if a.preflight:
        chosen = order[:16]
    else:
        chosen, total = [], 0
        for i in order:   # quarter count per span = (span+3)//4 (mse25 sampling.select_positions); asserted at load
            r = cache.rows[i]
            pl = int(r['length']) - int(r['response_length'])
            chosen.append(i)
            total += (pl + 3) // 4 + (int(r['response_length']) + 3) // 4
            if total >= MIN_POSITIONS:
                break
    E = len(chosen)
    D, DS, d = 20480, 12800, 2560
    M = torch.zeros(D, D, dtype=torch.float64, device=dev)
    MC = torch.zeros(D, D, dtype=torch.float64, device=dev)
    MP = torch.zeros(5, 4096, 4096, dtype=torch.float64, device=dev)
    mu = torch.zeros(D, dtype=torch.float64, device=dev)
    wsum = 0.0
    npos = 0
    t0 = time.time()
    buf_x, buf_w, buf_y = [], [], []

    def flush():
        nonlocal buf_x, buf_w, buf_y
        if not buf_x:
            return
        x = torch.cat(buf_x).to(dev).double()
        y = torch.cat(buf_y).to(dev).double()
        w = torch.cat(buf_w).to(dev).double()
        M.addmm_((x * w[:, None]).T, x)
        mu.add_((x * w[:, None]).sum(0))
        fy = y @ fusion.T                                             # (n, 2560) fused pre-norm target
        nfy = fy * torch.rsqrt(fy.square().mean(-1, keepdim=True) + eps) * gain
        wc = w * d / (fy.square().sum(-1) * nfy.square().sum(-1))
        MC.addmm_((x * wc[:, None]).T, x)
        hs, ys = x.view(-1, 5, 4096), y.view(-1, 5, d)
        for i in range(5):
            wp = w / (5 * (ys[:, i].square().sum(-1) + 1e-6))
            MP[i].addmm_((hs[:, i] * wp[:, None]).T, hs[:, i])
        buf_x, buf_w, buf_y = [], [], []

    rows = 0
    for k, i in enumerate(chosen):
        row = cache.load(i)
        x, y = row['paired_target'], row['paired_source']
        n = x.shape[0]
        r = cache.rows[i]
        assert n == (int(r['length']) - int(r['response_length']) + 3) // 4 + (int(r['response_length']) + 3) // 4
        assert x.shape[1] == D and y.shape[1] == DS and n == len(row['positions'])
        buf_x.append(x)
        buf_y.append(y)
        buf_w.append(torch.full((n,), 1.0 / (n * E), dtype=torch.float64))
        wsum += 1.0 / E
        npos += n
        rows += n
        if rows >= 8192:
            flush()
            rows = 0
        if k % 100 == 0:
            print(f'S1 {k}/{E} examples {npos} positions {time.time() - t0:.0f}s', flush=True)
    flush()
    torch.cuda.synchronize()
    accumulate_seconds = time.time() - t0
    assert abs(wsum - 1.0) < 1e-9
    out = dict(examples=E, positions=npos, example_indices=chosen, accumulate_seconds=accumulate_seconds,
               weighting='example-equal (1/(n_pos*n_examples)) as in Reconstruction.forward', dtype='float64',
               preflight=a.preflight)
    t1 = time.time()
    C = M - torch.outer(mu, mu)
    blocks = [slice(4096 * i, 4096 * (i + 1)) for i in range(5)]
    res = {}
    jm = torch.linalg.eigvalsh(M).cpu()
    sm = [torch.linalg.eigvalsh(M[b, b]).cpu() for b in blocks]
    res['joint_M'] = spectrum_stats(jm, 'joint uncentered second moment Sigma_X (20480)')
    res['streams_M'] = [spectrum_stats(e, f'stream {i + 1} Sigma_h{i + 1} (4096)') for i, e in enumerate(sm)]
    res['joint_C'] = spectrum_stats(torch.linalg.eigvalsh(C), 'joint centered covariance (20480)')
    res['streams_C'] = [spectrum_stats(torch.linalg.eigvalsh(C[b, b]), f'stream {i + 1} centered (4096)')
                        for i, b in enumerate(blocks)]
    res['joint_fused_curvature'] = spectrum_stats(torch.linalg.eigvalsh(MC), 'fused-term GN data factor (20480)')
    res['streams_perstream_curvature'] = [spectrum_stats(torch.linalg.eigvalsh(MP[i]), f'per-stream-term data factor, stream {i + 1}')
                                          for i in range(5)]
    min_stream = min(s['lambda_min'] for s in res['streams_M'])
    res['interlacing'] = dict(lambda_min_joint=res['joint_M']['lambda_min'], min_i_lambda_min_stream=min_stream,
                              holds=res['joint_M']['lambda_min'] <= min_stream * (1 + 1e-9),
                              ratio_joint_over_stream=res['joint_M']['lambda_min'] / min_stream if min_stream > 0 else None,
                              joint_eigenvalues_below_min_stream_lambda_min=int((jm < min_stream).sum()))
    for t in THRESHOLDS:
        res['interlacing'][f'joint_count_below_{t:g}_own_lmax'] = res['joint_M'][f'count_below_{t:g}_lmax']
        res['interlacing'][f'sum_streams_count_below_{t:g}_own_lmax'] = sum(s[f'count_below_{t:g}_lmax'] for s in res['streams_M'])
        res['interlacing'][f'joint_count_below_{t:g}_joint_lmax_vs_streams_below_same_absolute'] = dict(
            joint=res['joint_M'][f'count_below_{t:g}_lmax'],
            streams=sum(int((e < t * res['joint_M']['lambda_max']).sum()) for e in sm))
    cca = []
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]
    for i, j in pairs:
        Cii, Cjj, Cij = C[blocks[i], blocks[i]], C[blocks[j], blocks[j]], C[blocks[i], blocks[j]]
        ri, rj = 1e-6 * float(Cii.trace()) / 4096, 1e-6 * float(Cjj.trace()) / 4096
        K = inv_sqrt(Cii, ri) @ Cij @ inv_sqrt(Cjj, rj)
        s = torch.linalg.svdvals(K).cpu()
        # linear predictability of h_j from h_i: R^2 = 1 - tr(Cjj - Cji Cii^-1 Cij)/tr(Cjj)
        sol = torch.linalg.solve(Cii + ri * torch.eye(4096, dtype=Cii.dtype, device=dev), Cij)
        r2 = 1 - float((Cjj - Cij.T @ sol).trace()) / float(Cjj.trace())
        cca.append(dict(streams=[i + 1, j + 1], top10=[float(v) for v in s[:10]], median=float(s.median()),
                        mean=float(s.mean()), count_ge_0_99=int((s >= .99).sum()), count_ge_0_9=int((s >= .9).sum()),
                        count_ge_0_5=int((s >= .5).sum()), ridge=[ri, rj], linear_r2_next_from_prev=r2))
    res['canonical_correlations'] = cca
    out.update(results=res, eigen_seconds=time.time() - t1, gpu=torch.cuda.get_device_name())
    dest = PKG / ('validation_s1' if a.preflight else 's1') / 's1_spectra.json'
    X.write(dest, out)
    print('S1_DONE', dest, json.dumps(res['interlacing']), flush=True)


if __name__ == '__main__':
    main()
