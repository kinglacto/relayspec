#!/usr/bin/env python3
"""S3 errors + S2 identifiability (forward passes only, 1 GPU).

For each fit (both / fused-only x seeds 42/43/44 and the S5 fits at 2,048 / 4,096 trajectories; per-stream-only seed 42;
seed 42 = the released T1o E6 runs, read-only) the two Eq. 5 terms
(features_x6.eq5_terms = interfaces.Reconstruction.forward's expressions, the paper Reconstruction module with the frozen
fusion and drafter hidden_norm) are evaluated on:
  insample   : the 25% training positions of 256 fitting trajectories (random.Random(20261111).sample(range(16384), 256))
  traj_ge4096: the 25% positions of 256 trajectories from rows 4096..16383 (held out for the S5 fits; in-sample for 16k)
  insample_lt2048: the 25% positions of 128 trajectories from rows 0..2047 (in-sample for every fit)
  heldout_pos: the other half-cache positions of the same 256 trajectories (50% positions minus the 25% training
               positions: same sequences, positions never used by any fit)
  math, gsm, code, chat : S3-captured paired features on the Qwen3-8B outputs for the T1 confirmation prompts
Reduction = Reconstruction.forward's: mean over an example's positions, then mean over examples (per stream and fused).

Identifiability (per arm, seed pairs): relative Frobenius distance of the maps ||W^a_i - W^b_i|| / ||W^a_i|| per stream,
of the merged blocks F_i W_i, and pooled relative distances of the stream outputs W_i h_i, the fused pre-norm output
sum_i F_i W_i h_i, and the post-RMSNorm fused output N(.) (what the drafter reads), on heldout_pos and the S3 splits.
"""
import argparse
import itertools
import random
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6 as X  # noqa: E402
import features_x6 as FX  # noqa: E402

N_EXAMPLES = 256


def load_splits(c, preflight):
    import torch
    sampling = FX.mse25_sampling()
    q, h = FX.quarter(c), FX.half(c)
    k = 4 if preflight else N_EXAMPLES
    chosen = sorted(random.Random(20261111).sample(range(X.T.N_ALL), k))
    traj = sorted(random.Random(20261112).sample(range(4096, X.T.N_ALL), k))
    small = sorted(random.Random(20261113).sample(range(2048), k // 2))
    splits = {'insample': [], 'heldout_pos': [], 'traj_ge4096': [], 'insample_lt2048': []}
    for i in traj:
        qr = q.load(i)
        splits['traj_ge4096'].append((qr['paired_target'].clone(), qr['paired_source'].clone()))
    for i in small:
        qr = q.load(i)
        splits['insample_lt2048'].append((qr['paired_target'].clone(), qr['paired_source'].clone()))
    for i in chosen:
        qr = q.load(i)
        splits['insample'].append((qr['paired_target'].clone(), qr['paired_source'].clone()))
        hr = h.load(i)
        quarter = set(sampling.select_positions(hr['token_hash'], hr['prompt_length'], hr['sequence_length'], 'prompt_response'))
        assert quarter == set(qr['positions']) and quarter <= set(hr['positions'])
        keep = [k for k, p in enumerate(hr['positions']) if p not in quarter]
        splits['heldout_pos'].append((hr['paired_target'][keep].clone(), hr['paired_source'][keep].clone()))
    root = PKG / ('validation_s3' if preflight else 's3') / 'features'
    for task in ('math', 'gsm', 'code', 'chat'):
        splits[task] = []
        for f in sorted((root / task).glob('*.pt')):
            r = torch.load(f, weights_only=True)
            assert r['contract_sha256'] == X.T.CONFIG_REVISION and len(r['positions']) == r['paired_target'].shape[0]
            splits[task].append((r['paired_target'], r['paired_source']))
    return dict(insample=chosen, traj_ge4096=traj, insample_lt2048=small), splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    X.guard('preflight_authorized' if a.preflight else 's3_eval_authorized')
    if not a.preflight:
        X.require_release('s3_eval_release.json', X.stage_contract('s3_eval'))
    X.T.verify_pins('fit')
    X.provenance('s3_eval' + ('_preflight' if a.preflight else ''))
    import torch
    from torch.nn import functional as F
    torch.backends.cuda.matmul.allow_tf32 = False
    c = FX.config()
    rec = FX.reconstruction(c).cuda()
    fusion = rec.interface.fusion
    blocks = fusion.chunk(5, 1)
    chosen, splits = load_splits(c, a.preflight)
    dirs = X.fit_dirs()
    groups = {'both': (42,) if a.preflight else (42, 43, 44, 'n2048', 'n4096'),
              'fused': (42,) if a.preflight else (42, 43, 44, 'n2048', 'n4096'),
              'perstream': (42,)}
    out = dict(preflight=a.preflight, examples=chosen, split_sizes={k: dict(examples=len(v), positions=sum(x.shape[0] for x, _ in v))
                                                                    for k, v in splits.items()}, fits={}, identifiability={})
    t0 = time.time()
    for arm, seeds_all in groups.items():
        maps = {}
        for s in seeds_all:
            d = dirs[(arm, s)]
            summary = X.read(d / 'summary.json')
            n_upd = 6144 if isinstance(s, int) else int(s[1:]) * 3 // 8
            assert summary['complete'] and summary['updates'] == n_upd and not summary['preflight_only']
            maps[s] = FX.load_maps(d).cuda()
            out['fits'][f'{arm}_s{s}'] = dict(run_dir=str(d), map_fro=[float(w.norm()) for w in maps[s]],
                                              merged_fro=[float((b @ w).norm()) for b, w in zip(blocks, maps[s])], splits={})
        for s in seeds_all:
            rec.interface.W.data.copy_(maps[s])
            fit = out['fits'][f'{arm}_s{s}']
            with torch.no_grad():
                for name, items in splits.items():
                    ex_layer, ex_ctx, pooled_num, pooled_den = [], [], torch.zeros(5, dtype=torch.float64), torch.zeros(5, dtype=torch.float64)
                    for x, y in items:
                        xg, yg = x.cuda().float(), y.cuda().float()
                        layer, ctx = FX.eq5_terms(rec, xg, yg)
                        ex_layer.append(layer.mean(0).double().cpu())
                        ex_ctx.append(float(ctx.mean()))
                    L = torch.stack(ex_layer)
                    fit['splits'][name] = dict(per_stream=[float(v) for v in L.mean(0)], per_stream_mean=float(L.mean()),
                                               fused=float(torch.tensor(ex_ctx).mean()), examples=len(items))
        pairs = list(itertools.combinations([s for s in seeds_all if isinstance(s, int)], 2))
        ident = out['identifiability'][arm] = dict(pairs={})
        for sa, sb in pairs:
            wa, wb = maps[sa], maps[sb]
            p = dict(map_rel=[float((wa[i] - wb[i]).norm() / wa[i].norm()) for i in range(5)],
                     merged_rel=[float((blocks[i] @ (wa[i] - wb[i])).norm() / (blocks[i] @ wa[i]).norm()) for i in range(5)],
                     outputs={})
            with torch.no_grad():
                for name, items in splits.items():
                    if name in ('insample', 'traj_ge4096', 'insample_lt2048'):
                        continue
                    acc = {k: torch.zeros(2, dtype=torch.float64) for k in ('stream', 'fused_pre', 'fused_post')}
                    acc_s = torch.zeros(5, 2, dtype=torch.float64)
                    for x, _ in items:
                        xg = x.cuda().float()
                        rec.interface.W.data.copy_(wa)
                        za = rec.interface.map_features(xg)
                        rec.interface.W.data.copy_(wb)
                        zb = rec.interface.map_features(xg)
                        fa, fb = F.linear(za, fusion), F.linear(zb, fusion)
                        na, nb = rec.norm(fa), rec.norm(fb)
                        sa_, sb_ = za.view(-1, 5, 2560), zb.view(-1, 5, 2560)
                        acc_s[:, 0] += (sa_ - sb_).square().sum((0, 2)).double().cpu()
                        acc_s[:, 1] += sa_.square().sum((0, 2)).double().cpu()
                        acc['fused_pre'] += torch.tensor([float((fa - fb).square().sum()), float(fa.square().sum())], dtype=torch.float64)
                        acc['fused_post'] += torch.tensor([float((na - nb).square().sum()), float(na.square().sum())], dtype=torch.float64)
                    p['outputs'][name] = dict(stream_rel=[float((acc_s[i, 0] / acc_s[i, 1]).sqrt()) for i in range(5)],
                                              fused_pre_rel=float((acc['fused_pre'][0] / acc['fused_pre'][1]).sqrt()),
                                              fused_post_rel=float((acc['fused_post'][0] / acc['fused_post'][1]).sqrt()))
            ident['pairs'][f'{sa}-{sb}'] = p
        print('S3 arm done', arm, f'{time.time() - t0:.0f}s', flush=True)
        del maps
    out['seconds'] = time.time() - t0
    dest = PKG / ('validation_s3' if a.preflight else 's3') / 's3_errors.json'
    X.write(dest, out)
    print('S3_EVAL_DONE', dest, flush=True)


if __name__ == '__main__':
    main()
