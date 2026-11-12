#!/usr/bin/env python3
"""S6 (added 2026-11-11, after S1-S5): does fused-only's cross-stream error cancellation break on new inputs?

Hypothesis H (written before running): fused-only maps hide large per-stream errors e_i = W_i h_i - y_i that cancel in
the fusion sum sum_i F_i e_i on the fitting distribution; on new inputs the cancellation weakens.
Measures, per arm (both / fused-only seeds 42-44, per-stream-only seed 42) and split (in-sample, held-out positions,
MATH, GSM8K, Code, Chat; the S3 paired features):
  hidden   = sum_p sum_i ||F_i e_i||^2 / sum_p ||F y||^2      (size of the per-stream error contributions in fused space)
  leak     = sum_p ||sum_i F_i e_i||^2 / sum_p ||F y||^2      (the fused pre-norm error that remains after summing)
  CI       = leak / hidden                                     (1 = no cancellation; << 1 = strong cancellation)
  post-norm relative error per position (what the drafter reads): mean, p90, p99, and the fraction of positions above 0.5.
H is supported if fused-only's CI rises from held-out math positions to Code/Chat by more than Eq. 5's does AND
fused-only's post-norm error (mean or tail) off-distribution exceeds Eq. 5's. Forward passes only.
"""
import json
import os
import sys
import time

DATA_ROOT = os.environ.get('X6_DATA_ROOT', '/tmp/yashas.kotre/spec_decode')   # node09 reads node08's scratch read-only
NODE_PKG = DATA_ROOT + '/rebuttal/runs/x6_eq5_mechanics_20261110'
sys.dont_write_bytecode = True
sys.path.insert(0, NODE_PKG)
import common_x6 as X  # noqa: E402
import features_x6 as FX  # noqa: E402
from s3_errors import load_splits  # noqa: E402


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'needs a Slurm allocation'
    import torch
    from torch.nn import functional as F
    torch.backends.cuda.matmul.allow_tf32 = False
    c = FX.config()
    rec = FX.reconstruction(c).cuda()
    fusion = rec.interface.fusion
    blocks = fusion.chunk(5, 1)
    ds = rec.interface.ds
    _, splits = load_splits(c, False)
    dirs = X.fit_dirs(node_root=DATA_ROOT)
    arms = [('both', s) for s in (42, 43, 44)] + [('fused', s) for s in (42, 43, 44)] + [('perstream', 42)]
    out = dict(split_sizes={k: sum(x.shape[0] for x, _ in v) for k, v in splits.items()}, results={})
    t0 = time.time()
    for arm, s in arms:
        rec.interface.W.data.copy_(FX.load_maps(dirs[(arm, s)]).cuda())
        res = out['results'][f'{arm}_s{s}'] = {}
        with torch.no_grad():
            for name, items in splits.items():
                hidden = leak = ref = 0.0
                post = []
                for x, y in items:
                    xg, yg = x.cuda().float(), y.cuda().float()
                    z = rec.interface.map_features(xg)
                    e = (z - yg).reshape(-1, 5, ds)
                    g = torch.stack([F.linear(e[:, i], blocks[i]) for i in range(5)], 1)   # [n, 5, d]
                    fy = F.linear(yg, fusion)
                    hidden += float(g.square().sum())
                    leak += float(g.sum(1).square().sum())
                    ref += float(fy.square().sum())
                    nz, ny = rec.norm(F.linear(z, fusion)), rec.norm(fy)
                    post.append(((nz - ny).square().sum(-1) / ny.square().sum(-1)).double().cpu())
                p = torch.cat(post)
                res[name] = dict(hidden=hidden / ref, leak=leak / ref, ci=leak / hidden, post_mean=float(p.mean()),
                                 post_p90=float(p.quantile(.9)), post_p99=float(p.quantile(.99)),
                                 post_frac_gt_0_5=float((p > .5).double().mean()), positions=int(p.numel()))
        print('done', arm, s, f'{time.time() - t0:.0f}s', flush=True)
    out['seconds'] = time.time() - t0
    dest = os.path.expanduser('~/spec_decode/rebuttal/x6/s6_cancellation.json')
    if os.path.exists(dest):
        raise RuntimeError(f'{dest} exists')
    with open(dest, 'w') as f:
        json.dump(out, f, indent=1)
    print('S6_DONE', dest, flush=True)


if __name__ == '__main__':
    main()
