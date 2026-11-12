#!/usr/bin/env python3
"""X6B Task A (README A3, pre-registered 2026-11-11 18:29 IST): does the per-stream term keep the map scale in check?

Forward passes only, 1 GPU, node08 (X6 fits, T1o fits and S3 features live there). For each map set W (5 x ds x dt):
  norms : ||W_i||_F, ||F_i W_i||_F per stream (F_i = i-th 2560x2560 block of the frozen fusion)
  per position on each split, z = sum_i F_i W_i h_i (pre-RMSNorm fused vector), f = F y (original target's fused vector):
          r = ||z|| / ||f||, cos(z, f), pre-norm relative error e = ||z - f||^2 / ||f||^2 = (r - 1)^2 + 2 r (1 - cos)
          [scale part + direction part, exact], post-RMSNorm relative error (the drafter input, Reconstruction.norm);
          per stream: r_i = ||W_i h_i|| / ||y_i||, cos_i, the same split.
  reference maps: weighted least squares per stream on the `insample` positions (per-stream-term weights
          1/(n_pos(example) * (||y_i||^2 + 1e-6)), FP64, ridge 1e-6 * tr(A)/d), and the seed-42 Xavier init.

  x6b_scale.py final            -> every existing X6 fit (both/fused s42-44, perstream s42, both/fused n2048/n4096)
  x6b_scale.py dyn <run_dir>... -> every <run_dir>/x6b_checkpoints/update_*_maps.pt (Task B hooked fits)
Writes ~/spec_decode/rebuttal/x6b/x6b_scale_<mode>_<job>.json (never overwrites).
"""
import json
import os
import sys
import time
from pathlib import Path

DATA_ROOT = os.environ.get('X6_DATA_ROOT', '/tmp/yashas.kotre/spec_decode')
NODE_PKG = DATA_ROOT + '/rebuttal/runs/x6_eq5_mechanics_20261110'
sys.dont_write_bytecode = True
sys.path.insert(0, NODE_PKG)
import common_x6 as X  # noqa: E402
import features_x6 as FX  # noqa: E402
from s3_errors import load_splits  # noqa: E402

EVAL_SPLITS = ('heldout_pos', 'math', 'gsm', 'code', 'chat')
QS = (0.01, 0.1, 0.5, 0.9, 0.99)


def summary(t):
    import torch
    t = t.double()
    q = torch.quantile(t, torch.tensor(QS, dtype=torch.float64))
    return dict(mean=float(t.mean()), **{f'p{int(round(p * 100))}': float(v) for p, v in zip(QS, q)})


def measure(rec, blocks, maps, splits, names=EVAL_SPLITS):
    import torch
    from torch.nn import functional as F
    ds = rec.interface.ds
    out = dict(map_fro=[float(w.norm()) for w in maps], merged_fro=[float((b @ w).norm()) for b, w in zip(blocks, maps)],
               splits={})
    rec.interface.W.data.copy_(maps)
    fusion = rec.interface.fusion
    with torch.no_grad():
        for name in names:
            acc = {k: [] for k in ('r', 'cos', 'scale', 'dir', 'pre', 'post')}
            sacc = {k: [] for k in ('r', 'cos', 'scale', 'dir', 'err')}
            for x, y in splits[name]:
                xg, yg = x.cuda().float(), y.cuda().float()
                zs = rec.interface.map_features(xg)
                z, f = F.linear(zs, fusion), F.linear(yg, fusion)
                nz, nf = z.norm(dim=-1), f.norm(dim=-1)
                r = nz / nf
                cos = (z * f).sum(-1) / (nz * nf)
                acc['r'].append(r); acc['cos'].append(cos)
                acc['scale'].append((r - 1).square()); acc['dir'].append(2 * r * (1 - cos))
                acc['pre'].append((z - f).square().sum(-1) / f.square().sum(-1))
                a, b = rec.norm(z), rec.norm(f)
                acc['post'].append((a - b).square().sum(-1) / b.square().sum(-1))
                s, t = zs.view(-1, 5, ds), yg.view(-1, 5, ds)
                ns, nt = s.norm(dim=-1), t.norm(dim=-1)
                ri = ns / nt
                ci = (s * t).sum(-1) / (ns * nt)
                sacc['r'].append(ri); sacc['cos'].append(ci)
                sacc['scale'].append((ri - 1).square()); sacc['dir'].append(2 * ri * (1 - ci))
                sacc['err'].append((s - t).square().sum(-1) / t.square().sum(-1))
            A = {k: torch.cat(v).cpu() for k, v in acc.items()}
            S = {k: torch.cat(v).cpu() for k, v in sacc.items()}   # [n, 5]
            res = dict(positions=int(A['r'].numel()),
                       fused=dict(r=summary(A['r']), cos=summary(A['cos']), pre_err_mean=float(A['pre'].double().mean()),
                                  scale_part_mean=float(A['scale'].double().mean()), dir_part_mean=float(A['dir'].double().mean()),
                                  post_err_mean=float(A['post'].double().mean()),
                                  frac_r_gt_1_5=float((A['r'] > 1.5).double().mean()), frac_r_lt_0_67=float((A['r'] < 0.67).double().mean())),
                       per_stream=[dict(r=summary(S['r'][:, i]), cos=summary(S['cos'][:, i]), err_mean=float(S['err'][:, i].double().mean()),
                                        scale_part_mean=float(S['scale'][:, i].double().mean()),
                                        dir_part_mean=float(S['dir'][:, i].double().mean())) for i in range(5)])
            out['splits'][name] = res
    return out


def ls_reference(rec, splits):
    """Per-stream weighted least squares on the insample positions (per-stream-term weights), FP64, ridge 1e-6 tr(A)/d."""
    import torch
    ds, dt = rec.interface.ds, rec.interface.dt
    maps = torch.empty(5, ds, dt, device='cuda')
    info = []
    for i in range(5):
        A = torch.zeros(dt, dt, dtype=torch.float64, device='cuda')
        B = torch.zeros(ds, dt, dtype=torch.float64, device='cuda')
        for x, y in splits['insample']:
            h = x.cuda().double().view(-1, 5, dt)[:, i]
            t = y.cuda().double().view(-1, 5, ds)[:, i]
            w = 1.0 / (h.shape[0] * (t.square().sum(-1) + 1e-6))
            A += (h * w[:, None]).T @ h
            B += (t * w[:, None]).T @ h
        lam = 1e-6 * float(torch.trace(A)) / dt
        sol = torch.linalg.solve(A + lam * torch.eye(dt, dtype=torch.float64, device='cuda'), B.T)   # [dt, ds]
        maps[i] = sol.T.float()
        info.append(dict(ridge=lam, trace_over_d=float(torch.trace(A)) / dt))
        del A, B, sol
    return maps, info


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'needs a Slurm allocation'
    mode = sys.argv[1]
    assert mode in ('final', 'dyn')
    dest = Path(os.path.expanduser(f"~/spec_decode/rebuttal/x6b/x6b_scale_{mode}_{os.environ['SLURM_JOB_ID']}.json"))
    if dest.exists():
        raise RuntimeError(f'{dest} exists')
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    c = FX.config()
    rec = FX.reconstruction(c).cuda()
    blocks = rec.interface.fusion.chunk(5, 1)
    _, splits = load_splits(c, False)
    t0 = time.time()
    out = dict(mode=mode, split_sizes={k: sum(x.shape[0] for x, _ in v) for k, v in splits.items()}, fits={})
    if mode == 'final':
        ls, info = ls_reference(rec, splits)
        out['ls_info'] = info
        out['reference'] = dict(ls=measure(rec, blocks, ls, splits), init=measure(rec, blocks, rec.interface.initial.clone(), splits,
                                                                                   names=('heldout_pos',)))
        print('reference done', f'{time.time() - t0:.0f}s', flush=True)
        dirs = X.fit_dirs(node_root=DATA_ROOT)
        keys = [('both', s) for s in (42, 43, 44, 'n2048', 'n4096')] + [('fused', s) for s in (42, 43, 44, 'n2048', 'n4096')] + [('perstream', 42)]
        for k in keys:
            maps = FX.load_maps(dirs[k]).cuda()
            out['fits'][f'{k[0]}_s{k[1]}'] = dict(run_dir=str(dirs[k]), **measure(rec, blocks, maps, splits))
            print('done', k, f'{time.time() - t0:.0f}s', flush=True)
    else:
        for run in sys.argv[2:]:
            run = Path(run)
            for f in sorted((run / 'x6b_checkpoints').glob('update_*_maps.pt')):
                d = torch.load(f, weights_only=True, map_location='cpu')
                out['fits'][f'{run.name}:{int(d["update"])}'] = dict(run=run.name, update=int(d['update']),
                                                                       **measure(rec, blocks, d['maps'].float().cuda(), splits,
                                                                                 names=('heldout_pos', 'code', 'chat')))
                print('done', run.name, d['update'], f'{time.time() - t0:.0f}s', flush=True)
    out['seconds'] = time.time() - t0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(dest)
    print('X6B_SCALE_DONE', dest, flush=True)


if __name__ == '__main__':
    main()
