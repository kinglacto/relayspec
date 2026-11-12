#!/usr/bin/env python3
"""A7 (2026-11-11): rank and conditioning of the learned merged fusion blocks, maps (F_i W_i) vs direct update (F_i + D_i).

Fits: the tuned L1 configurations used in the UbxB tuned comparison (selection_a3: maps_full math 1e-4 / kicad 3e-3 /
nanocoder 1e-4; fusion_delta math 1e-3 / kicad 3e-3 / nanocoder 3e-4), both training subsets (43, 44).
Merged fc = the exported BF16 fc.weight (what is deployed); F = the base Qwen3-4B DFlash drafter's fc.weight.
Per block i (2560 x 2560, column block of fc) and for the full fc (2560 x 12800), FP64 on CPU:
  spectrum of M: sigma_max, sigma_min, condition number, numerical rank (sigma > tol * sigma_max, tol 1e-2 / 1e-3),
  entropy effective rank;
  update dM = M - F: ||dM||_F / ||F||_F, stable rank ||dM||_F^2 / ||dM||_2^2, entropy effective rank, number of singular
  values holding 90% / 99% of ||dM||_F^2;
  where dM lives in F's left singular basis U_F (sigma descending): share of ||dM||_F^2 in the top 1% / 10% and bottom 50%
  of F's directions, and the Spearman correlation between per-direction energy ||u_k^T dM||^2 and sigma_k.
Note: exports are BF16, so singular values below ~1e-3 of sigma_max are at the BF16 rounding floor for every arm alike.
"""
import json
import os
import sys

import torch
from safetensors import safe_open

S = '/tmp/yashas.kotre/spec_decode'   # node08's local root (exported to the login node as /scratch/node08/...)
L1 = S + '/rebuttal/runs/l1_lora_sweep_20261107/fits'
BASE = S + '/model_staging/dflash_qwen3_4b/draft/model.safetensors'
RUNS = {('maps', 'math'): 'maps_full_lr1e-4', ('maps', 'kicad'): 'maps_full_lr3e-3', ('maps', 'nanocoder'): 'maps_full_lr1e-4',
        ('direct', 'math'): 'fusion_delta_lr1e-3', ('direct', 'kicad'): 'fusion_delta_lr3e-3',
        ('direct', 'nanocoder'): 'fusion_delta_lr3e-4'}


def fc(path):
    with safe_open(path, 'pt') as f:
        return f.get_tensor('fc.weight').double()


def spec(m):
    s = torch.linalg.svdvals(m)
    p = s ** 2 / (s ** 2).sum()
    return s, dict(sigma_max=float(s[0]), sigma_min=float(s[-1]), cond=float(s[0] / s[-1]),
                   rank_1e2=int((s > 1e-2 * s[0]).sum()), rank_1e3=int((s > 1e-3 * s[0]).sum()),
                   eff_rank=float(torch.exp(-(p * torch.log(p + 1e-300)).sum())))


def upd(dm, f, uf, sf):
    s = torch.linalg.svdvals(dm)
    e = s ** 2
    c = torch.cumsum(e, 0) / e.sum()
    p = e / e.sum()
    proj = ((uf.T @ dm) ** 2).sum(1)                     # energy of dM along each left singular direction of F
    share = proj / proj.sum()
    n = sf.numel()
    rk = lambda x: torch.argsort(torch.argsort(x)).double()
    a, b = rk(proj), rk(sf)
    rho = float(((a - a.mean()) * (b - b.mean())).sum() / torch.sqrt(((a - a.mean()) ** 2).sum() * ((b - b.mean()) ** 2).sum()))
    return dict(rel_fro=float(dm.norm() / f.norm()), stable_rank=float(e.sum() / e[0]),
                eff_rank=float(torch.exp(-(p * torch.log(p + 1e-300)).sum())),
                r90=int((c < .9).sum()) + 1, r99=int((c < .99).sum()) + 1,
                share_top1pct=float(share[:max(1, n // 100)].sum()), share_top10pct=float(share[:n // 10].sum()),
                share_bottom50pct=float(share[n // 2:].sum()), spearman_energy_vs_sigma=rho)


def main():
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    F = fc(BASE)
    out = dict(base={}, fits={})
    bases = []
    for i, Fi in enumerate(F.chunk(5, 1)):
        U, sf, _ = torch.linalg.svd(Fi)
        bases.append((Fi, U, sf))
        out['base'][f'block{i + 1}'] = spec(Fi)[1]
    out['base']['full'] = spec(F)[1]
    UF, sF, _ = torch.linalg.svd(F, full_matrices=False)
    print('base done', flush=True)
    for (arm, dom), tag in RUNS.items():
        for sub in (43, 44):
            run = f'4b_{dom}_subset{sub}_{tag}'
            M = fc(f'{L1}/{run}/export/model.safetensors')
            r = out['fits'][run] = dict(arm=arm, domain=dom, subset=sub, full=spec(M)[1],
                                        full_update=upd(M - F, F, UF, sF))
            for i, Mi in enumerate(M.chunk(5, 1)):
                Fi, U, sf = bases[i]
                r[f'block{i + 1}'] = dict(merged=spec(Mi)[1], update=upd(Mi - Fi, Fi, U, sf))
            print('done', run, flush=True)
    dest = os.path.expanduser('~/spec_decode/rebuttal/l1/a7_spectra.json')
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        raise SystemExit(f'{dest} exists')
    json.dump(out, open(dest, 'w'), indent=1)
    print('A7_DONE', dest, flush=True)


if __name__ == '__main__':
    main()
