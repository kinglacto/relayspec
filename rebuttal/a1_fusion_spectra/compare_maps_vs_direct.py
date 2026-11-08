"""A1b side check (2026-11-08, CPU): do the two same-width parameterizations converge to the same merged fusion projection?

maps:   M = [F_1 W_1, ..., F_5 W_5]   (L1 arm maps_full, exported folded into fc.weight)
direct: M = F + dF                     (L1 arm fusion_delta)

From the L1 subset-43/44 exports, for each pair: cosine and relative distance between the learned updates dM = M - F,
update size relative to F, and each update's energy share in the near-null left-singular directions of every frozen
block F_i (sigma < 1% of sigma_max). Yardstick: the same method across the two training subsets.
Usage (Turing login node, read-only on scratch): python compare_maps_vs_direct.py <out.json>
"""
import json
import sys

import torch
from safetensors import safe_open

R = '/scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/l1_lora_sweep_20261107/fits'
BASE = '/scratch/node08/yashas.kotre/spec_decode/model_staging/dflash_qwen3_4b/draft/model.safetensors'


def fc(path):
    with safe_open(path, 'pt') as f:
        return f.get_tensor('fc.weight').float()


F = fc(BASE)
D = F.shape[0]
BLOCKS = [slice(i * D, (i + 1) * D) for i in range(F.shape[1] // D)]
U_SMALL = []
for b in BLOCKS:
    U, S, _ = torch.linalg.svd(F[:, b].double(), full_matrices=False)
    U_SMALL.append(U[:, S < 0.01 * S[0]].float())


def update(rid):
    return fc(f'{R}/{rid}/export/model.safetensors') - F


def null_share(d):
    num = sum(float((u.T @ d[:, b]).norm() ** 2) for u, b in zip(U_SMALL, BLOCKS))
    return round(num / float(d.norm() ** 2), 4)


rows = []


def pair(label, ra, rb):
    a, b = update(ra), update(rb)
    rows.append(dict(label=label, a=ra, b=rb,
                     cos=round(float((a * b).sum() / (a.norm() * b.norm())), 3),
                     rel_dist=round(float((a - b).norm() / ((a.norm() + b.norm()) / 2)), 3),
                     size_a=round(float(a.norm() / F.norm()), 4), size_b=round(float(b.norm() / F.norm()), 4),
                     null_share_a=null_share(a), null_share_b=null_share(b)))
    print(json.dumps(rows[-1]), flush=True)


def rid(d, s, k, lr):
    return f'4b_{d}_subset{s}_{k}_lr{lr}'


TUNED = {'math': ('1e-4', '1e-3'), 'kicad': ('3e-4', '1e-3'), 'nanocoder': ('1e-4', '3e-4')}  # L1 original-grid selections
for d, (lm, lf) in TUNED.items():
    for s in (43, 44):
        pair(f'{d} s{s} tuned: maps {lm} vs direct {lf}', rid(d, s, 'maps_full', lm), rid(d, s, 'fusion_delta', lf))
    pair(f'{d} yardstick: maps s43 vs s44 ({lm})', rid(d, 43, 'maps_full', lm), rid(d, 44, 'maps_full', lm))
    pair(f'{d} yardstick: direct s43 vs s44 ({lf})', rid(d, 43, 'fusion_delta', lf), rid(d, 44, 'fusion_delta', lf))
    for lr in ('1e-4', '1e-3', '3e-3'):
        pair(f'{d} s43 same LR {lr}: maps vs direct', rid(d, 43, 'maps_full', lr), rid(d, 43, 'fusion_delta', lr))
pair('kicad s43 A3 tuned: maps 3e-3 vs direct 3e-3', rid('kicad', 43, 'maps_full', '3e-3'), rid('kicad', 43, 'fusion_delta', '3e-3'))
json.dump(rows, open(sys.argv[1], 'w'), indent=1)
