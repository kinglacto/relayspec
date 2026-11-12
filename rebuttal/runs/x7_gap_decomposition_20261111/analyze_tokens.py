#!/usr/bin/env python3
"""Supplementary diagnostics from the Part A token dumps (CPU, read-only): run with the Turing venv python on the login node.
  analyze_tokens.py <results_node dir>  -> JSON on stdout
Per set and drafter config, for j = 1..4 (position-pooled):
  d(p, q_c°): the drafter reading the ORIGINAL target's features vs argmax p (what no adaptation at all would give on p's text);
  on the output-gap positions (argmax p != argmax p°): fraction where the drafter reading p's features proposes argmax p,
  argmax p°, or neither; and the same for the drafter reading p°'s features.
"""
import json, sys
from pathlib import Path
import torch

src = Path(sys.argv[1])
out = {}
for f in sorted(src.glob('partA_*_tokens.pt')):
    if 'preflight' in f.name:
        continue
    dump = torch.load(f, weights_only=True)
    sets = {}
    for key, d in dump.items():
        nm = '/'.join(key.split('/')[:2])
        cfgs = [k for k in d if k not in ('arg_p', 'arg_p0', 'D0')]
        A = d['D0'].shape[0]
        for j in range(1, 5):
            a = A - (j - 1)
            if a <= 0:
                continue
            t = torch.arange(a) + (j - 1)
            ap, ap0, d0 = d['arg_p'][t], d['arg_p0'][t], d['D0'][:a, j - 1]
            gap = ap != ap0
            for cfg in ['native_on_p0'] + cfgs:
                dc = d0 if cfg == 'native_on_p0' else d[cfg][:a, j - 1]
                s = sets.setdefault(nm, {}).setdefault(cfg, {}).setdefault(j, dict(n=0, vs_p=0, gap_n=0, gap_follow_p=0, gap_follow_p0=0))
                s['n'] += a
                s['vs_p'] += int((dc != ap).sum())
                s['gap_n'] += int(gap.sum())
                s['gap_follow_p'] += int((dc[gap] == ap[gap]).sum())
                s['gap_follow_p0'] += int((dc[gap] == ap0[gap]).sum())
    out[f.name] = sets
json.dump(out, sys.stdout)
