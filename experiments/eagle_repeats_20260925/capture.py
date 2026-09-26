#!/usr/bin/env python3
"""Thin wrapper: run the unchanged Phase-1 EAGLE capture (phase1_extensions_20260916/capture_eagle.py)
on one E2 training subset. Same model loading, active-LoRA and disabled-LoRA Transformers prefills,
HF hidden-tuple taps [2,18,33], every prompt+response position, 32-row shards, resumable workers.

Substituted locations only:
  source trajectories  dflash_decay32_20260912/features/<d>   -> sources/<d>_subset<seed>   (build_sources.py)
  output root          phase1_extensions_20260916/eagle        -> capture/subset<seed>
Usage (inside Slurm): EAGLE_REPEAT_SEED=43 python capture.py --domain math [--gate] [--worker i --workers n]
"""
import pinned

s = pinned.seed()
pinned.run('experiments/phase1_extensions_20260916/capture_eagle.py', [
    ("R=HERE/'eagle'", f"R=Path({str(pinned.capture_dir(s))!r})"),
    ("paths=sorted((ROOT/f'experiments/dflash_decay32_20260912/features/{d}').glob('*.pt'))",
     f"paths=sorted((Path({str(pinned.HERE / 'sources')!r})/f'{{d}}_subset{s}').glob('*.pt'))"),
])
