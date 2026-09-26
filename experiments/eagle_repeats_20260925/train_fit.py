#!/usr/bin/env python3
"""Thin wrapper: run the unchanged EAGLE-3 AUF trainer (phase1_eagle_auf_20260916/train.py).
Three identity-initialized 2560x2560 maps, custom recurrent AUF (8 predictions, 32 anchors, first
error inclusive), 4,096 examples, one epoch = 512 updates, global batch 8 over 2 GPUs, AdamW 1e-4,
wd 0, 5% warmup + cosine, clip 1, seed 42 (init / shuffle / anchors), BF16 folded export.

Substituted locations only:
  E (outputs, release receipt)  phase1_eagle_auf_20260916          -> fit/subset<seed>
  paired cache                   phase1_extensions_20260916/eagle/paired -> capture/subset<seed>/paired
Usage: EAGLE_REPEAT_SEED=43 torchrun --nproc_per_node=2 train_fit.py --domain math   (or --gate, 1 GPU)
"""
import pinned

s = pinned.seed()
pinned.run('experiments/phase1_eagle_auf_20260916/train.py', [
    (";E=Path(__file__).resolve().parent", f";E=Path({str(pinned.fit_dir(s))!r})"),
    ("cache=ROOT/'experiments/phase1_extensions_20260916/eagle/paired'/domain",
     f"cache=Path({str(pinned.capture_dir(s) / 'paired')!r})/domain"),
])
