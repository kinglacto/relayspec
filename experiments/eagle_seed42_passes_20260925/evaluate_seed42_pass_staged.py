#!/usr/bin/env python3
"""[node08 variant for math/nanocoder; node07 no longer holds the Qwen3-4B target] Timing passes 1 and 2 of the original (seed-42) EAGLE-3 input-map fits (pass 0 is the saved run in
phase1_eagle_auf_20260916/measurements).

Runs the unchanged evaluator chain phase1_eagle_auf_20260916/evaluate.py -> phase1_extensions_20260916/evaluate.py
(sha256 pins verified by pinned.py). Only its root E is substituted: E = <this dir>/pass<P>, whose runs/ and
validation/ are symlinks to phase1_eagle_auf_20260916/{runs,validation} on the same node, i.e. the saved seed-42
exports and their original release receipts. Output: pass<P>/measurements/<d>_eagle_part<w>.json. Never overwrites.
Usage: python evaluate_seed42_pass.py --timing-pass 1 --domain math --kind eagle --worker 0 --workers 2
"""
import os
import sys
from pathlib import Path
import pinned

HERE = Path(__file__).resolve().parent
argv = sys.argv[1:]
i = argv.index('--timing-pass'); P = int(argv[i + 1]); del argv[i:i + 2]
assert P in (1, 2) and '--preflight' not in argv
d = argv[argv.index('--domain') + 1]; w = int(argv[argv.index('--worker') + 1]); assert int(argv[argv.index('--workers') + 1]) > 1
E = HERE / f'pass{P}'
E.mkdir(parents=True, exist_ok=True)
src = HERE / 'seed42_stage'  # node-local copy of the node07 seed-42 runs/<d>/export and validation/<d>.json (sha256-checked)
for name in ('runs', 'validation'):
    link = E / name
    try:
        os.symlink(src / name, link)
    except FileExistsError:
        assert os.readlink(link) == str(src / name), link
dest = E / 'measurements' / f'{d}_eagle_part{w}.json'
assert not dest.exists(), f'{dest} exists; never overwritten'
sys.argv = [sys.argv[0]] + argv
pinned.run('experiments/phase1_eagle_auf_20260916/evaluate.py',
           [(";E=Path(__file__).resolve().parent", f";E=Path({str(E)!r})")])
