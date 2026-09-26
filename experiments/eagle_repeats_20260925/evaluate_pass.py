#!/usr/bin/env python3
"""Thin wrapper: run the unchanged EAGLE AUF evaluator chain
(phase1_eagle_auf_20260916/evaluate.py -> phase1_extensions_20260916/evaluate.py).
Transformers BF16 greedy, thinking off, same 128 heldout prompts, caps 2048 (math/nanocoder) /
8192 (kicad), EAGLE tree 60/7/10, two excluded 64-token warmups, CUDA-synchronized request timing,
upstream raw-tail/count convention. Preflight adds the posterior audit, exactly as before.

Substituted location only: NEW_E (export/gate/output root) phase1_eagle_auf_20260916 ->
  preflight: fit/subset<seed>            (reads gate/<d>/export, writes validation_eval/)
  full:      fit/subset<seed>/pass<P>    (runs/ and validation/ are symlinks to fit/subset<seed>/;
                                          writes pass<P>/measurements/<d>_eagle_part<w>.json)
Usage: EAGLE_REPEAT_SEED=43 python evaluate_pass.py --timing-pass 0 --domain math --kind eagle --worker 0 --workers 2
       EAGLE_REPEAT_SEED=43 python evaluate_pass.py --domain math --kind eagle --preflight
"""
import os
import sys
import pinned

s = pinned.seed()
argv = sys.argv[1:]
timing_pass = None
if '--timing-pass' in argv:
    i = argv.index('--timing-pass'); timing_pass = int(argv[i + 1]); del argv[i:i + 2]
    assert timing_pass in (0, 1, 2)
preflight = '--preflight' in argv
assert preflight == (timing_pass is None), 'full runs need --timing-pass; preflight must not'
sys.argv = [sys.argv[0]] + argv
new_e = pinned.fit_dir(s)
if not preflight:
    new_e = new_e / f'pass{timing_pass}'
    new_e.mkdir(parents=True, exist_ok=True)
    for name in ('runs', 'validation'):
        link = new_e / name
        try:
            os.symlink(f'../{name}', link)
        except FileExistsError:
            assert os.readlink(link) == f'../{name}', link
pinned.run('experiments/phase1_eagle_auf_20260916/evaluate.py', [
    (";E=Path(__file__).resolve().parent", f";E=Path({str(new_e)!r})"),
])
