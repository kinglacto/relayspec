#!/usr/bin/env python3
"""EAGLE-3 feature capture: the UNCHANGED paper capture experiments/phase1_extensions_20260916/capture_eagle.py (Transformers
prefill of the saved LoRA-target token IDs with the LoRA active and disabled, HF hidden-tuple taps [2,18,33], every prompt
+ response position, 32-row shards, resumable workers; no decoding) on L7's staged subset-43 trajectories.

  python rebuttal/runs/l7_eagle_lora_20261107/l7_capture.py --domain d [--gate] [--worker i --workers n]   (main venv)

capture_eagle.py is read from its original path (SHA-256 pinned) and executed with __file__ = that path, after exactly two
location substitutions (each must occur once; the eagle_repeats_20260925/capture.py pattern):
  R=HERE/'eagle'                                                   -> R=L7_CAPTURE  (this package's capture/)
  paths=sorted((ROOT/f'experiments/dflash_decay32_20260912/features/{d}').glob('*.pt'))
                                                                   -> paths=sorted((L7_SOURCES/d).glob('*.pt'))  (sources/)
Everything else (model loading, adapter, taps, positions, dtype, shard layout, the gate's record choice, the manual
approval file capture/validation/<d>_approved.json required for the full capture) is the paper's code. The approval file
is written only by audit.py after review of the capture gate.
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l7 as C  # noqa: E402

SOURCE = C.P1X / 'capture_eagle.py'
SUBSTITUTIONS = [
    ("R=HERE/'eagle'", 'R=L7_CAPTURE'),
    ("paths=sorted((ROOT/f'experiments/dflash_decay32_20260912/features/{d}').glob('*.pt'))",
     'paths=sorted((L7_SOURCES/d).glob(\'*.pt\'))'),
]


def substituted_source(text=None):
    text = SOURCE.read_text() if text is None else text
    for old, new in SUBSTITUTIONS:
        if text.count(old) != 1:
            raise RuntimeError(f'substitution target must occur exactly once: {old}')
        text = text.replace(old, new)
    return text


def main():
    argv = sys.argv[1:]
    d = argv[argv.index('--domain') + 1]
    assert d in C.DOMAINS
    gate = '--gate' in argv
    C.guard('capture_preflight_authorized' if gate else 'capture_authorized', C.domain_flags(d))
    C.verify_pins('capture')
    srcs = sorted((PKG / 'sources' / d).glob('*.pt'))
    assert len(srcs) == 128, f'sources/{d} incomplete'
    rep = C.read(PKG / 'audit' / f'sources_{d}.json')
    assert rep['shard_sha256'] == {f.name: C.sha(f) for f in srcs}, 'staged sources changed'
    if not gate:
        C.require_release(f'capture_preflight_{d}_release.json')
    C.provenance(f"capture{'_gate' if gate else ''}_{d}", extra=dict(substitutions=SUBSTITUTIONS, source=str(SOURCE)))
    g = {'__name__': '__main__', '__file__': str(SOURCE), 'L7_CAPTURE': PKG / 'capture', 'L7_SOURCES': PKG / 'sources'}
    sys.argv = [str(SOURCE)] + argv
    exec(compile(substituted_source(), str(SOURCE), 'exec'), g)


if __name__ == '__main__':
    main()
