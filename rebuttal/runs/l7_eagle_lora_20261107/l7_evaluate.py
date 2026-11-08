#!/usr/bin/env python3
"""EAGLE-3 evaluation wrapper: the UNCHANGED Table 13 evaluator chain experiments/phase1_eagle_auf_20260916/evaluate.py ->
experiments/phase1_extensions_20260916/evaluate.py (Transformers BF16, greedy, thinking off, the 128 held-out prompts,
caps 2,048 / 2,048 / 8,192 for GSM8K / NanoCoder / KiCad, EAGLE tree 60/7/10, two excluded 64-token warmups,
CUDA-synchronised request timing, upstream raw-tail/count convention; preflight = cap 64 on the gate prompts + posterior
audit, exactly as the paper's fit gates).

  .venv-eagle/bin/python l7_evaluate.py --arm <arm id> --domain d --preflight                (reads fit/<arm>/gate/<d>/export)
  .venv-eagle/bin/python l7_evaluate.py --arm <arm id> --domain d --timing-pass P --worker w --workers n
  .venv-eagle/bin/python l7_evaluate.py --arm seed42 --domain {math,nanocoder} --timing-pass 0     (repro gate)

Text substitutions (exactly once each; verify_contracts.py prints them):
  phase1_eagle_auf_20260916/evaluate.py
    ;E=Path(__file__).resolve().parent -> ;E=L7_E   (the eagle_seed42_passes / eagle_repeats pattern: E = the export root)
    exec(compile(source,...),evaluation_globals) -> source=L7_INNER(source);evaluation_globals['L7_LOAD']=L7_LOAD;exec(...)
  phase1_extensions_20260916/evaluate.py (inside L7_INNER, applied after the paper wrapper's own replacements)
    model.ea_layer.fc.weight.data.copy_(state['fc.weight'].to('cuda')) -> L7_LOAD(model.ea_layer,state)
  L7_LOAD = ea_layer.load_state_dict(export, strict=False), i.e. EaModel.from_pretrained's own loading call applied to the
  export file (same keys as the released EAGLE-3 file). For a maps export every tensor except fc.weight equals the released
  tensor, so the loaded drafter is bit-identical to the paper path (copy fc only); l7_loadcheck.py proves this on GPU for the
  Table 13 math export, and the repro gate re-evaluates the Table 13 exports. A drafter-LoRA export changes midlayer
  weights, which the fc-only copy would silently ignore; that is the only reason for the substitution.
Layout: full runs use E = eval/<arm>/pass<P> whose runs/ -> fit/<arm>/runs and validation/ -> eval/<arm>/validation (the
paper-format release receipts written by audit.py); the repro gate uses E = repro/pass0 -> repro/seed42/{runs,validation}
(the Table 13 exports and their original receipts). Outputs <E>/measurements/<d>_eagle[_part<w>].json; never overwritten.
"""
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l7 as C  # noqa: E402

OUTER = C.P1A / 'evaluate.py'
OUTER_SUBS = [
    (';E=Path(__file__).resolve().parent', ';E=L7_E'),
    ("exec(compile(source,str(original),'exec'),evaluation_globals)",
     "source=L7_INNER(source);evaluation_globals['L7_LOAD']=L7_LOAD;exec(compile(source,str(original),'exec'),evaluation_globals)"),
]
INNER_SUB = ("model.ea_layer.fc.weight.data.copy_(state['fc.weight'].to('cuda'))", 'L7_LOAD(model.ea_layer,state)')


def outer_source(text=None):
    text = OUTER.read_text() if text is None else text
    for old, new in OUTER_SUBS:
        if text.count(old) != 1:
            raise RuntimeError(f'substitution target must occur exactly once: {old}')
        text = text.replace(old, new)
    return text


def L7_INNER(source):
    old, new = INNER_SUB
    if source.count(old) != 1:
        raise RuntimeError(f'inner substitution target must occur exactly once: {old}')
    return source.replace(old, new)


def L7_LOAD(ea_layer, state):
    missing, unexpected = ea_layer.load_state_dict(state, strict=False)
    assert not unexpected, unexpected
    assert 'fc.weight' in state and not any(k in missing for k in state), missing


def link(dest, target):
    try:
        os.symlink(target, dest)
    except FileExistsError:
        assert os.readlink(dest) == str(target), dest


def layout(aid, d, preflight, timing):
    if preflight:
        return C.fit_dir(aid)
    if aid == 'seed42':
        e = PKG / 'repro' / 'pass0'; src = PKG / 'repro' / 'seed42'
        e.mkdir(parents=True, exist_ok=True); link(e / 'runs', src / 'runs'); link(e / 'validation', src / 'validation')
        return e
    e = PKG / 'eval' / aid / f'pass{timing}'
    e.mkdir(parents=True, exist_ok=True)
    (PKG / 'eval' / aid / 'validation').mkdir(parents=True, exist_ok=True)
    link(e / 'runs', C.fit_dir(aid) / 'runs'); link(e / 'validation', PKG / 'eval' / aid / 'validation')
    return e


def main():
    argv = sys.argv[1:]
    aid, d = argv[argv.index('--arm') + 1], argv[argv.index('--domain') + 1]
    preflight = '--preflight' in argv
    timing = None
    if '--timing-pass' in argv:
        i = argv.index('--timing-pass'); timing = int(argv[i + 1]); del argv[i:i + 2]
    assert preflight == (timing is None), 'full runs need --timing-pass; preflights must not'
    if aid == 'seed42':
        assert d in ('math', 'nanocoder') and timing == 0 and not preflight
        C.guard('repro_authorized')
    else:
        base = C.base_arm(aid)
        flags = C.domain_flags(d) + ((C.ARMS[base]['flag'],) if C.ARMS[base]['flag'] else ()) + (
            ('o2_l1_lr_authorized',) if C.lr_of(aid) != C.PAPER_LR else ())
        if not preflight:
            assert timing in C.PASSES[d] + C.O3_PASSES.get(d, []), timing
            flags += ('o3_kicad_passes_authorized',) if timing not in C.PASSES[d] else ()
        C.guard('fit_preflight_authorized' if preflight else 'eval_authorized', flags)
    C.verify_pins('eval')
    e = layout(aid, d, preflight, timing)
    if aid != 'seed42' and not preflight:
        rel = C.require_release(f'eval_{aid}_{d}_release.json')
        assert C.sha(C.fit_dir(aid) / 'runs' / d / 'export/model.safetensors') == rel['export_sha256'], 'export changed'
    C.provenance(f"eval_{aid}_{d}_{'pf' if preflight else f'p{timing}'}", extra=dict(outer=OUTER_SUBS, inner=INNER_SUB))
    g = {'__name__': '__main__', '__file__': str(OUTER), 'L7_E': e, 'L7_INNER': L7_INNER, 'L7_LOAD': L7_LOAD}
    sys.argv = [str(OUTER)] + [x for x in argv if x not in ('--arm', aid)] + ['--kind', 'eagle']
    exec(compile(outer_source(), str(OUTER), 'exec'), g)


if __name__ == '__main__':
    main()
