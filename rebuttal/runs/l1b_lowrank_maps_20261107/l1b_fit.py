#!/usr/bin/env python3
"""L1b fit wrapper. Stage 1 = L1's protocol, stage 2 = L45's small-data protocol; both run the UNCHANGED paper trainer
experiments/paper_expansion_20260919/fit_lora.py through the unchanged wrappers of L1 (and L45), imported read-only.

Launch exactly like L1 / L45 / the paper (torchrun, 2 GPUs):
  stage 1: ... l1b_fit.py --lr 3e-4 --manifest rebuttal/runs/l1_lora_sweep_20261107/manifests/4b_math_subset43.json \
               --size 4b --kind mapsdelta_r180 [--preflight]
  stage 2: ... l1b_fit.py --lr 1e-3 --manifest rebuttal/runs/l45_maps_vs_lora_20261107/manifests/4b_math_subset43_n512.json \
               --size 4b --kind body_r16 [--preflight]
The manifest's folder selects the stage (L1 S1 manifests -> stage 1; L45 prefix manifests -> stage 2).

How the recipe stays the paper's (l1b_tests.py, l1b_verify.py; runtime: gates G2/G7):
 1. The compiled fit_lora module is built by the unchanged L1 code (stage 1: l1_fit.build_module, i.e. L1's AST
    transform 1e-4 -> LR, --kind choices -> KINDS) or by the unchanged L45 code (stage 2: l4_fit.build_module = L1's
    transform + 512 -> STEPS = N/8 and 4096 -> EXAMPLES = N). No further transformation is made here.
 2. The unchanged L1 (stage 1: l1_fit.install) or L45 (stage 2: l4_fit.install, which calls l1_fit.install) rebinding
    is applied first; this wrapper then rebinds only:
      HERE            -> this package (fits/, preflight/, validation/<run>_release.json)
      execution_guard -> this package's execution_policy.json (+ Slurm allocation check)
      source_hashes   -> the L1 (or L45) implementation map + l1b/l1b_fit.py, l1b/common_l1b.py, l1b/l1b_mapsdelta.py
                         + the audited widened PCA files l1b/pca/<d>_pca.pt
      KINDS           -> + the L1b kinds (argparse choices only)
      load_model      -> calls L1's load_model (which calls the paper's); for the L1b kinds it first imports the same
                         historical module the paper's load_model imports for them (dflash_auf32_20260912/model.py,
                         via L1's preimport, same environment) and then
                           mapsdelta_r<N>: l1b_mapsdelta.install_build(model) (one build branch; export unchanged)
                           maps_r384/768:  model.R -> this package's widened PCA root (as L1 did for maps_r128)
                         body_r16/body_r64 (stage 2) are L1's own kinds (L1's VARIANTS extension, unchanged).
    Loss, data loader, batching, anchors, seeds, AdamW, schedule, clipping, DDP, checkpointing and export() are the
    paper's code; the learning rate, the arm and (stage 2) N are the only variables.
 3. kind maps_full is accepted only as a stage-1 preflight at LR 1e-3 (identity check: its contract minus the l1b/*
    entries and its step-1/step-2 losses must equal L1's maps_full preflight).
"""
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1b import (ROOT, L1, L45, LRS, PREFLIGHT_LR, SWEEP_SUBSET, FINAL_SUBSET, S1_KINDS, S2_KINDS, S2_SIZES,  # noqa: E402
                        S2_PREFLIGHTS, DELTA_KINDS, PCA_KINDS, IDENTITY_KIND, PCA_ROOT, L1_MANIFEST, digest, read,
                        verify_pins, load_l1, load_l45, l1b_pca_hashes, code_hashes)
import l1b_mapsdelta  # noqa: E402

ALL_KINDS = S1_KINDS + [k for k in S2_KINDS if k not in S1_KINDS]


def l1_modules():
    verify_pins(('l1_node',))
    l1_fit = load_l1('l1_fit', 'l1_fit')
    assert Path(l1_fit.__file__).resolve() == (L1 / 'l1_fit.py').resolve()
    return l1_fit


def l45_modules():
    verify_pins(('l1_node', 'l45_node'))
    l4 = load_l45('l4_fit', 'l45_l4_fit')
    assert Path(l4.__file__).resolve() == (L45 / 'l4_fit.py').resolve()
    return l4, l4.l1_modules()


def install(mod, l1_fit, stage, subset):
    """L1b rebinding on top of L1's (stage 1) or L45's (stage 2) rebinding."""
    prior_hashes, prior_load = mod.source_hashes, mod.load_model
    mod.KINDS = list(mod.KINDS) + [k for k in ALL_KINDS if k not in mod.KINDS]

    def execution_guard(preflight=False):
        if stage == 1:
            key = 'fit_preflight_authorized' if preflight else ('fit_sweep_authorized' if subset == SWEEP_SUBSET else 'fit_final_authorized')
        else:
            key = 's2_fit_preflight_authorized' if preflight else 's2_fit_authorized'
        if not read(PKG / 'execution_policy.json').get(key, False):
            raise RuntimeError(f'{key} is false in {PKG.name}/execution_policy.json; not released')
        if not os.environ.get('SLURM_JOB_ID'):
            raise RuntimeError('GPU work requires a recorded Slurm allocation.')

    def source_hashes():
        return dict(prior_hashes(), **code_hashes(), **l1b_pca_hashes())

    def load_model(size, domain, kind):
        if kind in DELTA_KINDS or kind in PCA_KINDS:
            model = l1_fit.preimport(domain, 'maps_full')   # auf32 model.py, exactly what fit_lora.load_model imports for these kinds
            assert Path(model.__file__).resolve() == (ROOT / 'experiments/dflash_auf32_20260912/model.py').resolve()
            if kind in DELTA_KINDS:
                l1b_mapsdelta.install_build(model)
            else:
                model.R = PCA_ROOT   # MapProjection reads R/'setup'/f'{DOMAIN}_pca.pt' (L1 did the same for maps_r128)
        return prior_load(size, domain, kind)

    mod.HERE = PKG
    mod.execution_guard = execution_guard
    mod.source_hashes = source_hashes
    mod.load_model = load_model
    return mod


def _arg(flag, pop=False):
    i = sys.argv.index(flag); v = sys.argv[i + 1]
    if pop:
        del sys.argv[i:i + 2]
    return v


def main():
    tag = _arg('--lr', pop=True); lr = LRS[tag]
    manifest, kind = _arg('--manifest'), _arg('--kind')
    preflight = '--preflight' in sys.argv
    assert _arg('--size') == '4b'
    folder = Path(ROOT / manifest).resolve().parent
    m = read(ROOT / manifest)
    d = m['domain']
    if folder == (L1 / 'manifests').resolve():                       # ---- stage 1 (L1 protocol)
        subset = m['subset_seed']
        assert subset in (SWEEP_SUBSET, FINAL_SUBSET)
        assert m['contract'] == L1_MANIFEST[(d, subset)] == digest({k: v for k, v in m.items() if k != 'contract'}), 'not the audited S1 manifest'
        assert kind in S1_KINDS or (kind == IDENTITY_KIND and preflight and tag == PREFLIGHT_LR and subset == SWEEP_SUBSET), kind
        if preflight:
            assert subset == SWEEP_SUBSET and tag == PREFLIGHT_LR
        l1_fit = l1_modules()
        mod = l1_fit.build_module(lr)
        l1_fit.install(mod, lr, subset)
        install(mod, l1_fit, 1, subset)
    elif folder == (L45 / 'manifests').resolve():                    # ---- stage 2 (L45 small-data protocol)
        n = m['presentations']
        assert kind in S2_KINDS, kind
        assert (n in S2_SIZES[kind]) if not preflight else ((d, kind, n) in S2_PREFLIGHTS and tag == PREFLIGHT_LR)
        l4, l1_fit = l45_modules()
        l4.check_prefix(m)                          # first N items of L1's audited subset-43 manifest (node copy)
        mod = l4.build_module(l1_fit, lr, n)
        l4.install(l1_fit, mod, lr, n)
        install(mod, l1_fit, 2, SWEEP_SUBSET)
    else:
        raise SystemExit('manifest must be an L1 S1 manifest (stage 1) or an L45 prefix manifest (stage 2)')
    mod.main()


if __name__ == '__main__':
    main()
