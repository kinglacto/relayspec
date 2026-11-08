#!/usr/bin/env python3
"""Fit wrapper for every T1 arm (E6, E10b, E5). torchrun entry point, 2 ranks, exactly like the paper's T1 fits:

  python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/t1_objectives_20261107/fit_phase2.py \
      --arm <arm> [--preflight]

The loop is the paper's own file, executed from its ORIGINAL path (sha256-pinned, so __file__ and the summary's
rerun_source_sha256 stay the paper's):
  trainer 'mse25'    experiments/dflash_mse25_20260914/train.py     (produced T1_mse25_n16384_e3_lr0.001, the canonical
                                                                      T1 fit: digest 7947c7dc... = its summary's
                                                                      rerun_source_sha256; and T1_mse25_n8192_e3_lr0.001)
  trainer 't1_sweep' experiments/dflash_phase2_20260913/t1_sweep/train.py  (produced Table 22's AUF/decaying-CE rows
                                                                      T1_sweep_{auf,decay7}_n8192_a32_e3 and the MSE-32
                                                                      cell T1_sweep_mse_n8192_a32_e3; also the loop the
                                                                      paper's equal-LR identity retry delegated to)
  trainer 'hybrid'   the t1_sweep loop with the two existing losses summed (t1o_losses.Hybrid)

Rebound module-level names (the dflash_identity_20260915/train.py and E2b patterns; nothing else changes):
  train.R             -> this package (outputs runs/<cell>/ or validation_fits/<cell>/ instead of the phase2 tree)
  train.read          -> the original read(); two paths are redirected/augmented, never others:
                           <pkg>/setup/manifest.json  -> the ORIGINAL phase2 setup/manifest.json (t1_sweep templates);
                                                         hybrid: the AUF template additionally records the objective
                           mse25 HERE/manifest.json   -> the ORIGINAL mse25 manifest.json plus the injected cells of
                                                         this package's new mse25 arms (copies of a paper cell with
                                                         only id / lr / eq5 changed); paper cells are used unchanged
  train.release       -> this package's gate (policy flag + validation/fit_<arm>_release.json with the arm contract)
  train.HERE (mse25)  -> <pkg>/mse25_view (its validation/T1_prompt_response_approved.json is this package's gate)
  cache_view.HALF     -> <pkg>/s2/half/cache/prompt_response/T1 (the S2 half cache; the 25% view is unchanged)
  hybrid only:        train.Cache -> t1o_losses HybridCache; train.load_training -> original load_training(..., 'auf')
                      plus the paper Reconstruction on the same Interface, combined by t1o_losses.Hybrid
  E6 only:            interfaces.Reconstruction.forward -> t1o_losses Eq. 5 variant ('both' = original)
Instrumentation (no effect on the optimisation, proved in test_cpu.py): Eq. 5 term log for MSE-type arms, Hybrid term
log, pre-clip gradient norm per update; written to <run dir>/instrumentation_<job>.json by rank 0.
The data root for the token objectives is passed through the loop's own --mse-cache argument (= Cache root).
"""
import copy
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402


def parse():
    argv = sys.argv[1:]
    if '--arm' not in argv:
        raise SystemExit('usage: fit_phase2.py --arm <arm> [--preflight]')
    arm = argv[argv.index('--arm') + 1]
    extra = [a for a in argv if a not in ('--arm', arm, '--preflight')]
    if extra:
        raise SystemExit(f'unexpected arguments {extra}')
    if arm not in T.ARMS or T.ARMS[arm]['trainer'] not in ('mse25', 't1_sweep', 'hybrid'):
        raise SystemExit(f'{arm} is not a T1 phase2-loop arm')
    return arm, '--preflight' in argv


def lr_text(lr):
    return repr(float(lr))  # 0.001 / 0.0001: float() round-trips to the paper's recipe values


def injected_mse25_cells(manifest, arm):
    """The cell of a non-paper mse25 arm: a deep copy of its paper base cell with only id / recipe.lr changed and the
    rebuttal arm (incl. the Eq. 5 mode) recorded. Paper-cell arms inject nothing, so the loop sees (and its summary
    records) the original manifest byte-for-byte."""
    a = T.ARMS[arm]
    if a.get('paper_cell'):
        return []
    cells = {c['id']: c for c in manifest['fits']}
    cell = copy.deepcopy(cells[a['base_cell']])
    cell['id'] = a['cell']
    cell['recipe']['lr'] = a['lr']
    cell['rebuttal'] = dict(package=T.REL, arm=arm, eq5=a['eq5'], base_cell=a['base_cell'])
    return [cell]


def setup(arm, preflight):
    a = T.ARMS[arm]
    T.verify_pins('fit')
    T.guard('fit_preflight_authorized' if preflight else 'fit_authorized', a.get('optional'))
    if not preflight:
        data_key = T.data_contract()
        T.require_release(f'fit_{arm}_release.json', T.arm_contract(arm, data_key))
    import t1o_losses as L

    if a['trainer'] == 'mse25':
        original = T.MSE25 / 'train.py'
        train = T.load_original(original, 't1o_mse25_train')
    else:
        original = T.T1SWEEP / 'train.py'
        train = T.load_original(original, 't1o_t1sweep_train')
    rebinds = ['train.R -> package', 'train.read -> original read with setup/mse25 manifest redirects',
               'train.release -> package fit gate']
    original_read = train.read

    def patched_read(path):
        path = Path(path)
        if path == PKG / 'setup/manifest.json':
            value = original_read(T.OLD / 'setup/manifest.json')
            if a['trainer'] == 'hybrid':
                value = copy.deepcopy(value)
                template = next(f for f in value['fits'] if f['id'] == 'T1_fivew_auf_n4096_a32')
                template['rebuttal'] = dict(package=T.REL, arm=arm, objective='reconstruction(Eq.5, 25% positions, fp32) '
                                            '+ lambda * AUF(32 anchors)', hybrid_lambda=a['lam'])
            return value
        if a['trainer'] == 'mse25' and path == T.MSE25_HERE / 'manifest.json':
            value = copy.deepcopy(original_read(T.MSE25 / 'manifest.json'))
            value['fits'] += injected_mse25_cells(value, arm)
            return value
        return original_read(path)

    def release(c, stage):
        if stage != 'train' or c.get('pair') != 'T1' or T.p2digest(c) != T.CONFIG_REVISION:
            raise RuntimeError(f'unexpected release request {stage} for {c.get("pair")}')
        T.require_release(f'fit_{arm}_release.json', T.arm_contract(arm, T.data_contract()))

    train.R = PKG
    train.read = patched_read
    train.release = release
    if a['trainer'] == 'mse25':
        train.HERE = T.MSE25_HERE
        sys.modules['cache_view'].HALF = T.HALF
        rebinds += ['train.HERE -> package mse25_view', 'cache_view.HALF -> S2 half cache']
    if a.get('eq5'):
        L.install_eq5(a['eq5'])
        rebinds.append(f"interfaces.Reconstruction.forward -> t1o_losses eq5={a['eq5']}")
    if a['trainer'] == 'hybrid':
        sys.path.insert(0, str(T.MSE25))   # cache_view + mse25 sampling, exactly as mse25/train.py imports them
        import cache_view
        from sampling import select_positions
        cache_view.HALF = T.HALF
        train.Cache = L.hybrid_cache_class(train.Cache, cache_view.Cache, select_positions)
        original_load = train.load_training

        def load_training(c, kind, loss, anchors):
            if (kind, loss, anchors) != ('fivew', 'auf', 32):
                raise RuntimeError('hybrid expects the five-map AUF template')
            wrapper, draft, cfg = original_load(c, kind, loss, anchors)
            from interfaces import Reconstruction
            rec = Reconstruction(draft.fc, draft.hidden_norm.weight, cfg.rms_norm_eps).cuda()  # = assets.load_training mse branch
            return L.Hybrid(wrapper, rec, a['lam']), draft, cfg

        train.load_training = load_training
        rebinds += ['train.Cache -> HybridCache(dense + 25% view)', 'train.load_training -> Hybrid(AUF wrapper, Reconstruction)']
    L.install_gradnorm()
    rebinds.append('torch.nn.utils.clip_grad_norm_ -> recording wrapper (returns the original value)')

    argv = [str(original), '--config', str(T.CONFIG), '--cell', a['cell']]
    if a['trainer'] == 'mse25':
        argv += ['--loss', 'mse', '--segment', 'prompt_response']
    else:
        argv += ['--loss', a['loss'], '--anchors', str(a['anchors']), '--epochs', str(a['epochs']),
                 '--examples', str(a['examples']), '--lr', lr_text(a['lr']), '--mse-cache', str(T.DENSE)]
    if preflight:
        argv.append('--preflight')
    return train, original, argv, rebinds


def main():
    arm, preflight = parse()
    train, original, argv, rebinds = setup(arm, preflight)
    import t1o_losses as L
    T.provenance(f"fit{'_preflight' if preflight else ''}_{arm}", original, argv, rebinds)
    sys.argv = argv
    with L.dumped(T.run_dir(arm, preflight), extra=dict(arm=arm, preflight=preflight, argv=argv)):
        train.main()


if __name__ == '__main__':
    main()
