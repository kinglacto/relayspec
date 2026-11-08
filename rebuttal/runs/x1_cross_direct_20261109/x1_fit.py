#!/usr/bin/env python3
"""X1 fit wrapper (torchrun, 2 ranks):

  python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/x1_cross_direct_20261109/x1_fit.py \
      --arm <x1 arm> [--preflight]

Runs T1o's fit wrapper setup UNCHANGED (fit_phase2.setup: the paper's mse25 loop from its original path, the S2 half
cache, the 25% view, the paper cell copied with id/lr changed), with only these X1 rebinds:
  * T1o's guard / fit-release lookup / fit contract -> this package's (X1 policy flags and validation/fit_<arm>_release.json);
    T1o's S2 data release is read unchanged;
  * outputs -> this package (train.R = X1 package: runs/<cell>/ or validation_fits/<cell>/);
  * the injected cell additionally records kind ('fusion' for the direct arm), initialization='rectangular_identity'
    and the X1 arm, so the loop builds Interface(kind) from the same paper template;
  * interfaces.initial_maps -> the paper's identity_maps (pinned): the maps start at W_i = [I | 0], the direct
    projection at G = F[I | 0] = [F_i | 0] (Interface.initial_fused);
  * direct arm only: interfaces.Reconstruction -> x1_losses.DirectReconstruction (Eq. 5 in G coordinates).
"""
import copy
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x1_common as X  # noqa: E402  (puts the T1o package on sys.path and imports common_t1o as X.T)

T = X.T


def parse():
    argv = sys.argv[1:]
    if '--arm' not in argv:
        raise SystemExit('usage: x1_fit.py --arm <arm> [--preflight]')
    arm = argv[argv.index('--arm') + 1]
    if [a for a in argv if a not in ('--arm', arm, '--preflight')] or arm not in X.ARMS:
        raise SystemExit('usage: x1_fit.py --arm <x1 arm> [--preflight]')
    return arm, '--preflight' in argv


def main():
    arm, preflight = parse()
    a = X.ARMS[arm]
    X.register()
    X.guard('x1_fit_preflight_authorized' if preflight else 'x1_fit_authorized')
    data_key = T.data_contract()                       # T1o's released S2 data (read unchanged)
    contract = X.arm_contract(arm, data_key)
    if not preflight:
        X.require_release(f'fit_{arm}_release.json', contract)
    # Route T1o's own gate calls inside fit_phase2.setup / the loop's release() to X1's.
    t1o_require = T.require_release
    T.guard = lambda stage, optional=None: None        # X1 guard already applied above
    T.arm_contract = lambda arm_, data_key_: X.arm_contract(arm_, data_key_)

    def require_release(name, contract_=None):
        if name.startswith('fit_x1_'):
            return X.require_release(name, contract_)
        return t1o_require(name, contract_)
    T.require_release = require_release

    import fit_phase2
    train, original, argv, rebinds = fit_phase2.setup(arm, preflight)
    t1o_read = train.read

    def x1_read(path):
        value = t1o_read(path)
        if Path(path) == T.MSE25_HERE / 'manifest.json':
            value = copy.deepcopy(value)
            for cell in value['fits']:
                if cell['id'] == a['cell']:
                    cell['kind'] = a['kind']
                    cell['recipe']['initialization'] = a['initialization']
                    cell['rebuttal'].update(package=X.REL, x1_arm=arm, kind=a['kind'], initialization=a['initialization'])
        return value

    train.read = x1_read
    train.R = PKG
    import interfaces
    identity_maps = X.identity_initializer()
    interfaces.initial_maps = identity_maps
    rebinds = rebinds + ['T1o guard/release/contract -> X1', 'train.R -> X1 package', 'injected cell: kind/initialization/x1 arm',
                         'interfaces.initial_maps -> paper identity_maps (pinned)']
    if a['kind'] == 'fusion':
        import x1_losses
        interfaces.Reconstruction = x1_losses.DirectReconstruction
        rebinds.append('interfaces.Reconstruction -> x1_losses.DirectReconstruction')
    import t1o_losses as L
    X.write(PKG / 'provenance' / f"fit{'_preflight' if preflight else ''}_{arm}_{os.environ.get('SLURM_JOB_ID', 'nojob')}.json",
            dict(arm=arm, preflight=preflight, original=str(original), original_sha256=X.sha(original), argv=argv,
                 rebinds=rebinds, contract=contract, x1_package=X.package_hashes(),
                 bundle_sha256=os.environ.get('X1_BUNDLE_SHA256')))
    sys.argv = argv
    with L.dumped(X.run_dir(arm, preflight), extra=dict(arm=arm, preflight=preflight, argv=argv)):
        train.main()


if __name__ == '__main__':
    main()
