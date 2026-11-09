#!/usr/bin/env python3
"""X2 fit wrapper (torchrun, 2 ranks):  x2_fit.py --arm <x2 arm> [--preflight]
Runs L1's fit path UNCHANGED (l1_fit.build_module/install: the paper trainer fit_lora.py with the LR constant, the
historical model module, AUF, data, schedule, clipping, export), with X2 rebinds only:
  * the frozen fusion is rescaled right after the model is built: draft.fc.base *= s (s in {8, 1/8}, exact in bf16);
    the trainable parameters (maps A / delta) keep their paper initialization (identity / zero);
  * HERE -> this package; execution guard -> X2 policy; the fit release -> X2 gate (arm registered + policy flag);
  * identity -> L1 identity with the scale tag appended; source_hashes -> + X2 files + the scale.
"""
import os, sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x2_common as X  # noqa: E402
C = X.C


def main():
    argv = sys.argv[1:]
    arm = argv[argv.index('--arm') + 1] if '--arm' in argv else None
    if arm not in X.ARMS or [a for a in argv if a not in ('--arm', arm, '--preflight')]:
        raise SystemExit('usage: x2_fit.py --arm <x2 arm> [--preflight]')
    preflight = '--preflight' in argv
    a = X.ARMS[arm]
    X.guard('x2_fit_preflight_authorized' if preflight else 'x2_fit_authorized')
    C.ALL_LRS.update(X.EXTRA_LRS)              # in-process only: the extra LR tags of this test
    import l1_fit as L
    mod = L.install(L.build_module(a['lr']), a['lr'], C.SWEEP_SUBSET)
    l1_load, l1_hashes = mod.load_model, mod.source_hashes

    def load_model(size, domain, kind):
        built = l1_load(size, domain, kind)
        (raw, cfg), export, pins = built
        fc = raw.draft_model.fc
        before = fc.base.float().abs().max().item()
        fc.base.mul_(a['scale'])                # exact for powers of two in bf16
        after = fc.base.float().abs().max().item()
        assert abs(after - a['scale'] * before) <= 1e-6 * after, (before, after)
        print(f"X2 scaled frozen fusion by {a['scale']}: max|F| {before:.4f} -> {after:.4f}", flush=True)
        norm = raw.draft_model.hidden_norm
        eps = getattr(norm, 'variance_epsilon', getattr(norm, 'eps', None))
        seen = []

        def log_rms(module, inputs, output):          # read-only: logs the RMS of the fusion output once (eps check)
            if not seen:
                seen.append(1)
                rms = output.detach().float().pow(2).mean(-1).sqrt()
                print(f'X2 fusion-output RMS (first batch): median {rms.median().item():.4g} min {rms.min().item():.4g}; '
                      f'RMSNorm eps {eps}', flush=True)
        fc.register_forward_hook(log_rms)
        return built

    def release(path, contract):
        if not (PKG / 'validation' / f'fit_{arm}_release.json').is_file():
            raise RuntimeError(f'X2 release missing for {arm}')

    mod.HERE = PKG
    mod.execution_guard = lambda preflight=False: None          # X2 guard applied above
    mod.load_model = load_model
    mod.require_release = release
    mod.identity = lambda domain, seed, kind: f"{domain}_subset{seed}_{kind}_lr{a['lr_tag']}_{a['scale_tag']}"
    mod.source_hashes = lambda: dict(l1_hashes(), **X.package_hashes(), **{'x2/scale': repr(a['scale'])})
    manifest = f"rebuttal/runs/l1_lora_sweep_20261107/manifests/4b_{a['domain']}_subset{C.SWEEP_SUBSET}.json"
    sys.argv = ['fit_lora.py', '--manifest', manifest, '--kind', a['kind'], '--size', '4b'] + (['--preflight'] if preflight else [])
    mod.main()


if __name__ == '__main__':
    main()
