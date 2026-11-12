#!/usr/bin/env python3
"""Part B fit wrapper: rerun a T1o arm with checkpoints, through T1o's own fit_phase2.setup (unchanged).

  python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/x7_gap_decomposition_20261111/fit_x7.py \
      --arm {e5_hybrid_l0.1,e5_hybrid_l1,e10_mse25_lr1e-3} [--preflight]

What is reused unchanged: T1o fit_phase2.setup (pins, T1o fit release receipt + arm contract, every T1o rebind: hybrid loss,
HybridCache, Eq. 5 term log, grad-norm log) and the paper loop it loads from its original path.
Rebinds added here (module-level names only):
  common_t1o.guard -> no-op; the X7 policy gate (fit_preflight_authorized / fit_authorized) is checked first instead
  train.R          -> this package (fresh runs/<cell>/ or validation_fits/<cell>/; nothing to resume from)
  train.read       -> T1o's patched read, with <x7>/setup/manifest.json mapped to the path T1o's read redirects
  train.load_training -> the current one (T1o's for hybrid, assets' for mse25) + save of the update-0 checkpoint
  one global optimizer step post-hook: rank 0 saves draft.fc.folded() (BF16, the loop's export expression) and the FP32 maps
  at the README checkpoints. It only reads parameters and the optimizer step count; it draws no random numbers.
T1o instrumentation (Eq. 5 terms, hybrid terms, grad norms) is dumped into this package's run directory.
"""
import json
import os
import socket
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x7 as X  # noqa: E402

sys.path.insert(0, str(X.T1O))
import common_t1o as T  # noqa: E402
import fit_phase2 as FP  # noqa: E402


def install_checkpoints(train, run_dir, ckpts):
    import torch
    from safetensors.torch import save_file
    outdir = run_dir / 'x7_checkpoints'
    state = dict(draft=None, saved=[])

    def save(update, draft):
        if os.environ.get('RANK', '0') != '0' or update not in ckpts:
            return
        outdir.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            folded = draft.fc.folded().detach().cpu().to(torch.bfloat16).contiguous()
            maps = draft.fc.maps().detach().cpu().clone()
        f = outdir / f'update_{update:04d}_fc.safetensors'
        if f.exists():
            raise RuntimeError(f'{f} exists')
        save_file({'fc.weight': folded}, str(f))
        torch.save({'maps': maps, 'update': update}, outdir / f'update_{update:04d}_maps.pt')
        state['saved'].append(dict(update=update, time=time.time()))

    inner = train.load_training

    def load_training(*args):
        raw, draft, cfg = inner(*args)
        state['draft'] = draft
        save(0, draft)
        return raw, draft, cfg

    train.load_training = load_training

    def hook(opt, args, kwargs):
        if state['draft'] is None:
            return
        p0 = opt.param_groups[0]['params'][0]
        step = opt.state[p0]['step']
        save(int(step.item() if hasattr(step, 'item') else step), state['draft'])

    handle = __import__("torch.optim.optimizer", fromlist=["x"]).register_optimizer_step_post_hook(hook)
    return state, handle


def main():
    argv = sys.argv[1:]
    arm = argv[argv.index('--arm') + 1]
    preflight = '--preflight' in argv
    if arm not in X.B_ARMS:
        raise SystemExit(f'{arm} is not an X7 Part B arm')
    X.guard('fit_preflight_authorized' if preflight else 'fit_authorized')
    run_dir = X.run_dir(arm, preflight)
    if os.environ.get('RANK', '0') == '0' and (run_dir / 'x7_checkpoints').exists() and not (run_dir / 'resume.pt').exists():
        raise RuntimeError(f'{run_dir} has checkpoints but no resume state; refusing to mix runs')
    T.guard = lambda stage, optional=None: None
    sys.argv = [sys.argv[0], '--arm', arm] + (['--preflight'] if preflight else [])
    train, original, loop_argv, rebinds = FP.setup(arm, preflight)
    t1o_read = train.read

    def read_x7(path):
        path = Path(path)
        if path == PKG / 'setup/manifest.json':
            return t1o_read(T.PKG / 'setup/manifest.json')
        return t1o_read(path)

    train.R = PKG
    train.read = read_x7
    ckpts = set(X.CKPTS_PREFLIGHT if preflight else X.CKPTS)
    state, _ = install_checkpoints(train, run_dir, ckpts)
    import t1o_losses as L
    if os.environ.get('RANK', '0') == '0':
        run_dir.mkdir(parents=True, exist_ok=True)
        X.write(run_dir / f"x7_provenance_{os.environ.get('SLURM_JOB_ID', 'nojob')}.json",
                dict(arm=arm, preflight=preflight, node=socket.gethostname(), job=os.environ.get('SLURM_JOB_ID'),
                     original=str(original), original_sha256=T.sha(original), loop_argv=loop_argv,
                     t1o_rebinds=rebinds, x7_rebinds=['common_t1o.guard -> X7 gate', 'train.R -> X7', 'train.read -> X7 redirect',
                                                      'train.load_training -> +update-0 checkpoint', 'optimizer step post-hook'],
                     checkpoints=sorted(ckpts), fit_x7_sha256=X.sha(PKG / 'fit_x7.py'), common_x7_sha256=X.sha(PKG / 'common_x7.py'),
                     bundle_sha256=os.environ.get('X7_BUNDLE_SHA256')))
    sys.argv = loop_argv
    with L.dumped(run_dir, extra=dict(arm=arm, preflight=preflight, argv=loop_argv, x7=True)):
        train.main()
    if os.environ.get('RANK', '0') == '0':
        X.write(run_dir / 'x7_checkpoints/saved.json', state['saved'])


if __name__ == '__main__':
    main()
