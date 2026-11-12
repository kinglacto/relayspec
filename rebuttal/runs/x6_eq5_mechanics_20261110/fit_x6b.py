#!/usr/bin/env python3
"""X6B fit wrapper (README A3): fit_x6.py's setup and main, unchanged, for the LR-sweep arms of common_x6b, plus the X7
checkpoint hook (maps only).

  python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/x6_eq5_mechanics_20261110/fit_x6b.py \
      --arm <kind>_lr<tag> [--preflight]

In-process rebinds (module-level names only; no file is edited):
  common_x6.ARMS          += common_x6b.ARMS (seed 42, 16,384 examples, base cell T1_mse25_n16384_e3_lr0.001)
  fit_x6.injected_cell    -> the original + recipe.lr = arm LR (+ 'rebuttal.lr' note). For LR 1e-3 the recipe is the paper's.
  common_x6.guard / require_release / arm_contract -> the X6B policy file / validation_x6b receipts / X6B contract
  train.load_training     -> the current one + save of the update-0 maps
  one global optimizer step post-hook: rank 0 saves the FP32 maps (draft.fc.maps()) at common_x6b.CKPTS (preflight: 0..3).
  The hook only reads parameters and the optimizer step count; it draws no random numbers and changes nothing.
"""
import os
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6b as B  # noqa: E402
import fit_x6 as F6  # noqa: E402

X = B.X
SAVED = []


def install_checkpoints(train, run_dir, ckpts):
    import torch
    outdir = run_dir / 'x6b_checkpoints'
    state = dict(draft=None)

    def save(update, draft):
        if os.environ.get('RANK', '0') != '0' or update not in ckpts:
            return
        outdir.mkdir(parents=True, exist_ok=True)
        f = outdir / f'update_{update:04d}_maps.pt'
        if f.exists():
            raise RuntimeError(f'{f} exists')
        with torch.no_grad():
            maps = draft.fc.maps().detach().float().cpu().clone()
        tmp = f.with_suffix('.tmp')
        torch.save({'maps': maps, 'update': update}, tmp)
        tmp.replace(f)
        SAVED.append(dict(update=update, time=time.time()))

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

    from torch.optim.optimizer import register_optimizer_step_post_hook
    register_optimizer_step_post_hook(hook)


def main():
    argv = sys.argv[1:]
    if '--arm' not in argv:
        raise SystemExit('usage: fit_x6b.py --arm <arm> [--preflight]')
    arm = argv[argv.index('--arm') + 1]
    if arm not in B.ARMS or [a for a in argv if a not in ('--arm', arm, '--preflight')]:
        raise SystemExit(f'bad arguments {argv}')
    preflight = '--preflight' in argv
    X.ARMS.update({k: dict(v) for k, v in B.ARMS.items()})
    original_injected = F6.injected_cell

    def injected_cell(manifest, a):
        cell = original_injected(manifest, a)
        cell['recipe']['lr'] = B.ARMS[a]['lr']
        cell['rebuttal'].update(lr=B.ARMS[a]['lr'], package_x6b='common_x6b/fit_x6b (README A3)')
        return cell

    F6.injected_cell = injected_cell
    X.guard = B.guard
    X.require_release = B.require_release
    X.arm_contract = B.arm_contract
    X.run_dir = B.run_dir
    run_dir = B.run_dir(arm, preflight)
    if os.environ.get('RANK', '0') == '0' and (run_dir / 'x6b_checkpoints').exists():
        raise RuntimeError(f'{run_dir} already has checkpoints; refusing to mix runs (no resume in X6B)')
    sys.argv = [sys.argv[0], '--arm', arm] + (['--preflight'] if preflight else [])
    train, original, loop_argv, rebinds = F6.setup(arm, preflight)
    if not B.ARMS[arm].get('screen'):   # A4: the 4,096-trajectory screen fits run without the checkpoint hook
        install_checkpoints(train, run_dir, set(B.CKPTS_PREFLIGHT if preflight else B.CKPTS))
    rebinds += ['fit_x6.injected_cell -> + recipe.lr', 'X6B policy/receipts/contract',
                'train.load_training -> + update-0 maps', 'optimizer step post-hook (maps at CKPTS)']
    import t1o_losses as L
    X.provenance(f"x6b_fit{'_preflight' if preflight else ''}_{arm}",
                 extra=dict(original=str(original), original_sha256=T_sha(original), argv=loop_argv, rebinds=rebinds,
                            fit_x6b_sha256=X.sha(PKG / 'fit_x6b.py'), common_x6b_sha256=X.sha(PKG / 'common_x6b.py')))
    sys.argv = loop_argv
    try:
        with L.dumped(run_dir, extra=dict(arm=arm, preflight=preflight, argv=loop_argv, x6b=B.ARMS[arm])):
            train.main()
    finally:
        rank = os.environ.get('RANK', '0')
        X.write(run_dir / f"x6_indices_rank{rank}_{os.environ.get('SLURM_JOB_ID', 'nojob')}.json",
                dict(arm=arm, rank=int(rank), batches=F6.INDEX_LOG))
        if rank == '0':
            X.write(run_dir / f"x6b_checkpoints_saved_{os.environ.get('SLURM_JOB_ID', 'nojob')}.json", SAVED)


def T_sha(p):
    return X.sha(p)


if __name__ == '__main__':
    main()
