#!/usr/bin/env python3
"""X6 fit wrapper (S2 seeds, S4 instrumented rerun). torchrun entry point, 2 ranks, exactly like T1o's E6 fits:

  python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/x6_eq5_mechanics_20261110/fit_x6.py \
      --arm <arm> [--preflight]

The loop is the paper's own experiments/dflash_mse25_20260914/train.py executed from its original path (sha256-pinned),
with T1o's E6 rebinding (fit_phase2.setup, mse25 branch) reproduced here because T1o's setup() is gated on T1o arms:
  train.R -> this package; train.read -> original read (mse25 manifest + one injected cell: a deep copy of the paper cell
  T1_mse25_n16384_e3_lr0.001 with only id changed and a 'rebuttal' block naming arm/eq5/seed); train.release -> X6 gate;
  train.HERE -> T1o mse25_view (its gate, read-only); cache_view.HALF -> T1o S2 half cache (read-only);
  interfaces.Reconstruction.forward -> t1o_losses.install_eq5(mode) (unchanged T1o code); clip_grad_norm_ recorder.
X6 additions (the only new rebinding):
  seed  : interfaces.initial_maps -> same function with seed 42 replaced by the arm seed (asserts it is called with 42);
          train.random -> shim whose Random(42+epoch) is random.Random(seed+epoch). For seed 42 both are the identity
          (tests/test_cpu.py proves bit-identical maps, order and first-update loss/gradient).
  index : train.Cache -> subclass that records the example indices of every batch (rank-local), for the order audit.
  S4    : per-position recorder (detached; after the loss is computed) of ||y_i||^2, ||W_i h_i - y_i||^2, ||h_i||^2 per
          stream, fused-context error and ||F y||^2, ||N||-free fused norms; early stop after max_updates updates.
"""
import copy
import os
import random as _random
import sys
import types
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6 as X  # noqa: E402
T = X.T

INDEX_LOG = []      # (step-local call count, indices) per batch on this rank
S4 = dict(count=0, stop=None, buf=[], shard=0, out=None)


class StopS4(Exception):
    pass


def parse():
    argv = sys.argv[1:]
    if '--arm' not in argv:
        raise SystemExit('usage: fit_x6.py --arm <arm> [--preflight]')
    arm = argv[argv.index('--arm') + 1]
    if arm not in X.ARMS or [a for a in argv if a not in ('--arm', arm, '--preflight')]:
        raise SystemExit(f'bad arguments {argv}')
    return arm, '--preflight' in argv


def injected_cell(manifest, arm):
    a = X.ARMS[arm]
    cells = {c['id']: c for c in manifest['fits']}
    cell = copy.deepcopy(cells[a['base_cell']])
    cell['id'] = a['cell']
    cell['recipe']['examples'] = a['examples']
    cell['rebuttal'] = dict(package=X.REL, arm=arm, study=a['study'], eq5=a['eq5'], seed=a['seed'], examples=a['examples'],
                            base_cell=a['base_cell'], t1o_reference_arm=a['t1o_arm'])
    return cell


def seed_shims(interfaces, seed):
    """Return (initial_maps replacement, random-module shim). Identity for seed 42."""
    original = interfaces.initial_maps

    def initial_maps(ds, dt, seed_arg=42, device='cpu'):
        if seed_arg != 42:
            raise RuntimeError('initial_maps called with a non-paper seed')
        return original(ds, dt, seed, device=device)

    initial_maps.__wrapped__ = original

    class _Random(_random.Random):
        def __init__(self, x=None):
            if not isinstance(x, int) or not 42 <= x < 42 + 16:
                raise RuntimeError(f'unexpected shuffle seed {x}')
            super().__init__(x - 42 + seed)

    shim = types.SimpleNamespace(Random=_Random)
    return initial_maps, shim


def install_s4(interfaces, max_updates, out_dir):
    """Wrap the (already eq5-patched) Reconstruction.forward with a detached per-position recorder + early stop."""
    import torch
    from torch.nn import functional as F
    cls = interfaces.Reconstruction
    inner = cls.forward
    S4.update(stop=2 * max_updates, out=Path(out_dir))

    def forward(self, x, y, mask):
        if S4['count'] >= S4['stop']:
            raise StopS4()
        call = S4['count']
        S4['count'] += 1
        loss = inner(self, x, y, mask)
        with torch.no_grad():
            ds = self.interface.ds
            z = self.interface.map_features(x)
            zs, ys = z.reshape(*z.shape[:-1], 5, ds), y.reshape(*y.shape[:-1], 5, ds)
            hs = x.float().reshape(*x.shape[:-1], 5, -1)
            fz, fy = F.linear(z, self.interface.fusion), F.linear(y, self.interface.fusion)
            ctx = interfaces.relative_mse(self.norm(fz), self.norm(fy))
            rec = dict(ysq=ys.square().sum(-1), rsq=(zs - ys).square().sum(-1), hsq=hs.square().sum(-1),
                       ctx=ctx, fysq=fy.square().sum(-1), fzsq=fz.square().sum(-1))
            m = mask.bool()
            S4['buf'].append(dict(call=call, idx=list(INDEX_LOG[-1][1]) if INDEX_LOG else None,
                                  npos=m.sum(-1).tolist(), **{k: v[m].float().cpu() for k, v in rec.items()}))
        if len(S4['buf']) >= 512:
            flush_s4()
        return loss

    forward.__qualname__ = inner.__qualname__ + '[x6_s4]'
    cls.forward = forward


def flush_s4():
    import torch
    if not S4['buf']:
        return
    rank = os.environ.get('RANK', '0')
    S4['out'].mkdir(parents=True, exist_ok=True)
    path = S4['out'] / f"s4_rank{rank}_shard{S4['shard']:03d}.pt"
    tmp = path.with_suffix('.tmp')
    torch.save(S4['buf'], tmp)
    tmp.replace(path)
    S4['buf'], S4['shard'] = [], S4['shard'] + 1


def setup(arm, preflight):
    a = X.ARMS[arm]
    T.verify_pins('fit')
    X.guard('preflight_authorized' if preflight else ('s4_authorized' if a['s4'] else 'fit_authorized'))
    if not preflight:
        X.require_release(f'fit_{arm}_release.json', X.arm_contract(arm))
    import t1o_losses as L
    original = T.MSE25 / 'train.py'
    train = T.load_original(original, 'x6_mse25_train')
    original_read = train.read

    def patched_read(path):
        path = Path(path)
        if path == T.MSE25_HERE / 'manifest.json':
            value = copy.deepcopy(original_read(T.MSE25 / 'manifest.json'))
            value['fits'].append(injected_cell(value, arm))
            return value
        return original_read(path)

    def release(c, stage):
        if stage != 'train' or c.get('pair') != 'T1' or T.p2digest(c) != T.CONFIG_REVISION:
            raise RuntimeError(f'unexpected release request {stage}')
        X.require_release(f'fit_{arm}_release.json', X.arm_contract(arm))

    train.R = PKG
    train.read = patched_read
    train.release = release
    train.HERE = T.MSE25_HERE
    sys.modules['cache_view'].HALF = T.HALF
    rebinds = ['train.R -> X6 package', 'train.read -> original read + injected seed cell', 'train.release -> X6 gate',
               'train.HERE -> T1o mse25_view', 'cache_view.HALF -> T1o S2 half cache']
    L.install_eq5(a['eq5'])
    rebinds.append(f"interfaces.Reconstruction.forward -> t1o_losses eq5={a['eq5']}")
    import interfaces
    initial_maps, shim = seed_shims(interfaces, a['seed'])
    interfaces.initial_maps = initial_maps
    train.random = shim
    rebinds += [f"interfaces.initial_maps -> seed {a['seed']}", f"train.random.Random(42+e) -> Random({a['seed']}+e)"]
    base_cache = train.Cache

    class IndexedCache(base_cache):
        def batch(self, indices, native=False, mse=False):
            INDEX_LOG.append((len(INDEX_LOG), [int(i) for i in indices]))
            return super().batch(indices, native=native, mse=mse)

    train.Cache = IndexedCache
    rebinds.append('train.Cache -> index-recording subclass')
    if a['s4']:
        updates = X.S4_PREFLIGHT_UPDATES if preflight else a['max_updates']
        install_s4(interfaces, updates, X.run_dir(arm, preflight) / 's4')
        rebinds.append(f's4 per-position recorder, stop after {updates} updates')
    L.install_gradnorm()
    rebinds.append('torch.nn.utils.clip_grad_norm_ -> recording wrapper')
    argv = [str(original), '--config', str(T.CONFIG), '--cell', a['cell'], '--loss', 'mse', '--segment', 'prompt_response']
    if preflight:
        argv.append('--preflight')
    return train, original, argv, rebinds


def main():
    arm, preflight = parse()
    train, original, argv, rebinds = setup(arm, preflight)
    import t1o_losses as L
    X.provenance(f"fit{'_preflight' if preflight else ''}_{arm}",
                 extra=dict(original=str(original), original_sha256=T.sha(original), argv=argv, rebinds=rebinds))
    sys.argv = argv
    out = X.run_dir(arm, preflight)
    stopped = False
    try:
        with L.dumped(out, extra=dict(arm=arm, preflight=preflight, argv=argv, x6=X.ARMS[arm])):
            train.main()
    except StopS4:
        stopped = True
    finally:
        rank = os.environ.get('RANK', '0')
        if X.ARMS[arm]['s4']:
            flush_s4()
        X.write(out / f"x6_indices_rank{rank}_{os.environ.get('SLURM_JOB_ID', 'nojob')}.json",
                dict(arm=arm, rank=int(rank), stopped_early=stopped, batches=INDEX_LOG))
    if stopped:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()
        print(f'X6_S4_STOPPED_AFTER_UPDATES {S4["stop"] // 2}', flush=True)


if __name__ == '__main__':
    main()
