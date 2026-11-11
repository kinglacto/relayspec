"""Shared feature access for S1/S3/S4 (read-only). Every accessor goes through the paper's own code:

  quarter(c)     -> experiments/dflash_mse25_20260914/cache_view.Cache on T1o's S2 half cache (the exact training view,
                    with the trainer's checked_load assertions re-applied)
  half(c)        -> experiments/dflash_phase2_20260913/data.Cache rooted at the same half cache (50% positions)
  reconstruction -> assets.load_training(c, 'fivew', 'mse', 32): the paper's Reconstruction (frozen fusion F, the drafter's
                    hidden_norm gain and eps) on the source drafter, i.e. exactly the module the E6 fits trained
  eq5_terms      -> the two Eq. 5 terms per position, expressions verbatim from interfaces.Reconstruction.forward
"""
import importlib.util
import sys
from pathlib import Path

import common_x6 as X

T = X.T
_MODS = {}


def phase2():
    p = str(T.OLD)
    if p not in sys.path:
        sys.path.insert(0, p)
    import common  # phase2 common (config, digest, read)
    import data
    return common, data


def config():
    common, _ = phase2()
    c = common.config(T.CONFIG)
    assert T.p2digest(c) == T.CONFIG_REVISION
    return c


def _load(name, path):
    if name not in _MODS:
        spec = importlib.util.spec_from_file_location(name, str(path))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        _MODS[name] = m
    return _MODS[name]


def mse25_sampling():
    phase2()
    p = str(T.MSE25)
    if p not in sys.path:
        sys.path.insert(0, p)
    import sampling  # mse25 quarter sampler (loads the mse50 half sampler from its original path)
    assert Path(sampling.__file__).resolve() == (T.MSE25 / 'sampling.py').resolve()
    return sampling


def quarter(c, n=T.N_ALL):
    sampling = mse25_sampling()
    import cache_view
    assert Path(cache_view.__file__).resolve() == (T.MSE25 / 'cache_view.py').resolve()
    cache_view.HALF = T.HALF
    cache = cache_view.Cache(c, n)
    original = cache.load

    def checked_load(index):   # the trainer's checked_load, verbatim conditions
        row = original(index)
        assert row['fraction'] == .25 and row['segment'] == 'prompt_response'
        assert row['positions'] == sampling.select_positions(row['token_hash'], row['prompt_length'], row['sequence_length'],
                                                             'prompt_response')
        return row

    cache.load = checked_load
    return cache


def half(c, n=T.N_ALL):
    _, data = phase2()
    return data.Cache(c, n, root=T.HALF)


def reconstruction(c):
    phase2()
    import assets
    rec, draft, cfg = assets.load_training(c, 'fivew', 'mse', 32)
    rec.eval()
    return rec


def eq5_terms(rec, x, y):
    """Per-position (layer[..., 5] per-stream relative errors, context relative error), as in the paper forward."""
    import torch
    from torch.nn import functional as F
    import interfaces
    ds = rec.interface.ds
    z = rec.interface.map_features(x)
    layer = interfaces.relative_mse(z.reshape(*z.shape[:-1], 5, ds), y.reshape(*y.shape[:-1], 5, ds))
    context = interfaces.relative_mse(rec.norm(F.linear(z, rec.interface.fusion)), rec.norm(F.linear(y, rec.interface.fusion)))
    return layer, context


def load_maps(run_dir):
    """The five trained maps (5, ds, dt) FP32 from the trainer's parameters.pt."""
    import torch
    state = torch.load(Path(run_dir) / 'parameters.pt', weights_only=True, map_location='cpu')
    (key, value), = [(k, v) for k, v in state.items() if tuple(v.shape) == (5, 2560, 4096)]
    assert key.endswith('W'), key
    return value.float()
