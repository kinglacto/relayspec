"""The only loss-level code this package adds. Everything else (data, positions, init, optimizer, schedule, export) is the
paper's unchanged training loop. Three things live here:

1. install_eq5(mode): the E6 variable. Patches interfaces.Reconstruction.forward (class attribute, in-process only):
     'both'       -> calls the ORIGINAL forward unchanged (paper Eq. 5: mean per-stream D + fused-context D) and, under
                     torch.no_grad(), records the two terms for the training log (no effect on gradients);
     'per_stream' -> loss = example-weighted mean of the per-stream term only (fused term recorded under no_grad);
     'fused'      -> loss = example-weighted mean of the fused-context term only (per-stream term recorded under no_grad).
   The term expressions are copied verbatim from interfaces.Reconstruction.forward; test_cpu.py proves 'both' is
   bit-identical (loss and gradient) to the original and each single-term mode equals the original with the other
   term removed.
2. Hybrid (E5): reconstruction (paper Reconstruction module, FP32 with autocast disabled exactly as in the MSE loop) +
   lambda * the paper's AUF objective (pinned SpecForge OnlineDFlashModel + dflash_auf32 objectives, under the loop's
   BF16 autocast exactly as in the AUF loop). Both losses share the same five maps. HybridCache returns, for the same
   example indices, the dense batch the AUF loop uses and the 25% paired batch the MSE loop uses.
3. install_gradnorm(): records the pre-clip global gradient norm returned by torch.nn.utils.clip_grad_norm_ (the loops
   already call it every update); the return value and the clipping are unchanged.

Logs are written by dump() on rank 0 only; nothing here touches RNG state.
"""
import contextlib
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F


class TermLog:
    """Detached per-call scalars; synchronised to the host every `flush` records."""

    def __init__(self, names, flush=128):
        self.names, self.flush, self.pending, self.values = tuple(names), flush, [], []

    def record(self, *scalars):
        self.pending.append(torch.stack([s.detach().float().reshape(()) for s in scalars]))
        if len(self.pending) >= self.flush:
            self.sync()

    def sync(self):
        if self.pending:
            self.values.extend(torch.stack(self.pending).cpu().tolist())
            self.pending = []

    def as_dict(self):
        self.sync()
        return dict(names=list(self.names), count=len(self.values), values=self.values)


EQ5_LOG = TermLog(('per_stream', 'fused_context'))      # one record per Reconstruction forward (micro-batch, per rank)
HYBRID_LOG = TermLog(('reconstruction', 'auf'))         # one record per Hybrid forward
GRAD_LOG = TermLog(('pre_clip_grad_norm',))             # one record per optimizer update
STATE = dict(eq5=None, original_forward=None, gradnorm=False)


def _reduce(t, mask):
    """Example-equal weighting of interfaces.Reconstruction.forward: mean over each example's positions, then examples."""
    return ((t * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()


def install_eq5(mode, log=EQ5_LOG):
    """Patch interfaces.Reconstruction.forward in the CURRENT process. Must run after the phase2 directory is importable."""
    import interfaces  # the phase2 module object that assets.load_training / fit_cross will import
    if mode not in ('both', 'per_stream', 'fused'):
        raise ValueError(mode)
    cls = interfaces.Reconstruction
    if STATE['original_forward'] is None:
        STATE['original_forward'] = cls.forward
    original = STATE['original_forward']
    if not original.__code__.co_filename.endswith('dflash_phase2_20260913/interfaces.py'):
        raise RuntimeError('Reconstruction.forward is not the paper function')
    relative_mse = interfaces.relative_mse

    def terms(self, x, y):
        # verbatim from interfaces.Reconstruction.forward (lines 2-4 of the method)
        ds = self.interface.ds; z = self.interface.map_features(x)
        layer = relative_mse(z.reshape(*z.shape[:-1], 5, ds), y.reshape(*y.shape[:-1], 5, ds)).mean(-1)
        context = relative_mse(self.norm(F.linear(z, self.interface.fusion)), self.norm(F.linear(y, self.interface.fusion)))
        return layer, context

    if mode == 'both':
        def forward(self, x, y, mask):
            loss = original(self, x, y, mask)
            with torch.no_grad():
                layer, context = terms(self, x, y)
                log.record(_reduce(layer, mask), _reduce(context, mask))
            return loss
    elif mode == 'per_stream':
        def forward(self, x, y, mask):
            ds = self.interface.ds; z = self.interface.map_features(x)
            layer = relative_mse(z.reshape(*z.shape[:-1], 5, ds), y.reshape(*y.shape[:-1], 5, ds)).mean(-1)
            loss = _reduce(layer, mask)
            with torch.no_grad():
                context = relative_mse(self.norm(F.linear(z, self.interface.fusion)), self.norm(F.linear(y, self.interface.fusion)))
                log.record(loss, _reduce(context, mask))
            return loss
    else:
        def forward(self, x, y, mask):
            ds = self.interface.ds; z = self.interface.map_features(x)
            context = relative_mse(self.norm(F.linear(z, self.interface.fusion)), self.norm(F.linear(y, self.interface.fusion)))
            loss = _reduce(context, mask)
            with torch.no_grad():
                layer = relative_mse(z.reshape(*z.shape[:-1], 5, ds), y.reshape(*y.shape[:-1], 5, ds)).mean(-1)
                log.record(_reduce(layer, mask), loss)
            return loss
    forward.__qualname__ = f'Reconstruction.forward[t1o_eq5={mode}]'
    cls.forward = forward
    STATE['eq5'] = mode
    return cls


def install_gradnorm(log=GRAD_LOG):
    """Record the value returned by every torch.nn.utils.clip_grad_norm_ call (pre-clip global norm)."""
    if STATE['gradnorm']:
        return
    original = torch.nn.utils.clip_grad_norm_

    def clip_grad_norm_(*args, **kwargs):
        total = original(*args, **kwargs)
        log.record(total)
        return total

    clip_grad_norm_.__wrapped__ = original
    torch.nn.utils.clip_grad_norm_ = clip_grad_norm_
    STATE['gradnorm'] = True


class Hybrid(torch.nn.Module):
    """E5: loss = Reconstruction(x, y, pmask) [FP32, autocast off] + lam * AUF(input_ids, hidden, loss_mask) [loop autocast].

    `token` is the paper's AUF wrapper returned by assets.load_training(c, 'fivew', 'auf', anchors); `rec` is the paper's
    Reconstruction built on the SAME draft.fc Interface (so both losses train the same five maps)."""

    def __init__(self, token, rec, lam, log=HYBRID_LOG):
        super().__init__()
        if rec.interface is not token.draft_model.fc:
            raise RuntimeError('Hybrid losses must share one Interface')
        self.token, self.rec, self.lam, self.log = token, rec, float(lam), log

    def forward(self, input_ids, hidden_states, loss_mask, x, y, pmask, collect_detailed_metrics=False):
        auf, accuracy, metrics = self.token(input_ids, hidden_states, loss_mask,
                                            collect_detailed_metrics=collect_detailed_metrics)
        device_type = 'cuda' if x.is_cuda else 'cpu'
        with torch.autocast(device_type, enabled=False):
            rec = self.rec(x, y, pmask)
        self.log.record(rec, auf)
        return rec + self.lam * auf, accuracy, metrics


def hybrid_cache_class(base_cache, half_view_cls, select_positions):
    """Build HybridCache on the paper's phase2 data.Cache (dense) and mse25 cache_view.Cache (25% view of the half cache)."""

    class HybridCache(base_cache):
        def __init__(self, c, n, root=None):
            super().__init__(c, n, root=root)
            self.half = half_view_cls(c, n)
            if [r['id'] for r in self.half.rows] != [r['id'] for r in self.rows]:
                raise RuntimeError('dense and half cohorts differ')

        def batch(self, indices, native=False, mse=False):
            if native or mse:
                raise RuntimeError('HybridCache serves the AUF+MSE hybrid only')
            dense = super().batch(indices, native=False, mse=False)
            for i in indices:   # the exact assertion of dflash_mse25_20260914/train.py checked_load
                row = self.half.load(i)
                if not (row['fraction'] == .25 and row['segment'] == 'prompt_response' and row['positions'] ==
                        select_positions(row['token_hash'], row['prompt_length'], row['sequence_length'], 'prompt_response')):
                    raise RuntimeError(f"25% view positions differ for {row['id']}")
            paired = self.half.batch(indices, native=False, mse=True)
            return (*dense, *paired)

    return HybridCache


def dump(out_dir, extra=None):
    """Rank 0 writes instrumentation_<job>.json into the fit's output directory."""
    if os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')) != '0':
        return None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    value = dict(job_id=os.environ.get('SLURM_JOB_ID'), eq5_mode=STATE['eq5'], eq5_terms=EQ5_LOG.as_dict(),
                 hybrid_terms=HYBRID_LOG.as_dict(), grad_norm=GRAD_LOG.as_dict(), extra=extra or {})
    path = out / f"instrumentation_{os.environ.get('SLURM_JOB_ID', 'nojob')}.json"
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value) + '\n')
    tmp.replace(path)
    return path


@contextlib.contextmanager
def dumped(out_dir, extra=None):
    try:
        yield
    finally:
        try:
            dump(out_dir, extra)
        except Exception as error:  # never mask the training error
            print('t1o instrumentation dump failed:', error, flush=True)
