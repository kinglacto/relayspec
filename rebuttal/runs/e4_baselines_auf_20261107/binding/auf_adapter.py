"""E4 G1 adapter (2026-11-07): the partner's AUF, called exactly as the partner trainers call it.

Partner path (pinned in binding/partner_binding.json):
  build.build(..., objective="auf")  ->  objectives_auf.configure(wrapper, "auf")  binds
  objectives_auf._dflash_objective_chunk_terms as wrapper._dflash_objective_chunk_terms; the upstream
  OnlineDFlashModel.forward (SpecForge, vendored in the partner tree) then computes
      terms = checkpointed_chunk_reduce(chunk_terms, hidden_4d, target_ids, weight_mask, predecessor_ids,
                                        chunk_size=objective_chunk_blocks (=2 in build.py), dim=1)
      loss  = _compose_token_objective(...)  (lk_loss_type None -> ce_loss_num)  /  loss_den.clamp_min(tiny)
This is the code path of the Table 6 RelaySpec+AUF and SD2+AUF (frozen) fits; E4's two AUF arms use the same one.

Here the stub model has lm_head = identity, so the `hidden` passed in are the logits; nothing of the partner code is
re-implemented. auf_reference.py calls loss(logits[B,N,S,V], target_ids[B,N,S], weight_mask[B,N,S]).
"""
import sys
import types
from pathlib import Path


def _partner_root():
    for p in sys.path:
        if p and (Path(p) / 'objectives_auf.py').is_file() and (Path(p) / 'SpecForge/specforge').is_dir():
            return Path(p).resolve()
    raise RuntimeError('partner root (objectives_auf.py + SpecForge/) not on sys.path; pass --partner-root')


ROOT = _partner_root()
# build.py does sys.path.insert(0, ROOT/"SpecForge"); use the partner's vendored SpecForge, not any copy imported earlier
for name in [m for m in sys.modules if m == 'specforge' or m.startswith('specforge.')]:
    del sys.modules[name]
sys.path.insert(0, str(ROOT / 'SpecForge'))
sys.path.insert(0, str(ROOT))
import objectives_auf  # noqa: E402  (partner file)
from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel  # noqa: E402
from specforge.core.chunking import checkpointed_chunk_reduce  # noqa: E402

OBJECTIVE_CHUNK_BLOCKS = 2   # build.py: OnlineDFlashModel(..., objective_chunk_blocks=2, loss_type="dflash"), lk_loss_type default None


def loss(logits, target_ids, weight_mask):
    import torch
    stub = types.SimpleNamespace(lm_head=torch.nn.Identity(), draft_model=types.SimpleNamespace(),
                                 lk_loss_type=None, _selector_objective_enabled=False)
    objectives_auf.configure(stub, 'auf')
    predecessor_ids = torch.cat([target_ids[:, :, :1], target_ids[:, :, :-1]], dim=-1)   # as in OnlineDFlashModel.forward
    t = checkpointed_chunk_reduce(stub._dflash_objective_chunk_terms, logits, target_ids, weight_mask, predecessor_ids,
                                  chunk_size=OBJECTIVE_CHUNK_BLOCKS, dim=1)
    num = OnlineDFlashModel._compose_token_objective(stub, t[0], t[1], t[3], t[5])
    den = t[2]
    return num / den.clamp_min(torch.finfo(den.dtype).tiny)
