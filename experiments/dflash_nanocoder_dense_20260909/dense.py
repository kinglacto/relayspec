"""Custom deterministic dense tiling; upstream attention, labels and CE unchanged.

The initial response token is a clean anchor. Every subsequent response token
is a label exactly once. This is not all possible overlapping anchor windows.
"""
import types
import torch

def install(model):
    def fixed(self, seq_len, loss_mask, device, max_valid_anchors=None):
        return self.dense_anchors, self.dense_keep
    model._sample_anchor_positions = types.MethodType(fixed, model)

def chunks(mask, chunk_blocks=64):
    assert chunk_blocks > 0
    positions = [row.nonzero().flatten().tolist() for row in mask.cpu()]
    for p in positions:
        assert len(p) >= 2, 'Canonical DFlash requires two response tokens'
        assert p == list(range(p[0], p[-1]+1)), 'Response mask must be contiguous'
    starts = [list(range(p[0], p[-1], 15)) for p in positions]
    total = sum(len(p)-1 for p in positions)
    plan = []
    for offset in range(0, max(map(len, starts)), chunk_blocks):
        width = min(chunk_blocks, max(map(len, starts))-offset)
        anchors = torch.zeros((len(starts), width), dtype=torch.long, device=mask.device)
        keep = torch.zeros_like(anchors, dtype=torch.bool)
        den = 0
        end = 0
        for i, row in enumerate(starts):
            selected = row[offset:offset+width]
            if selected:
                anchors[i,:len(selected)] = torch.tensor(selected, device=mask.device)
                keep[i,:len(selected)] = True
                den += sum(min(15, positions[i][-1]-a) for a in selected)
                end = max(end, selected[-1]+16)
        plan.append((anchors, keep, den, min(mask.shape[1], end)))
    assert sum(x[2] for x in plan) == total
    return plan, total
