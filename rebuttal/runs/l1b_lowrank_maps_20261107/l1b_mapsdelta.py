"""Correction maps `mapsdelta_r<N>` (README 2.1): five per-stream maps W_i = I + s B_i A_i in front of the paper's fusion
projection F = [F_1 ... F_5], i.e. fc'(x) = sum_i F_i (x_i + s B_i A_i x_i), with the paper's body-LoRA convention:

  B_i in R^{2560 x r} = 0, A_i in R^{r x 2560} = PEFT's default LoRA A init, lora_alpha = 2r, s = alpha / r = 2.

The drafter is unchanged at step 0 (B = 0): the merged export F_i (I + 0) is bit-identical to F, and the training
forward is bit-identical to the paper's identity-initialized maps_full forward (l1b_tests.py T3; on GPU the stage-1
fit preflights must reproduce L1's maps_full preflight step-1 loss exactly, gate G2).

How it enters the paper's code (nothing in experiments/ is edited):
  * MapsDelta subclasses the historical MapProjection of the model module that fit_lora.load_model imports, so the
    paper's unchanged export() takes its `isinstance(draft.fc, MapProjection)` branch and writes
    fc.weight = merged() (F_i (I + s B_i A_i) composed in FP32, the same composition style as the paper's merged()).
  * install_build(model) wraps model.build: build('mapsdelta_r<N>') runs the paper's build('maps_full') unchanged with
    the module global MapProjection bound to a MapsDelta(r) factory for the duration of that call only (the global is
    restored in `finally`). So the draft load, freezing, wrapper, AUF configuration and .cuda() are the paper's, and the
    maps are constructed at exactly the point (and on the same CPU RNG stream) where the paper builds its maps.
    Every other kind goes to the original build; export() and every other module global are untouched.
  * A_i/B_i are created exactly as PEFT 0.20 LoraLayer.update_layer + reset_lora_parameters(init_lora_weights=True)
    create lora_A/lora_B (nn.Linear(2560, r), nn.Linear(r, 2560), kaiming_uniform_(A, a=sqrt(5)), zeros_(B)), cast
    to the base layer's dtype (_move_adapter_to_device_of_base_layer; the fc base is BF16) and then to FP32 as the
    paper's build() does for every trainable LoRA tensor. l1b_tests.py T3 proves A_i equals PEFT's lora_A bit for bit
    from the same RNG state.
  * Forward per stream = PEFT's LoRA forward with the identity as base layer (x + lora_B(lora_A(x)) * scaling), then
    F_i, summed over streams in the paper MapProjection's order.
"""
import math

STREAMS, WIDTH = 5, 2560
ALPHA_PER_RANK = 2               # paper body LoRA: lora_alpha = 2r -> scaling = alpha / r = 2
PREFIX = 'mapsdelta_r'


def rank_of(kind):
    assert kind.startswith(PREFIX), kind
    r = int(kind[len(PREFIX):])
    assert 0 < r <= WIDTH
    return r


def make_class(paper_map_projection):
    """Return MapsDelta as a subclass of the given (historical, unchanged) MapProjection class."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class MapsDelta(paper_map_projection):
        def __init__(self, weight, rank):
            nn.Module.__init__(self)   # not MapProjection.__init__: no identity/PCA tensors are created
            self.register_buffer('base', weight.detach().clone())
            self.rank = rank
            self.lora_alpha = ALPHA_PER_RANK * rank
            self.scaling = self.lora_alpha / rank
            self.A = nn.ParameterList()
            self.B = nn.ParameterList()
            for _ in range(STREAMS):
                lora_a = nn.Linear(WIDTH, rank, bias=False)          # PEFT update_layer: self.lora_A[...] = nn.Linear(in, r)
                lora_b = nn.Linear(rank, WIDTH, bias=False)          # PEFT update_layer: self.lora_B[...] = nn.Linear(r, out)
                nn.init.kaiming_uniform_(lora_a.weight, a=math.sqrt(5))   # PEFT reset_lora_parameters(init_lora_weights=True)
                nn.init.zeros_(lora_b.weight)
                # PEFT _move_adapter_to_device_of_base_layer casts to the base layer's dtype; paper build(): p.data.float()
                self.A.append(nn.Parameter(lora_a.weight.detach().to(device=weight.device, dtype=weight.dtype).float()))
                self.B.append(nn.Parameter(lora_b.weight.detach().to(device=weight.device, dtype=weight.dtype).float()))

        def forward(self, x):
            out = None
            for i in range(STREAMS):
                xx = x[..., i * WIDTH:(i + 1) * WIDTH]; f = self.base[:, i * WIDTH:(i + 1) * WIDTH]
                z = xx + F.linear(F.linear(xx, self.A[i]), self.B[i]) * self.scaling
                y = F.linear(z, f)
                out = y if out is None else out + y
            return out

        def merged(self):
            eye = torch.eye(WIDTH, device=self.base.device, dtype=torch.float32)
            return torch.cat([self.base[:, i * WIDTH:(i + 1) * WIDTH].float() @ (eye + (self.B[i] @ self.A[i]) * self.scaling)
                              for i in range(STREAMS)], dim=1)

    MapsDelta.__qualname__ = MapsDelta.__name__ = 'MapsDelta'
    return MapsDelta


def install_build(model):
    """Wrap model.build (idempotent). Returns the MapsDelta class bound to this module's MapProjection."""
    if getattr(model, '_l1b_mapsdelta', None) is not None:
        return model._l1b_mapsdelta
    paper_build, paper_cls = model.build, model.MapProjection
    cls = make_class(paper_cls)

    def build(kind):
        if not kind.startswith(PREFIX):
            return paper_build(kind)
        rank = rank_of(kind)

        def projection(weight, r0, random_init):
            assert r0 == 0 and random_init is False, 'only the maps_full call of build() may construct the maps'
            return cls(weight, rank)
        model.MapProjection = projection
        try:
            return paper_build('maps_full')
        finally:
            model.MapProjection = paper_cls

    model.build = build
    model._l1b_mapsdelta = cls
    return cls
