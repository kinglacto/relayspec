#!/usr/bin/env python3
"""CPU stand-in for the vLLM 0.28.0 interfaces that l9_body_runtime.py / l9_oracle.py touch (amendment A1, 2026-11-08).
Used by test_cpu.py T12 (each scenario runs in a fresh subprocess with the mock first on sys.path).

Emulated semantics (from the pinned vLLM 0.28.0 sources, README section 11):
  * PunicaWrapperGPU.update_metadata: LoRA ids -> slot indices through lora_index_to_id, id <= 0 -> -1 (no adapter);
    LoRAKernelMeta.prepare_tensors sets no_lora_flag_cpu = all(indices == -1) and fills persistent buffers.
  * lora_shrink / lora_expand: `if no_lora_flag_cpu.item(): return` in Python BEFORE any kernel launch; otherwise the
    kernel computes y[s] = x A_s[slot]^T (shrink, FP32 buffer zeroed first) and y[:, slice_s] += buf[s] B_s[slot]^T
    (expand) for the tokens of each active slot, reading the persistent metadata buffers.
  * CUDA graphs: a kernel exists in a captured graph only if it was launched during capture; replay re-runs exactly
    the captured kernels, which read the metadata buffers as they are at replay time. Python branches are not
    re-evaluated at replay. (GRAPH['mode'] in eager / capture / replay; kernels keyed by op, factor tuple, token count.)
  * Compile cache (bug B of 2026-11-07): GRAPH['stale'] = the executed drafter graph was compiled without the runtime's
    hooks (loaded from another arm's cache entry); its AOT function's source_info then lacks the hook module.
  * DFlashQwen3Model._project_context_kv is the upstream v0.28.0 method verbatim (the runtime patches its source).
The drafter forward mirrors the dummy-run situation of l9_oracle O2 (attention output 0, as with attn_metadata None).

  python3 cpu_mock_vllm.py <workdir> <scenario> <runtime.py>   -> prints one JSON line
"""
import json
import sys
import textwrap
from pathlib import Path

MOCK = {
    'vllm/__init__.py': '',
    'vllm/config.py': '''
import enum
class LoRAConfig:
    def __init__(self, max_loras, max_lora_rank, max_cpu_loras, specialize_active_lora=False):
        self.max_loras, self.max_lora_rank, self.specialize_active_lora = max_loras, max_lora_rank, specialize_active_lora
class CUDAGraphMode(enum.Enum):
    NONE = 0
    PIECEWISE = 1
''',
    'vllm/lora/__init__.py': '',
    'vllm/lora/layers.py': '''
from dataclasses import dataclass
@dataclass
class LoRAMapping:
    index_mapping: tuple
    prompt_mapping: tuple
    is_prefill: bool = False
''',
    'vllm/lora/punica_wrapper/__init__.py': '',
    'vllm/lora/punica_wrapper/punica_gpu.py': '''
import torch
from vllm.graph_emulation import GRAPH, launch
class _Meta:
    def __init__(self, n):
        self.token_lora_mapping = torch.full((n,), -1, dtype=torch.int32)
        self.no_lora_flag_cpu = torch.tensor([False])
        self.n = 0
    def prepare_tensors(self, idx):
        self.token_lora_mapping.fill_(-1)
        self.no_lora_flag_cpu[0] = bool((idx == -1).all())
        self.n = len(idx)
        if not bool(self.no_lora_flag_cpu[0]):
            self.token_lora_mapping[:len(idx)] = idx
class PunicaWrapperGPU:
    def __init__(self, max_num_batched_tokens, max_batches, device, lora_config=None):
        self.token_mapping_meta = _Meta(max_num_batched_tokens)
    def update_metadata(self, mapping, lora_index_to_id, max_loras, vocab_size, **kw):
        to_idx = {i: k for k, i in enumerate(lora_index_to_id)}
        idx = torch.tensor([to_idx[x] if x > 0 else -1 for x in mapping.index_mapping], dtype=torch.int32)
        assert len(idx) <= len(self.token_mapping_meta.token_lora_mapping)
        self.token_mapping_meta.prepare_tensors(idx)
    def add_shrink(self, y, x, lora_a_stacked, scale, **kw):
        meta = self.token_mapping_meta
        x = x.view(-1, x.shape[-1])
        def kernel():
            y.zero_()
            m = meta.token_lora_mapping[:x.shape[0]].long()
            for s, a in enumerate(lora_a_stacked):
                for k in range(a.shape[0]):
                    rows = (m == k).nonzero().flatten()
                    if len(rows):
                        y[s, rows] = (x[rows].float() @ a[k].float().T) * scale
        launch(meta, ('shrink', id(lora_a_stacked), x.shape[0]), kernel)
    def add_expand(self, y, x, lora_b_stacked, output_slices, offset_start=0, add_inputs=True, **kw):
        meta = self.token_mapping_meta
        def kernel():
            m = meta.token_lora_mapping[:x.shape[1]].long()
            off = offset_start
            for s, b in enumerate(lora_b_stacked):
                for k in range(b.shape[0]):
                    rows = (m == k).nonzero().flatten()
                    if len(rows):
                        y[rows, off:off + output_slices[s]] = (y[rows, off:off + output_slices[s]].float()
                                                               + x[s, rows].float() @ b[k].float().T).to(y.dtype)
                off += output_slices[s]
        launch(meta, ('expand', id(lora_b_stacked), x.shape[1]), kernel)
''',
    'vllm/graph_emulation.py': '''
GRAPH = {'mode': 'eager', 'kernels': set(), 'stale': False, 'captured_sizes': set()}
def launch(meta, key, kernel):
    if GRAPH['mode'] == 'replay':
        if key in GRAPH['kernels']:
            kernel()            # captured kernel, live metadata
        return                  # absent from the graph: nothing runs
    if bool(meta.no_lora_flag_cpu.item()):
        return                  # vLLM: Python early return, no launch (and nothing captured)
    if GRAPH['mode'] == 'capture':
        GRAPH['kernels'].add(key)
    kernel()
''',
    'vllm/forward_context.py': '''
import contextlib
from vllm.config import CUDAGraphMode
from vllm.graph_emulation import GRAPH
@contextlib.contextmanager
def set_forward_context(attn_metadata, vllm_config, num_tokens=None, num_tokens_across_dp=None,
                        cudagraph_runtime_mode=CUDAGraphMode.NONE, slot_mapping=None, skip_compiled=False, **kw):
    prev = GRAPH['mode']
    GRAPH['mode'] = 'eager' if (skip_compiled or cudagraph_runtime_mode == CUDAGraphMode.NONE) else 'replay'
    try:
        yield
    finally:
        GRAPH['mode'] = prev
''',
    'vllm/model_executor/__init__.py': '',
    'vllm/model_executor/models/__init__.py': '',
    'vllm/model_executor/models/qwen3_dflash.py': '''
import types
import torch
import torch.nn.functional as F
from vllm.graph_emulation import GRAPH
H, NH, NKV, HD, I, LAYERS, VOCAB = 32, 4, 2, 8, 48, 2, 100
class ops:
    @staticmethod
    def rms_norm(out, x, weight, eps):
        out.copy_((x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(out.dtype))
class Linear(torch.nn.Module):
    def __init__(self, i, o, g):
        super().__init__()
        self.weight = torch.nn.Parameter((torch.randn(o, i, generator=g) / i ** 0.5).bfloat16(), requires_grad=False)
        self.bias = None
    def forward(self, x):
        return F.linear(x, self.weight), None
def call(mod, x):
    if GRAPH['mode'] == 'replay' and GRAPH['stale']:
        return type(mod).forward(mod, x)      # graph compiled without the instance-level hooks
    return mod(x)
class DFlashQwen3Model(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.vocab_size = VOCAB
        self.embed = torch.nn.Embedding(VOCAB, H).requires_grad_(False)
        with torch.no_grad():
            self.embed.weight.copy_(torch.randn(VOCAB, H, generator=g))
        self.embed = self.embed.bfloat16()
        self.fc = Linear(5 * H, H, g)
        self.layers = torch.nn.ModuleList()
        for _ in range(LAYERS):
            layer = torch.nn.Module()
            layer.self_attn, layer.mlp = torch.nn.Module(), torch.nn.Module()
            layer.self_attn.qkv_proj = Linear(H, (NH + 2 * NKV) * HD, g)
            layer.self_attn.o_proj = Linear(NH * HD, H, g)
            layer.mlp.gate_up_proj = Linear(H, 2 * I, g)
            layer.mlp.down_proj = Linear(I, H, g)
            self.layers.append(layer)
        self._hidden_norm_weight = (1 + 0.1 * torch.randn(H, generator=g)).bfloat16()
        self._rms_norm_eps = 1e-6
        self._num_attn_layers, self._num_kv_heads, self._head_dim = LAYERS, NKV, HD
        self.do_not_compile = False
        self.compilation_config = types.SimpleNamespace(traced_files=set())
        self.build_fused()
    def build_fused(self):
        self._fused_kv_weight = torch.cat([l.self_attn.qkv_proj.weight[NH * HD:] for l in self.layers], 0)
        self._fused_kv_bias = None

    def _project_context_kv(
        self,
        context_states: torch.Tensor,
        num_ctx: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # --- Fused KV projection (one GEMM for all layers) ---
        normed_context_states = torch.empty_like(context_states)
        ops.rms_norm(
            normed_context_states,
            context_states,
            self._hidden_norm_weight,
            self._rms_norm_eps,
        )
        all_kv_flat = F.linear(
            normed_context_states, self._fused_kv_weight, self._fused_kv_bias
        )
        # Single contiguous copy that separates K/V and transposes to
        # layer-major layout.  Result: [2, L, num_ctx, nkv, hd] contiguous.
        # Indexing dim-0 gives contiguous [L, num_ctx, nkv, hd] for K and V.
        all_kv = (
            all_kv_flat.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
            .permute(2, 1, 0, 3, 4)
            .contiguous()
        )
        all_k = all_kv[0]  # [L, num_ctx, nkv, hd], contiguous
        all_v = all_kv[1]  # [L, num_ctx, nkv, hd], contiguous
        return all_k, all_v

    def forward(self, input_ids, positions, inputs_embeds=None):
        h = self.embed(input_ids)
        for layer in self.layers:
            qkv, _ = call(layer.self_attn.qkv_proj, h)
            attn = torch.zeros_like(qkv[:, :NH * HD])           # attention without metadata (dummy-run semantics)
            o, _ = call(layer.self_attn.o_proj, attn)
            h = h + o
            gu, _ = call(layer.mlp.gate_up_proj, h)
            gate, up = gu.chunk(2, -1)
            d, _ = call(layer.mlp.down_proj, (F.silu(gate.float()) * up.float()).bfloat16())
            h = h + d
        return h
class DFlashQwen3ForCausalLM(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        self.seed = seed
    def load_weights(self, weights=None):
        self.model = DFlashQwen3Model(self.seed)
        return set()
    def forward(self, input_ids, positions, inputs_embeds=None):
        return self.model(input_ids, positions, inputs_embeds)
''',
    'vllm/v1/__init__.py': '',
    'vllm/v1/spec_decode/__init__.py': '',
    'vllm/v1/spec_decode/dflash.py': '''
import types
import torch
from vllm.config import CUDAGraphMode
from vllm.graph_emulation import GRAPH
class DFlashProposer:
    def __init__(self, model, max_query_tokens=512):
        self.model, self.max_query_tokens, self.vllm_config = model, max_query_tokens, None
        self.input_ids = torch.zeros(max_query_tokens, dtype=torch.long)
        self.positions = torch.zeros(max_query_tokens, dtype=torch.long)
    def set_inputs_first_pass(self, target_token_ids, next_token_ids, target_positions, target_hidden_states,
                              token_indices_to_sample, cad, num_rejected_tokens_gpu):
        return cad.batch_size() * 16, None, cad
    @torch.inference_mode()
    def dummy_run(self, num_tokens, use_cudagraphs=True, is_graph_capturing=False, slot_mappings=None):
        n = min(num_tokens, self.max_query_tokens)
        m = self.model.model
        if is_graph_capturing and getattr(m, 'aot_compiled_fn', None) is None:   # first compile (Dynamo tracing)
            mods = {'vllm.model_executor.models.qwen3_dflash'}
            if not GRAPH['stale']:          # stale: the function was compiled by another arm without the hooks
                for layer in m.layers:
                    for mod in (layer.self_attn.qkv_proj, layer.mlp.down_proj):
                        if 'forward' in vars(mod):                            # instance-level hook gets inlined
                            mods.add(vars(mod)['forward'].__module__)
            info = types.SimpleNamespace(inlined_sources=[types.SimpleNamespace(module=x, content='') for x in sorted(mods)])
            m.aot_compiled_fn = types.SimpleNamespace(source_info=lambda: info)
            m.compilation_config.traced_files.clear()                          # vLLM clears it after hashing
        prev = GRAPH['mode']
        GRAPH['mode'] = 'capture' if is_graph_capturing else 'eager'
        try:
            self.model(input_ids=self.input_ids[:n], positions=self.positions[:n])
        finally:
            GRAPH['mode'] = prev
        if is_graph_capturing:
            GRAPH['captured_sizes'].add(n)
    def _determine_batch_execution_and_padding(self, n, use_cudagraphs=True):
        return (CUDAGraphMode.PIECEWISE if n in GRAPH['captured_sizes'] else CUDAGraphMode.NONE), n, None
    def _get_positions(self, n):
        return self.positions[:n]
''',
    'vllm/v1/worker/__init__.py': '',
    'vllm/v1/worker/lora_model_runner_mixin.py': '''
class LoRAModelRunnerMixin:
    def _set_active_loras(self, prompt_lora_mapping, token_lora_mapping, lora_requests, *a, **kw):
        self.sd_last_mapping = (tuple(prompt_lora_mapping), tuple(token_lora_mapping))
''',
    'batch_worker.py': '''
class BatchWorker:
    def sd_kernel_check(self):
        return {'passed': True, 'checks': [], 'mode': 'body'}
''',
}


def write_mock(root):
    root = Path(root)
    for rel, src in MOCK.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(src).lstrip('\n'))
    return root


def scenario(work, name, runtime_path):
    """Run one scenario in this (fresh) process. Returns a JSON-able dict of measured relative errors."""
    import importlib.util
    import os
    import types
    import torch
    from safetensors.torch import save_file
    from vllm.graph_emulation import GRAPH
    from vllm.model_executor.models import qwen3_dflash as Q
    from vllm.v1.spec_decode.dflash import DFlashProposer
    from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin
    work = Path(work)
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(7)
    rank = 128
    native = Q.DFlashQwen3Model(0)
    dims = {'q_proj': (Q.NH * Q.HD, Q.H), 'k_proj': (Q.NKV * Q.HD, Q.H), 'v_proj': (Q.NKV * Q.HD, Q.H),
            'o_proj': (Q.H, Q.NH * Q.HD), 'gate_proj': (Q.I, Q.H), 'up_proj': (Q.I, Q.H), 'down_proj': (Q.H, Q.I)}
    split = {'q_proj': ('self_attn.qkv_proj', 0), 'k_proj': ('self_attn.qkv_proj', Q.NH * Q.HD),
             'v_proj': ('self_attn.qkv_proj', (Q.NH + Q.NKV) * Q.HD), 'o_proj': ('self_attn.o_proj', 0),
             'gate_proj': ('mlp.gate_up_proj', 0), 'up_proj': ('mlp.gate_up_proj', Q.I), 'down_proj': ('mlp.down_proj', 0)}
    bscale = {'scale_twice': 2.0, 'scale_missing': 0.5}.get(name, 1.0)    # sabotage: bank B != the evaluated factors
    bank = {'domains': ['math', 'kicad', 'nanocoder'], 'rank': rank, 'alpha': 2 * rank, 'layers': {}}
    merged = [{}, {}, {}]
    for i in range(Q.LAYERS):
        bank['layers'][str(i)] = {}
        for n, (o, k) in dims.items():
            a = (torch.randn(3, rank, k, generator=g) / k ** 0.5).bfloat16()
            b = (torch.randn(3, o, rank, generator=g) * 0.02 / rank ** 0.5).bfloat16()
            bank['layers'][str(i)][n] = {'A': a, 'B': (b.float() * bscale).bfloat16()}
            attr, off = split[n]
            mod = native.layers[i]
            for part in attr.split('.'):
                mod = getattr(mod, part)
            w = mod.weight[off:off + o].float()
            group = 'self_attn' if n in ('q_proj', 'k_proj', 'v_proj', 'o_proj') else 'mlp'
            for s in range(3):     # merged export = BF16(W + (alpha/r) B A), as the L1 export
                merged[s][f'layers.{i}.{group}.{n}.weight'] = (w + 2.0 * b[s].float() @ a[s].float()).bfloat16().contiguous()
    torch.save(bank, work / 'bank.pt')
    slots = []
    for s in range(3):
        save_file(merged[s], str(work / f'merged{s}.safetensors'))
        slots.append(dict(slot=s, domain=bank['domains'][s], path=str(work / f'merged{s}.safetensors')))
    (work / 'oracle.json').write_text(json.dumps(dict(slots=slots)))
    os.environ.update(SD_BODY_BANK=str(work / 'bank.pt'), SD_MAX_NUM_SEQS='32', SD_L9_ORACLE=str(work / 'oracle.json'))
    GRAPH['stale'] = name == 'stale_cache'
    spec = importlib.util.spec_from_file_location('l9_body_runtime' if 'l9_' in Path(runtime_path).name else 'body_runtime', runtime_path)
    rt = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rt
    spec.loader.exec_module(rt)
    rt.install()
    draft = Q.DFlashQwen3ForCausalLM(0)
    draft.load_weights()
    prop = DFlashProposer(draft)
    for n in (16, 64):                       # engine start-up: compile + CUDA-graph capture inside dummy_run
        prop.dummy_run(n, is_graph_capturing=True)
    res = dict(scenario=name, runtime=Path(runtime_path).name)
    # one real proposal for a KiCad request (target LoRA id 2): the runtime's set_inputs_first_pass sets the map
    runner = types.SimpleNamespace(drafter=prop)
    LoRAModelRunnerMixin._set_active_loras(runner, (2,), (2,) * 8, set())
    draft.sd_token_mapping = (2,) * 8          # set by the paper's batch_runtime._set_active_loras in the real stack
    cad = types.SimpleNamespace(query_start_loc_cpu=torch.tensor([0, 8]), batch_size=lambda: 1)
    try:
        prop.set_inputs_first_pass(None, None, None, None, None, cad, None)
        res['first_proposal'] = 'ok'
    except AssertionError as e:
        res['first_proposal'] = f'AssertionError: {e}'
    def plain():                             # a drafter built WITHOUT the runtime's patched load_weights (no hooks)
        d = Q.DFlashQwen3ForCausalLM(0)
        d.model = Q.DFlashQwen3Model(0)
        return d
    ref = plain()                            # merged KiCad export served as a plain drafter (paper 'pooled')
    for i, layer in enumerate(ref.model.layers):
        for attr, names in (('self_attn.qkv_proj', ('q_proj', 'k_proj', 'v_proj')), ('self_attn.o_proj', ('o_proj',)),
                            ('mlp.gate_up_proj', ('gate_proj', 'up_proj')), ('mlp.down_proj', ('down_proj',))):
            mod = layer
            for part in attr.split('.'):
                mod = getattr(mod, part)
            group = attr.split('.')[0]
            mod.weight.data = torch.cat([merged[1][f'layers.{i}.{group}.{n}.weight'] for n in names])
    ref.model.build_fused()
    ids = torch.randint(0, Q.VOCAB, (16,), generator=g)
    prop.input_ids[:16] = ids
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import set_forward_context

    def rel(a, b):
        return float((a.float() - b.float()).norm() / b.float().norm())
    with torch.inference_mode():
        LoRAModelRunnerMixin._set_active_loras(runner, (2,), (2,) * 8, set())
        if hasattr(draft, 'sd_body_query'):
            from vllm.lora.layers import LoRAMapping
            draft.sd_body_query.update_metadata(LoRAMapping((2,) * 16, (2,)), [1, 2, 3], 3, 151936)
        want = ref(input_ids=ids, positions=prop.positions[:16])
        with set_forward_context(None, None, cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE):
            graph = draft(input_ids=prop.input_ids[:16], positions=prop.positions[:16])
        with set_forward_context(None, None, skip_compiled=True):
            eager = draft(input_ids=prop.input_ids[:16], positions=prop.positions[:16])
        base = plain()(input_ids=ids, positions=prop.positions[:16])
        res.update(served_graph_vs_merged=rel(graph, want), eager_vs_merged=rel(eager, want),
                   native_vs_merged=rel(base, want), lora_kernels_captured=len(GRAPH['kernels']))
        # context K/V (eager path in vLLM): patched _project_context_kv vs the merged fused K/V
        x = torch.randn(10, Q.H, generator=g).bfloat16()
        if hasattr(draft, 'sd_body_context'):
            from vllm.lora.layers import LoRAMapping
            draft.sd_body_context.update_metadata(LoRAMapping((2,) * 10, (2,)), [1, 2, 3], 3, 151936)
        k1, v1 = draft.model._project_context_kv(x, 10, Q.LAYERS, Q.NKV, Q.HD)
        k2, v2 = ref.model._project_context_kv(x, 10, Q.LAYERS, Q.NKV, Q.HD)
        res['context_kv_vs_merged'] = rel(torch.stack([k1, v1]), torch.stack([k2, v2]))
    res['hooks_compiled'] = rt.hooks_compiled(draft) if hasattr(rt, 'hooks_compiled') else None
    if True:
        import l9_oracle      # package file; imports l9_body_runtime (the installed one for the A1 runtime)
        worker = types.SimpleNamespace(model_runner=types.SimpleNamespace(drafter=prop))
        o = l9_oracle.run(worker)
        res['oracle'] = dict(passed=o['passed'], problems=[p[:160] for p in o['problems']], hooks_compiled=o.get('hooks_compiled'),
                             worst_scale_deviation=o.get('worst_scale_deviation'), worst_out=o.get('worst_out'),
                             graph=[{k: v for k, v in r.items() if k in ('tokens', 'graph_vs_eager', 'adapter_effect_graph',
                                                                          'adapter_effect_eager', 'mixed_vs_per_adapter',
                                                                          'replay_changed_ids', 'passed')} for r in o.get('graph', [])])
        if hasattr(rt, 'install_oracle'):
            import batch_worker
            k = batch_worker.BatchWorker.sd_kernel_check(worker)
            res['kernel_check_wrapped'] = dict(passed=k['passed'], has_l9_oracle='l9_oracle' in k)
    return res


if __name__ == '__main__':
    work, name, runtime = sys.argv[1], sys.argv[2], sys.argv[3]
    print(json.dumps(scenario(work, name, runtime)))
