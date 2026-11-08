"""L9 amendment A1 (2026-11-08) oracle for the body arm, run in the serving worker by the kernel check that
l9_body_runtime.install_oracle() adds to the paper's BatchWorker.sd_kernel_check (gate cells; benchmark.py --tag gate).

Why: the paper kernel check compares each Punica projection with x A^T B^T built from the SAME resident factors,
eagerly. It cannot see a wrong scale/orientation/slice relative to the evaluated export, a hook that is not in the
graph vLLM executes, or kernels missing from captured CUDA graphs -- the 2026-11-07 G3b failure passed it.

O1 merged-export module oracle (every adapted module type: fused q/k/v, o, fused gate/up, down in every layer, and
   DFlash's fused context K/V projection): the INSTALLED path (patched module forward / patched _project_context_kv,
   i.e. base GEMM + vLLM Punica with a per-token adapter map) vs F.linear with the MERGED export weights of the adapter
   in that bank slot (the evaluated L1 export read from disk; path list in $SD_L9_ORACLE written by l9_serve.py,
   permutation-aware). Per adapter and for a mixed per-token map. Gated: least-squares scale of the adapter delta
   (out - native) on the merged export's delta within 1 +- SCALE_TOL, and output relative error <= OUT_TOL. CPU
   calibration on the real KiCad tensors (README section 11): correct path scale 0.9994-0.9997, output error 0.0029;
   adapter missing -> scale 0.00; alpha/r scale missing -> 0.50, applied twice -> 2.00; k/v slices swapped -> 0.70;
   gate/up slices swapped -> 0.006; context k/v pairing swapped -> 0.0005. (The output error alone is too weak: an
   adapter changes a module output by only 6-11%; the delta's plain relative error is reported but not gated because
   the BF16 rounding of the merged export is 3-5% of a small delta.)
O2 compiled/CUDA-graph path: the drafter forward exactly as vLLM runs it in a proposal (proposer buffers, the
   dispatcher's cudagraph mode/padding for the size, forward context as in DFlashProposer.dummy_run) vs the eager
   forward with the same hooks and metadata (skip_compiled), at captured sizes, per adapter and for a mixed map;
   the graph path must show >= GRAPH_EFFECT_RATIO of the eager path's adapter-on vs adapter-off difference (the
   2026-11-07 defects give exactly 0); replay must follow changed adapter ids. (Attention runs without metadata
   here, as in vLLM's dummy runs, so this path exercises the MLP adapters; O1 covers every module's arithmetic.)
O3 the AOT-compiled drafter function vLLM executes inlined l9_body_runtime (l9_body_runtime.hooks_compiled; None =
   undetermined, then O2 alone decides).
Every part records its numbers; an exception is recorded as a failure (the gate job continues and the audit fails).
"""
import json
import os

SCALE_TOL = 0.05
OUT_TOL = 0.01
GRAPH_TOL = 0.02
MIN_EFFECT = 1e-3
GRAPH_EFFECT_RATIO = 0.5
MODULES = (('self_attn.qkv_proj', ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj')),
           ('self_attn.o_proj', ('self_attn.o_proj',)),
           ('mlp.gate_up_proj', ('mlp.gate_proj', 'mlp.up_proj')),
           ('mlp.down_proj', ('mlp.down_proj',)))
VOCAB = 151936


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def resolve(obj, dotted):
    for part in dotted.split('.'):
        obj = getattr(obj, part)
    return obj


def patterns(n):
    return {'math': [1] * n, 'kicad': [2] * n, 'nanocoder': [3] * n, 'mixed': [1 + (i * 7 // 5) % 3 for i in range(n)]}


def set_map(manager, pattern):
    from vllm.lora.layers import LoRAMapping
    manager.update_metadata(LoRAMapping(tuple(pattern), tuple(pattern), is_prefill=True), [1, 2, 3], 3, VOCAB)


class Merged:
    """Merged projection weights of the adapter in each bank slot (0, 1, 2), read lazily from safetensors files."""

    def __init__(self, spec):
        self.slots = spec['slots']
        assert len(self.slots) == 3

    def weight(self, slot, keys, device):
        import torch
        from safetensors import safe_open
        with safe_open(self.slots[slot]['path'], framework='pt', device='cpu') as f:
            return torch.cat([f.get_tensor(k) for k in keys]).to(device)


def _expected(x, weights, pattern):
    import torch
    F = torch.nn.functional
    per = torch.stack([F.linear(x.float(), w.float()) for w in weights])          # [3, n, out]
    idx = torch.tensor(pattern, device=x.device) - 1
    return per[idx, torch.arange(len(pattern), device=x.device)]


def _row(name, pname, out, base, expected):
    d_out, d_exp = out.float() - base, expected - base
    return dict(module=name, pattern=pname, ls_scale=float((d_out * d_exp).sum() / (d_exp * d_exp).sum().clamp_min(1e-30)),
                delta=rel(d_out, d_exp), out=rel(out, expected), effect=float(d_exp.norm() / expected.norm().clamp_min(1e-30)))


def module_oracle(draft, merged, n=48, seed=0):
    """O1 for the 4 query module types in every layer (installed path = obj(x))."""
    import torch
    F = torch.nn.functional
    g = torch.Generator().manual_seed(seed)
    rows = []
    for i, layer in enumerate(draft.model.layers):
        for attr, names in MODULES:
            obj = resolve(layer, attr)
            dev, w = obj.weight.device, obj.weight
            assert getattr(obj, 'bias', None) is None, attr        # Qwen3 DFlash projections are bias-free
            x = torch.randn(n, w.shape[1], generator=g).to(dev, torch.bfloat16)
            base = F.linear(x.float(), w.float())
            weights = [merged.weight(slot, [f'layers.{i}.{nm}.weight' for nm in names], dev) for slot in range(3)]
            assert all(mw.shape == w.shape for mw in weights), (attr, tuple(weights[0].shape), tuple(w.shape))
            for pname, pattern in patterns(n).items():
                set_map(draft.sd_body_query, pattern)
                out = obj(x)
                out = out[0] if isinstance(out, tuple) else out
                rows.append(_row(f'{i}.{attr}', pname, out, base, _expected(x, weights, pattern)))
            del weights
    return rows


def context_oracle(draft, merged, n=48, seed=1):
    """O1 for the fused context K/V projection (installed path = the patched _project_context_kv)."""
    import torch
    F = torch.nn.functional
    m = draft.model
    L, nkv, hd = m._num_attn_layers, m._num_kv_heads, m._head_dim
    dev = m._fused_kv_weight.device
    g = torch.Generator().manual_seed(seed)
    x = (3 * torch.randn(n, m._fused_kv_weight.shape[1], generator=g)).to(dev, torch.bfloat16)
    normed = torch.empty_like(x)
    m._project_context_kv.__func__.__globals__['ops'].rms_norm(normed, x, m._hidden_norm_weight, m._rms_norm_eps)
    base = F.linear(normed.float(), m._fused_kv_weight.float())
    keys = [f'layers.{i}.self_attn.{p}.weight' for i in range(L) for p in ('k_proj', 'v_proj')]
    weights = [merged.weight(slot, keys, dev) for slot in range(3)]
    assert weights[0].shape == m._fused_kv_weight.shape
    rows = []
    for pname, pattern in patterns(n).items():
        set_map(draft.sd_body_context, pattern)
        all_k, all_v = m._project_context_kv(x, n, L, nkv, hd)
        got = torch.stack([all_k, all_v]).permute(2, 1, 0, 3, 4).reshape(n, -1)
        rows.append(_row('context_kv', pname, got, base, _expected(normed, weights, pattern)))
    return rows


def graph_oracle(worker, sizes=(16, 64)):
    """O2: compiled/CUDA-graph drafter forward vs eager forward (same hooks, same metadata)."""
    import torch
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import set_forward_context
    prop = worker.model_runner.drafter
    draft = prop.model
    out = []
    for n in sizes:
        if n > prop.max_query_tokens:
            continue
        mode, n_in, across = prop._determine_batch_execution_and_padding(n)
        ids, pos = prop.input_ids[:n_in], prop._get_positions(n_in)
        g = torch.Generator().manual_seed(1000 + n)
        ids.copy_(torch.randint(0, int(draft.model.vocab_size), (n_in,), generator=g).to(ids.device, ids.dtype))
        pos.copy_((torch.arange(n_in) + 11).to(pos.device, pos.dtype))

        def run(pattern, eager):
            set_map(draft.sd_body_query, pattern)
            with set_forward_context(None, prop.vllm_config, num_tokens=n_in, num_tokens_across_dp=across,
                                     cudagraph_runtime_mode=CUDAGraphMode.NONE if eager else mode, slot_mapping={},
                                     skip_compiled=eager):
                h = draft(input_ids=ids, positions=pos, inputs_embeds=None)
            h = h[0] if isinstance(h, tuple) else h
            return h[:n].float().clone()
        graph = {k: run([k] * n, False) for k in (1, 2, 3)}
        eager = {k: run([k] * n, True) for k in (1, 2, 3)}
        off_graph, off_eager = run([0] * n, False), run([0] * n, True)
        mixed_pattern = patterns(n)['mixed']
        mixed = run(mixed_pattern, False)
        replay = run([1] * n, False)
        want_mixed = torch.stack([graph[k][t] for t, k in enumerate(mixed_pattern)])
        err = max([rel(graph[k], eager[k]) for k in graph] + [rel(off_graph, off_eager)])
        effect_eager = min(rel(eager[k], off_eager) for k in eager)
        effect_graph = min(rel(graph[k], off_graph) for k in graph)
        distinct = min(rel(graph[a], graph[b]) for a in graph for b in graph if a < b)
        row = dict(tokens=n, padded=n_in, cudagraph_mode=str(mode), graph_vs_eager=err, adapter_effect_eager=effect_eager,
                   adapter_effect_graph=effect_graph, adapters_distinct=distinct, mixed_vs_per_adapter=rel(mixed, want_mixed),
                   replay_changed_ids=rel(replay, graph[1]))
        # the 2026-11-07 defects give effect_graph == 0 exactly (graph(adapter) == graph(off))
        row['passed'] = bool(err <= GRAPH_TOL and effect_eager >= MIN_EFFECT and effect_graph >= GRAPH_EFFECT_RATIO * effect_eager
                             and distinct >= MIN_EFFECT and row['mixed_vs_per_adapter'] <= GRAPH_TOL
                             and row['replay_changed_ids'] <= GRAPH_TOL)
        out.append(row)
    return out


def run(worker):
    import torch
    import l9_body_runtime as RT
    res, problems = dict(amendment='A1 2026-11-08', tolerances=dict(scale=SCALE_TOL, out=OUT_TOL, graph=GRAPH_TOL)), []
    with torch.inference_mode():
        draft = worker.model_runner.drafter.model
        try:
            res['hooks_compiled'] = RT.hooks_compiled(draft)      # True / False / None (undetermined: O2 decides)
            if res['hooks_compiled'] is False:
                problems.append('O3: the executed drafter graph does not contain the body hooks')
        except Exception as e:  # noqa: BLE001
            problems.append(f'O3: {type(e).__name__}: {e}')
        spec = os.environ.get('SD_L9_ORACLE')
        if not spec:
            problems.append('O1: SD_L9_ORACLE unset (no merged-export reference)')
        else:
            try:
                merged = Merged(json.loads(open(spec).read()))
                res['merged_sources'] = merged.slots
                rows = module_oracle(draft, merged) + context_oracle(draft, merged)
                res['modules'] = rows
                bad = [r for r in rows if abs(r['ls_scale'] - 1) > SCALE_TOL or r['out'] > OUT_TOL]
                res['worst_scale_deviation'] = max(abs(r['ls_scale'] - 1) for r in rows)
                res['worst_out'] = max(r['out'] for r in rows)
                if bad:
                    problems.append(f'O1: {len(bad)} module/pattern rows exceed tolerance, e.g. {bad[0]}')
            except Exception as e:  # noqa: BLE001
                problems.append(f'O1: {type(e).__name__}: {e}')
        try:
            res['graph'] = graph_oracle(worker)
            if not res['graph'] or not all(r['passed'] for r in res['graph']):
                problems.append(f"O2: graph path check failed {res['graph']}")
        except Exception as e:  # noqa: BLE001
            problems.append(f'O2: {type(e).__name__}: {e}')
        for manager in (draft.sd_body_query, draft.sd_body_context):     # leave the adapters on (as after load)
            set_map(manager, [1, 2, 3])
    res['problems'] = problems
    res['passed'] = not problems
    return res
