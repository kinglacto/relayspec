#!/usr/bin/env python3
"""Amendment A1 (2026-11-08) CPU reproduction on the REAL main-bank KiCad tensors: per-module outputs of the body
runtime's Punica arithmetic vs the merged KiCad export (the drafter served by the pooled_body gate cell).

  python3 -B a1_cpu_repro.py <dir> [--out audit/a1_cpu_repro.json]

<dir> holds read-only copies from node08 scratch ($N = /scratch/node08/yashas.kotre/spec_decode; 16 tensors streamed
with a stdlib safetensors subset reader over ssh, nothing written on Turing; ~560 MB on the laptop, deleted after use):
  native_subset.safetensors        $N/model_staging/dflash_qwen3_4b/draft/model.safetensors: hidden_norm.weight,
                                   layers.0.{self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj}.weight,
                                   layers.{1..4}.self_attn.{k,v}_proj.weight
  export_kicad_subset.safetensors  same keys from $N/rebuttal/runs/l1_lora_sweep_20261107/fits/
                                   4b_kicad_subset44_body_r128_lr1e-3/export/model.safetensors (sha256 45ad3f2b...)
  kicad_body_r128.safetensors      $N/rebuttal/runs/l9_serving_lora_20261107/banks/main/targets/kicad_body_r128.safetensors
                                   (= bank slot 1, BF16 factors; sha256 faebf232..., bind receipt)
Installed arithmetic = l9_body_runtime.Projection.apply on vLLM Punica: shrink buf_s = x A_s^T (FP32 buffer, scale 1),
expand y[:, slice_s] += buf_s (2 B_s)^T added in FP32 to the BF16 base output, rounded to BF16; fused q/k/v and
gate/up as 3 / 2 slices; the fused context K/V as 10 slices [k0, v0, ..., k4, v4] on the hidden-normed context.
Per module type: out = rel. error of the output vs F.linear(x, W_merged); delta = rel. error of the adapter delta
(out - native) vs (merged - native); ls_scale = least-squares scale of that delta on the merged delta. Variants:
the installed arithmetic, what the 2026-11-07 G3b cells executed ('served': no LoRA op in the executed drafter graph
for the query modules; the eager context K/V path WITH LoRA), and the hypotheses ruled out (alpha/r scale missing /
applied twice, k/v or gate/up slice order, context k/v pairing).
"""
import argparse
import json
from pathlib import Path


def main():
    import torch
    from safetensors.torch import load_file
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--out')
    a = ap.parse_args()
    torch.manual_seed(0)
    nat = load_file(f'{a.dir}/native_subset.safetensors')
    exp = load_file(f'{a.dir}/export_kicad_subset.safetensors')
    fac = load_file(f'{a.dir}/kicad_body_r128.safetensors')
    bf = torch.bfloat16
    F = torch.nn.functional

    def punica(x, base_bf16, pairs, scale_b=2.0, order=None):
        pairs = [pairs[i] for i in order] if order else pairs
        y, off = base_bf16.float().clone(), 0
        for A, B in pairs:
            buf = x.float() @ A.float().T
            y[:, off:off + B.shape[0]] += buf @ (scale_b * B.float()).to(bf).float().T
            off += B.shape[0]
        return y.to(bf)

    def rel(p, q):
        return float((p.float() - q.float()).norm() / q.float().norm().clamp_min(1e-30))

    def check(x, w_nat, w_exp, pairs, variants):
        base = F.linear(x.float(), w_nat.float()).to(bf)
        merged, base32 = F.linear(x.float(), w_exp.float()), F.linear(x.float(), w_nat.float())
        row = {'adapter_effect': float((merged - base32).norm() / merged.norm())}
        for name, fn in variants.items():
            out = fn(x, base, pairs)
            d_out, d_exp = out.float() - base32, merged - base32
            row[name] = dict(out=rel(out, merged), delta=rel(d_out, d_exp), ls_scale=float((d_out * d_exp).sum() / (d_exp * d_exp).sum()))
        return row

    common = {'installed (A1 = pre-A1 arithmetic)': lambda x, b, p: punica(x, b, p),
              'alpha/r scale missing (B x1)': lambda x, b, p: punica(x, b, p, scale_b=1.0),
              'alpha/r scale applied twice (B x4)': lambda x, b, p: punica(x, b, p, scale_b=4.0)}
    report = {}
    mods = {'qkv (fused)': (['q_proj', 'k_proj', 'v_proj'], 'self_attn'), 'o': (['o_proj'], 'self_attn'),
            'gate_up (fused)': (['gate_proj', 'up_proj'], 'mlp'), 'down': (['down_proj'], 'mlp')}
    for tag, (names, group) in mods.items():
        keys = [f'layers.0.{group}.{n}' for n in names]
        w_nat, w_exp = torch.cat([nat[k + '.weight'] for k in keys]), torch.cat([exp[k + '.weight'] for k in keys])
        pairs = [(fac[k + '.lora_A'], fac[k + '.lora_B']) for k in keys]
        v = dict(common, **{'served 2026-11-07 (LoRA op absent from the executed graph)': lambda x, b, p: b})
        if tag.startswith('qkv'):
            v['k/v factor slices swapped'] = lambda x, b, p: punica(x, b, p, order=[0, 2, 1])
        if tag.startswith('gate_up'):
            v['gate/up factor slices swapped'] = lambda x, b, p: punica(x, b, p, order=[1, 0])
        report[f'layer0.{tag}'] = check(torch.randn(64, w_nat.shape[1]).to(bf), w_nat, w_exp, pairs, v)
    keys = [f'layers.{i}.self_attn.{n}' for i in range(5) for n in ('k_proj', 'v_proj')]
    w_nat, w_exp = torch.cat([nat[k + '.weight'] for k in keys]), torch.cat([exp[k + '.weight'] for k in keys])
    pairs = [(fac[k + '.lora_A'], fac[k + '.lora_B']) for k in keys]
    ctx = torch.randn(128, 2560) * 3
    normed = (ctx * torch.rsqrt(ctx.pow(2).mean(-1, keepdim=True) + 1e-6) * nat['hidden_norm.weight'].float()).to(bf)
    v = dict(common, **{'served 2026-11-07 (eager context path, LoRA applied)': lambda x, b, p: punica(x, b, p),
                        'context k/v pairing swapped': lambda x, b, p: punica(x, b, [p[i ^ 1] for i in range(len(p))])})
    report['context K/V (fused, 5 layers)'] = check(normed, w_nat, w_exp, pairs, v)
    text = json.dumps(report, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text + '\n')


if __name__ == '__main__':
    main()
