#!/usr/bin/env python3
"""Repro-gate check (1 GPU, EAGLE venv): the L7 evaluator's export loading (L7_LOAD = load_state_dict(export, strict=False))
yields a drafter bit-identical to the paper evaluator's loading (copy fc.weight only) for the Table 13 math maps export,
and a drafter-LoRA-like export (midlayer weight changed) is loaded by L7_LOAD but silently ignored by the paper path.

  .venv-eagle/bin/python rebuttal/runs/l7_eagle_lora_20261107/l7_loadcheck.py

Model construction copies the paper evaluator: EaModel.from_pretrained(base target, model_staging/eagle3_qwen3_4b,
total_token=60, depth=7, top_k=10, use_eagle3=True, BF16, cuda). Writes audit/loadcheck.json.
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l7 as C  # noqa: E402
from l7_evaluate import L7_LOAD  # noqa: E402


def main():
    C.guard('repro_authorized')
    C.verify_pins('eval')
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, str(C.READY / 'compat/EAGLE'))
    from eagle.model.ea_model import EaModel
    c = C.read(C.READY / 'setup/qwen4b.json')
    model = EaModel.from_pretrained(base_model_path=str(C.ROOT / c['pair'] / 'target'), ea_model_path=str(C.ROOT / c['eagle']),
                                    total_token=60, depth=7, top_k=10, use_eagle3=True, torch_dtype=torch.bfloat16,
                                    device_map={'': 'cuda'}).eval()
    layer = model.ea_layer
    s0 = {k: v.detach().clone() for k, v in layer.state_dict().items()}
    export = load_file(str(PKG / 'repro/seed42/runs/math/export/model.safetensors'))
    layer.fc.weight.data.copy_(export['fc.weight'].to('cuda'))                       # the paper evaluator's line
    paper = {k: v.detach().clone() for k, v in layer.state_dict().items()}
    layer.load_state_dict(s0)
    L7_LOAD(layer, export)
    ours = {k: v.detach().clone() for k, v in layer.state_dict().items()}
    identical = sorted(paper) == sorted(ours) and all(torch.equal(paper[k], ours[k]) for k in paper)
    changed_vs_base = sorted(k for k in s0 if not torch.equal(s0[k], ours[k]))
    lora_like = dict(export); key = 'midlayer.self_attn.q_proj.weight'
    lora_like[key] = (export[key].float() * 1.01).to(export[key].dtype)
    layer.load_state_dict(s0); layer.fc.weight.data.copy_(lora_like['fc.weight'].to('cuda'))
    paper_ignores = torch.equal(layer.state_dict()[key], s0[key])
    layer.load_state_dict(s0); L7_LOAD(layer, lora_like)
    ours_loads = torch.equal(layer.state_dict()[key].cpu(), lora_like[key])
    row = dict(passed=bool(identical and changed_vs_base == ['fc.weight'] and paper_ignores and ours_loads),
               maps_export_bit_identical=identical, changed_vs_released=changed_vs_base,
               paper_path_ignores_midlayer_change=paper_ignores, l7_path_loads_midlayer_change=ours_loads,
               export_sha256=C.sha(PKG / 'repro/seed42/runs/math/export/model.safetensors'))
    C.write(PKG / 'audit/loadcheck.json', row)
    print('LOADCHECK', 'PASS' if row['passed'] else 'FAIL', row)
    if not row['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
