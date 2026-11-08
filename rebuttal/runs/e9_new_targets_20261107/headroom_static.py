#!/usr/bin/env python3
"""Static headroom statistic H_w for the 7 LoRA targets (CPU only, 2 threads, <= 16 GB; README section 2.6).

  python rebuttal/runs/e9_new_targets_20261107/headroom_static.py --root /tmp/yashas.kotre/spec_decode

H_w(target) = mean over the adapted projection modules m of ||s * B_m A_m||_F / ||W_m||_F, where s = alpha/r
(alpha/sqrt(r) under rsLoRA, as PEFT and vLLM apply it) and W_m is the frozen base weight. A pure property of the
adapter files and the base checkpoint: no generation, capture or evaluation, and the target is never run, so it is
compatible with the 2026-09-08 LoRA deployment target rule. Also reported: the same mean restricted to the layers
upstream of the drafter's deepest tap (layer index <= 33 for Qwen3-4B; <= the deepest target_layer_id for Qwen3-8B),
the module count and the per-module-type means. ||BA||_F is computed exactly as sqrt(sum((B^T B) * (A A^T))).
Writes headroom/static.json.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_e9 import ADAPTER, DOMAINS, write  # noqa: E402
import common_e9  # noqa: E402

KEY = re.compile(r'^base_model\.model\.model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.lora_(A|B)\.weight$')
TARGETS7 = {   # name -> (adapter dir, base checkpoint dir, drafter config dir); paths relative to the node root
    '4b_math': ('model_staging/qwen3_4b_math_lora_20260906/math_grpo', 'model_staging/dflash_qwen3_4b/target', 'model_staging/dflash_qwen3_4b/draft'),
    '4b_kicad': ('experiments/dflash_kicad_mechanism_20260908/adapter', 'model_staging/dflash_qwen3_4b/target', 'model_staging/dflash_qwen3_4b/draft'),
    '4b_nanocoder': ('experiments/dflash_nanocoder_20260909/adapter', 'model_staging/dflash_qwen3_4b/target', 'model_staging/dflash_qwen3_4b/draft'),
    '8b_math': ('model_staging/qwen3_8b_loras/gsm8k_sumit_seed0', 'model_staging/dflash_qwen3_8b/target', 'model_staging/dflash_qwen3_8b/draft'),
    '8b_codealpaca': ('model_staging/qwen3_8b_loras/codealpaca', 'model_staging/dflash_qwen3_8b/target', 'model_staging/dflash_qwen3_8b/draft'),
}
for _d in DOMAINS:
    TARGETS7[f'4b_{_d}'] = (ADAPTER[_d], 'model_staging/dflash_qwen3_4b/target', 'model_staging/dflash_qwen3_4b/draft')


def base_tensor(base, name, cache):
    from safetensors import safe_open
    idx = json.loads((base / 'model.safetensors.index.json').read_text())['weight_map']
    f = base / idx[name]
    if f not in cache:
        cache.clear(); cache[f] = safe_open(str(f), framework='pt')
    return cache[f].get_tensor(name)


def h_w(root, adapter, base, draft):
    import torch
    from safetensors.torch import load_file
    cfg = json.loads((root / adapter / 'adapter_config.json').read_text())
    r, alpha = cfg['r'], cfg['lora_alpha']
    s = alpha / math.sqrt(r) if cfg.get('use_rslora') else alpha / r
    tensors = load_file(str(root / adapter / 'adapter_model.safetensors'))
    taps = json.loads((root / draft / 'config.json').read_text())['dflash_config']['target_layer_ids']
    pairs = {}
    for k, v in tensors.items():
        m = KEY.match(k)
        assert m, f'unexpected tensor {k}'
        pairs.setdefault((int(m.group(1)), m.group(2), m.group(3)), {})[m.group(4)] = v.double()
    rows, cache = [], {}
    for (layer, block, proj), ab in sorted(pairs.items()):
        a, b = ab['A'], ab['B']
        delta = s * math.sqrt(max(0.0, float(((b.T @ b) * (a @ a.T)).sum())))
        w = base_tensor(root / base, f'model.layers.{layer}.{block}.{proj}.weight', cache).double()
        assert w.shape == (b.shape[0], a.shape[1]), (layer, proj, w.shape)
        rows.append(dict(layer=layer, proj=proj, ratio=delta / float(w.norm())))
    upstream = [x['ratio'] for x in rows if x['layer'] <= max(taps)]
    by = {}
    for x in rows:
        by.setdefault(x['proj'], []).append(x['ratio'])
    return dict(r=r, alpha=alpha, scaling=s, rslora=bool(cfg.get('use_rslora')), modules=len(rows),
                H_w=sum(x['ratio'] for x in rows) / len(rows), H_w_upstream_of_taps=sum(upstream) / len(upstream),
                deepest_tap=max(taps), per_proj={k: sum(v) / len(v) for k, v in by.items()})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); a = ap.parse_args()
    common_e9.guard('headroom_static_authorized')
    import torch
    torch.set_num_threads(2)
    root = Path(a.root)
    out = {}
    for name, (adapter, base, draft) in TARGETS7.items():
        if not (root / adapter / 'adapter_model.safetensors').exists():
            out[name] = dict(missing=f'{adapter} not staged'); print(name, 'MISSING', flush=True); continue
        try:
            out[name] = h_w(root, adapter, base, draft)
        except Exception as e:  # noqa: BLE001  (recorded, never silently dropped)
            out[name] = dict(error=repr(e)); print(name, 'ERROR', e, flush=True); continue
        print(name, round(out[name]['H_w'], 6), flush=True)
    write(PKG / 'headroom/static.json', dict(statistic='H_w = mean_m ||s B_m A_m||_F / ||W_m||_F', targets=out))
    print('HEADROOM_STATIC_DONE')


if __name__ == '__main__':
    main()
