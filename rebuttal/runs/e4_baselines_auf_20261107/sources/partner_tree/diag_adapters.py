"""Check whether the 4B LoRA adapters are actually effective:
  - what target_modules the config declares vs what keys the checkpoint holds
  - whether lora_B weights are non-zero (a zero lora_B is an exact no-op)
  - the effective delta magnitude ||B@A|| relative to the base weight it patches
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path.home() / "sd2_baseline"
ADAPTERS = {
    "gsm8k": ROOT / "model_staging" / "adapters" / "gsm8k",
    "kicad": ROOT / "model_staging" / "adapters" / "kicad",
    "nanocoder": ROOT / "model_staging" / "adapters" / "nanocoder",
}

for name, path in ADAPTERS.items():
    print(f"===== {name}  ({path}) =====")
    cfg = json.loads((path / "adapter_config.json").read_text())
    print("  declared target_modules:", cfg.get("target_modules"))
    print("  r =", cfg.get("r"), " lora_alpha =", cfg.get("lora_alpha"),
          " use_rslora =", cfg.get("use_rslora"), " init_lora_weights =", cfg.get("init_lora_weights"))

    sd = load_file(path / "adapter_model.safetensors")
    mods = sorted({k.split(".lora_")[0] for k in sd})
    suffixes = sorted({m.split(".")[-1] for m in mods})
    layers = sorted({int(m.split("layers.")[1].split(".")[0]) for m in mods if "layers." in m})
    print(f"  checkpoint holds {len(sd)} tensors over {len(mods)} modules")
    print("  module kinds present:", suffixes)
    print(f"  layers covered: {len(layers)} (min {min(layers)}, max {max(layers)})" if layers else "  no layer keys")

    declared = set(cfg.get("target_modules") or [])
    present = set(suffixes)
    missing = declared - present
    print("  DECLARED BUT ABSENT FROM CHECKPOINT:", sorted(missing) if missing else "(none)")

    # Are the B matrices actually non-zero? A zero B makes the adapter an exact no-op.
    b_keys = [k for k in sd if "lora_B" in k]
    zero_b = [k for k in b_keys if sd[k].float().abs().max().item() == 0.0]
    norms = torch.tensor([sd[k].float().norm().item() for k in b_keys])
    print(f"  lora_B tensors: {len(b_keys)}, all-zero: {len(zero_b)}, "
          f"norm min/mean/max: {norms.min():.4f}/{norms.mean():.4f}/{norms.max():.4f}")

    # Effective per-module delta scale: alpha/r * ||B@A||_F, sampled on a few modules.
    scaling = cfg["lora_alpha"] / cfg["r"]
    sample = mods[:3] + mods[len(mods) // 2: len(mods) // 2 + 2]
    for m in sample:
        ka, kb = f"{m}.lora_A.weight", f"{m}.lora_B.weight"
        if ka in sd and kb in sd:
            delta = (sd[kb].float() @ sd[ka].float()) * scaling
            print(f"    {m.replace('base_model.model.model.', '')}: "
                  f"||delta||_F = {delta.norm():.4f}, max|delta| = {delta.abs().max():.5f}")
    print()
