import json, torch
from safetensors.torch import load_file
from pathlib import Path

base = load_file(str(Path.home() / "sd2_baseline/model_staging/dflash_qwen3_4b/draft/model.safetensors"))
FULL = Path("/tmp/mukund.hebbar/sd2_full_ckpts")
FROZEN = Path("/tmp/mukund.hebbar/turing_home_archive/pruned_modules")

for dom in ("gsm8k", "kicad"):
    for seed in (42, 44):
        d = FULL / dom / f"seed{seed}_kl_full"
        dr = torch.load(d / "drafter.pt", map_location="cpu", weights_only=True)
        st = torch.load(d / "steering.pt", map_location="cpu", weights_only=True)
        # 1. stripped steering.* keys == steering.pt (bf16 copy vs fp32 original)
        dup = {k[len("steering."):]: v for k, v in dr.items() if k.startswith("steering.")}
        same_keys = set(dup) == set(st)
        max_dup_diff = max(float((dup[k].float() - st[k].float()).abs().max()) for k in st)
        # 2. drafter body actually trained: compare against the pretrained base
        body = {k: v for k, v in dr.items() if not k.startswith("steering.")}
        keys_match_base = set(body) == set(base)
        changed = 0; rel = []
        for k, v in body.items():
            b = base[k].float(); t = v.float()
            r = float((t - b).norm() / (b.norm() + 1e-12))
            rel.append(r)
            if r > 1e-4: changed += 1
        ws_full = float(st["w_s.weight"].float().norm())
        # 3. loss vs frozen-drafter KL run (same seed, same data, same objective)
        s_full = json.loads((d / "summary.json").read_text())
        fz = FROZEN / dom / f"seed{seed}_kl"
        s_frz = json.loads((fz / "summary.json").read_text()) if (fz / "summary.json").exists() else None
        ws_frz = None
        if (fz / "steering.pt").exists():
            ws_frz = float(torch.load(fz / "steering.pt", map_location="cpu", weights_only=True)["w_s.weight"].float().norm())
        full_loss = s_full["history"][-1]["mean_batch_loss"] if s_full["history"] else None
        frz_loss = s_frz["history"][-1]["mean_batch_loss"] if s_frz and s_frz["history"] else None
        print(f"{dom:9s} s{seed} | dup-keys==steering.pt: {same_keys} maxdiff={max_dup_diff:.2e} | "
              f"body keys==base: {keys_match_base} changed {changed}/{len(body)} "
              f"(rel-diff median {sorted(rel)[len(rel)//2]:.2e}, max {max(rel):.2e}) | "
              f"||W_s|| full={ws_full:.3f} frozen={ws_frz if ws_frz is None else round(ws_frz,3)} | "
              f"train loss full={full_loss:.4f} frozen={frz_loss if frz_loss is None else round(frz_loss,4)} | "
              f"val {s_full['val_history'][0]['val_loss']:.3f}->{s_full['val_history'][-1]['val_loss']:.3f}")
