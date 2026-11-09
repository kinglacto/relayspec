"""Single-request eval: RelaySpec-mapped drafter vs unadapted drafter vs AR,
for the paper's own Table 1 "Fine-tuned target" group -- same protocol as
eval_speedup.py (Appendix A.3: BF16 Transformers, SDPA, greedy T=0, one
serial request per GPU, natural EOS stopping, domain-specific caps).

AR and unadapted are identical runs to eval_speedup.py's (same target+LoRA,
same unmodified drafter) -- reused from results/{domain}_seed{seed}_eval.json
when present instead of re-running, per the instruction to make use of cache
wherever possible. Only the RelaySpec-mapped drafter is freshly evaluated.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path.home() / "sd2_baseline"
ROOT_8B = Path("/tmp/mukund.hebbar/sd2_8b")
sys.path.insert(0, str(ROOT / "SpecForge"))
sys.path.insert(0, str(ROOT))

from relayspec import install_relayspec_maps  # noqa: E402
from build import DOMAIN_CFG  # noqa: E402
from eval_speedup import (  # noqa: E402 -- reuse the exact same eval machinery
    ADAPTERS, EVAL_CAP, build_target, run_eval, run_ar, log,
)


def build_draft(domain, maps_ckpt=None):
    from transformers import Qwen3Config
    from specforge.modeling.draft.dflash import DFlashDraftModel
    from safetensors.torch import load_file
    draft_path = DOMAIN_CFG[domain]["draft"]
    cfg = Qwen3Config.from_pretrained(draft_path)
    cfg._attn_implementation = "sdpa"
    draft = DFlashDraftModel(cfg).to(dtype=torch.bfloat16, device="cuda")
    draft.load_state_dict(load_file(draft_path / "model.safetensors"), strict=True)
    draft.requires_grad_(False)
    draft.eval()
    if maps_ckpt is not None:
        maps = install_relayspec_maps(draft, dr=cfg.hidden_size, dt=cfg.hidden_size, k=5)
        sd = torch.load(maps_ckpt, weights_only=True, map_location="cuda")
        maps.load_state_dict(sd)
        maps.eval()
    return draft


def load_cached_ar_unadapted(domain, seed):
    """Reuse ar/unadapted from an existing SD^2 eval run for this
    domain+seed -- same target+LoRA and same unmodified drafter, so nothing
    would differ from re-running it."""
    p = ROOT / "results" / f"{domain}_seed{seed}_eval.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    out = {}
    if "ar" in d:
        out["ar"] = d["ar"]
    if "unadapted" in d:
        out["unadapted"] = d["unadapted"]
    return out or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True,
                     choices=["gsm8k", "kicad", "nanocoder", "gsm8k_8b", "codealpaca_8b"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-ar", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true", help="force fresh AR/unadapted runs")
    args = ap.parse_args()

    t0 = time.perf_counter()
    target, tokenizer = build_target(args.domain)
    log(f"target+LoRA loaded in {time.perf_counter()-t0:.1f}s")

    rows = json.loads((ROOT / "data" / "responses" / f"{args.domain}_eval.json").read_text())
    if args.limit:
        rows = rows[:args.limit]
    cap = EVAL_CAP[args.domain]
    log(f"{len(rows)} eval prompts, cap={cap}")

    results = {}
    cached = None if args.no_cache else load_cached_ar_unadapted(args.domain, args.seed)
    if cached:
        log(f"reusing ar/unadapted from existing results/{args.domain}_seed{args.seed}_eval.json cache")
        results.update(cached)

    if "ar" not in results and not args.skip_ar:
        results["ar"] = run_ar(target, tokenizer, rows, cap)

    if "unadapted" not in results:
        unadapted = build_draft(args.domain, maps_ckpt=None)
        results["unadapted"] = run_eval("unadapted", unadapted, target, tokenizer, rows, cap)
        del unadapted
        torch.cuda.empty_cache()

    maps_ckpt = ROOT / "modules_relayspec" / args.domain / f"seed{args.seed}" / "maps.pt"
    mapped = build_draft(args.domain, maps_ckpt=maps_ckpt)
    results["relayspec"] = run_eval(f"relayspec_seed{args.seed}", mapped, target, tokenizer, rows, cap)

    if "ar" in results and results["ar"]["tokens_per_second"] > 0:
        ar_tps = results["ar"]["tokens_per_second"]
        results["unadapted"].setdefault("speedup_vs_ar", results["unadapted"]["tokens_per_second"] / ar_tps)
        results["relayspec"]["speedup_vs_ar"] = results["relayspec"]["tokens_per_second"] / ar_tps
    results["relayspec"]["speedup_vs_unadapted"] = (
        results["relayspec"]["tokens_per_second"] / results["unadapted"]["tokens_per_second"]
    )

    out_path = ROOT / "results" / f"relayspec_{args.domain}_seed{args.seed}_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=str))
    log(f"speedup_vs_unadapted = {results['relayspec']['speedup_vs_unadapted']:.3f}x")
    if "speedup_vs_ar" in results["relayspec"]:
        log(f"unadapted speedup_vs_ar = {results['unadapted']['speedup_vs_ar']:.3f}x, "
            f"relayspec speedup_vs_ar = {results['relayspec']['speedup_vs_ar']:.3f}x")
    log(f"wrote {out_path}")


if __name__ == "__main__":
    main()
