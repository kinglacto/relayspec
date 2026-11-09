"""Single-request eval: EDA drafter (eda.py) vs unadapted drafter vs AR, for
the LoRA-fine-tuned Qwen3-4B targets -- same protocol and machinery as
eval_relayspec.py / eval_speedup.py (BF16 Transformers, SDPA, greedy T=0,
one serial request per GPU, natural EOS stopping, 2,048-token cap).

AR and unadapted are reused from results/{domain}_seed{seed}_eval.json, as
eval_relayspec.py does; only the EDA drafter is freshly evaluated. Private
experts are cast to BF16 at eval, matching the frozen drafter's precision.

Two extra modes:
  --init-check   step-0 sanity gate: a freshly initialized (zero down-proj)
                 EDA drafter must reproduce the unadapted drafter's outputs
                 and verification steps exactly on --limit prompts.
  --draft-latency N   also time N draft forwards (one 16-token block over a
                 fixed context) for unadapted and EDA, median ms, since EDA's
                 private FFN cannot be folded away.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path.home() / "sd2_baseline"
CKPTS = Path("/tmp/mukund.hebbar/eda_ckpts")
sys.path.insert(0, str(ROOT / "SpecForge"))
sys.path.insert(0, str(ROOT))

from eda import install_eda_experts  # noqa: E402
from build import DOMAIN_CFG  # noqa: E402
from eval_speedup import (  # noqa: E402 -- reuse the exact same eval machinery
    EVAL_CAP, build_target, run_eval, run_ar, log, spec_generate_with_stats,
)
from eval_relayspec import load_cached_ar_unadapted  # noqa: E402


def build_draft(domain, experts_ckpt=None, fresh_eda=False):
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
    if experts_ckpt is not None or fresh_eda:
        experts = install_eda_experts(draft, hidden_size=cfg.hidden_size)
        if experts_ckpt is not None:
            experts.load_state_dict(torch.load(experts_ckpt, weights_only=True, map_location="cuda"))
        experts.to(dtype=torch.bfloat16)
        experts.requires_grad_(False)
        experts.eval()
    return draft


@torch.inference_mode()
def draft_latency(draft, target, rows, n_iters, ctx_len=512):
    """Median ms of one draft forward (16-token block, no KV cache) over a
    fixed ctx_len-token target context taken from the first eval prompt."""
    from specforge.modeling.draft.dflash import extract_context_feature
    ids = torch.tensor([rows[0]["prompt_token_ids"]], device="cuda")
    ids = ids.repeat(1, (ctx_len + ids.shape[1] - 1) // ids.shape[1])[:, :ctx_len]
    out = target(ids, output_hidden_states=True, logits_to_keep=1)
    target_hidden = extract_context_feature(out.hidden_states, draft.target_layer_ids)
    block = torch.full((1, draft.block_size), draft.mask_token_id, device="cuda")
    noise = target.model.embed_tokens(block)
    pos = torch.arange(ctx_len + draft.block_size, device="cuda").unsqueeze(0)
    times = []
    for i in range(n_iters + 10):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        draft(target_hidden=target_hidden, noise_embedding=noise, position_ids=pos, is_causal=False)
        torch.cuda.synchronize()
        if i >= 10:
            times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def init_check(domain, target, tokenizer, rows, cap):
    """Zero-init EDA must equal the unadapted drafter token for token."""
    unadapted = build_draft(domain)
    fresh = build_draft(domain, fresh_eda=True)
    mismatches = 0
    for row in rows:
        ids = torch.tensor([row["prompt_token_ids"]], device="cuda")
        a, sa = spec_generate_with_stats(unadapted, target, ids, cap, [tokenizer.eos_token_id], 0.0)
        b, sb = spec_generate_with_stats(fresh, target, ids, cap, [tokenizer.eos_token_id], 0.0)
        same = torch.equal(a, b) and sa == sb
        mismatches += not same
        log(f"init-check group {row['group_id']}: tokens={a.shape[1]-ids.shape[1]} steps={sa}/{sb} same={same}")
    log(f"INIT_CHECK {'PASS' if mismatches == 0 else 'FAIL'}: {len(rows) - mismatches}/{len(rows)} identical")
    return mismatches == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["gsm8k", "kicad", "nanocoder"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="", help="evaluate a screening run ({tag}_seed{N})")
    ap.add_argument("--skip-ar", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true", help="force fresh AR/unadapted runs")
    ap.add_argument("--init-check", action="store_true")
    ap.add_argument("--draft-latency", type=int, default=0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    target, tokenizer = build_target(args.domain)
    log(f"target+LoRA loaded in {time.perf_counter()-t0:.1f}s")

    rows = json.loads((ROOT / "data" / "responses" / f"{args.domain}_eval.json").read_text())
    if args.limit:
        rows = rows[:args.limit]
    cap = EVAL_CAP[args.domain]
    log(f"{len(rows)} eval prompts, cap={cap}")

    if args.init_check:
        sys.exit(0 if init_check(args.domain, target, tokenizer, rows, cap) else 1)

    results = {}
    cached = None if args.no_cache else load_cached_ar_unadapted(args.domain, args.seed)
    if cached:
        log(f"reusing ar/unadapted from existing results/{args.domain}_seed{args.seed}_eval.json cache")
        results.update(cached)

    if "ar" not in results and not args.skip_ar:
        results["ar"] = run_ar(target, tokenizer, rows, cap)

    if "unadapted" not in results:
        unadapted = build_draft(args.domain)
        results["unadapted"] = run_eval("unadapted", unadapted, target, tokenizer, rows, cap)
        del unadapted
        torch.cuda.empty_cache()

    run_dir = f"{args.tag}_seed{args.seed}" if args.tag else f"seed{args.seed}"
    experts_ckpt = CKPTS / args.domain / run_dir / "experts.pt"
    eda = build_draft(args.domain, experts_ckpt=experts_ckpt)
    results["eda"] = run_eval(f"eda_{run_dir}", eda, target, tokenizer, rows, cap)
    results["eda"]["checkpoint"] = str(experts_ckpt)

    if args.draft_latency:
        unadapted = build_draft(args.domain)
        results["draft_latency_ms"] = {
            "unadapted": draft_latency(unadapted, target, rows, args.draft_latency),
            "eda": draft_latency(eda, target, rows, args.draft_latency),
            "iters": args.draft_latency, "ctx_len": 512,
        }
        log(f"draft latency (median ms): {results['draft_latency_ms']}")

    if "ar" in results and results["ar"]["tokens_per_second"] > 0:
        ar_tps = results["ar"]["tokens_per_second"]
        results["unadapted"].setdefault("speedup_vs_ar", results["unadapted"]["tokens_per_second"] / ar_tps)
        results["eda"]["speedup_vs_ar"] = results["eda"]["tokens_per_second"] / ar_tps
    results["eda"]["speedup_vs_unadapted"] = (
        results["eda"]["tokens_per_second"] / results["unadapted"]["tokens_per_second"]
    )

    prefix = f"eda_{args.tag}_" if args.tag else "eda_"
    out_path = ROOT / "results" / f"{prefix}{args.domain}_seed{args.seed}_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=str))
    log(f"speedup_vs_unadapted = {results['eda']['speedup_vs_unadapted']:.3f}x, tau = {results['eda']['tau']:.3f}")
    log(f"wrote {out_path}")


if __name__ == "__main__":
    main()
