"""Single-request eval: SD^2-steered drafter vs unadapted drafter vs AR,
matching Appendix A.3's protocol -- BF16 Transformers, SDPA, greedy (T=0),
one serial request per GPU, natural EOS stopping, domain-specific caps.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path.home() / "sd2_baseline"
ROOT_8B = Path("/tmp/mukund.hebbar/sd2_8b")
# SD^2-full (--train-drafter) checkpoints, incl. the ~1.16GB drafter.pt, are
# written to node-local scratch by train_auf.py (home quota can't hold 9 of
# them -- see 2026-09-24 quota-exhaustion incident), not under ROOT/modules.
OUT_FULL = Path("/tmp/mukund.hebbar/sd2_full_ckpts")
sys.path.insert(0, str(ROOT / "SpecForge"))
sys.path.insert(0, str(ROOT))

from steering import install_sd2_steering  # noqa: E402
from build import DOMAIN_CFG  # noqa: E402 -- draft/target paths, shared with training

ADAPTERS = {
    "gsm8k": ROOT / "model_staging" / "adapters" / "gsm8k",
    "kicad": ROOT / "model_staging" / "adapters" / "kicad",
    "nanocoder": ROOT / "model_staging" / "adapters" / "nanocoder",
    "gsm8k_8b": ROOT_8B / "model_staging" / "adapters8b" / "gsm8k",
    "codealpaca_8b": ROOT_8B / "model_staging" / "adapters8b" / "codealpaca",
}
# user directive: match gsm8k/nanocoder's 2048 eval cap; same for the 8B stretch targets.
EVAL_CAP = {"gsm8k": 2048, "kicad": 2048, "nanocoder": 2048, "gsm8k_8b": 2048, "codealpaca_8b": 2048}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_target(domain):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    target_path = DOMAIN_CFG[domain]["target"]
    tokenizer = AutoTokenizer.from_pretrained(target_path)
    base = AutoModelForCausalLM.from_pretrained(target_path, dtype=torch.bfloat16, attn_implementation="sdpa")
    target = PeftModel.from_pretrained(base, ADAPTERS[domain]).merge_and_unload()
    target.to("cuda").eval()
    return target, tokenizer


def build_draft(domain, steering_ckpt=None, drafter_ckpt=None):
    from transformers import Qwen3Config
    from specforge.modeling.draft.dflash import DFlashDraftModel
    from safetensors.torch import load_file
    draft_path = DOMAIN_CFG[domain]["draft"]
    cfg = Qwen3Config.from_pretrained(draft_path)
    cfg._attn_implementation = "sdpa"
    draft = DFlashDraftModel(cfg).to(dtype=torch.bfloat16, device="cuda")
    draft.load_state_dict(load_file(draft_path / "model.safetensors"), strict=True)
    if drafter_ckpt is not None:
        # SD^2-full (--train-drafter): overwrite the frozen base weights with
        # the fine-tuned drafter body before installing steering, so the
        # merged drafter matches what was actually trained (not the
        # pretrained-frozen weights the base run always starts from).
        # export_drafter() saves wrapper.draft_model.state_dict() -- taken
        # *after* install_sd2_steering() had already attached `steering` as a
        # submodule of draft_model, so the file also carries 4 "steering.*"
        # keys (w_hml.weight, norm.weight, norm.bias, w_s.weight) alongside
        # the real drafter body. Those are loaded from steering_ckpt just
        # below instead; strip them here so this strict load only touches
        # the drafter's own original architecture.
        fine_tuned = torch.load(drafter_ckpt, weights_only=True, map_location="cuda")
        fine_tuned = {k: v for k, v in fine_tuned.items() if not k.startswith("steering.")}
        draft.load_state_dict({k: v.to(torch.bfloat16) for k, v in fine_tuned.items()}, strict=True)
    draft.requires_grad_(False)
    draft.eval()
    if steering_ckpt is not None:
        steering = install_sd2_steering(draft, wrapper=None, ffn_dim=cfg.intermediate_size, dr=cfg.hidden_size)
        sd = torch.load(steering_ckpt, weights_only=True, map_location="cuda")
        steering.load_state_dict(sd)
        steering.eval()
    return draft


@torch.inference_mode()
def spec_generate_with_stats(draft, target, input_ids, max_new_tokens, stop_token_ids, temperature):
    """Copy of specforge.modeling.draft.dflash.DFlashDraftModel.spec_generate
    that additionally returns verification_steps, so tau (pooled emitted
    tokens per verification step, Appendix A.3) can be computed -- the
    upstream method only returns output_ids.
    """
    from specforge.modeling.draft.dflash import extract_context_feature, sample
    from transformers import DynamicCache

    draft.eval()
    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens
    block_size = draft.block_size
    output_ids = torch.full((1, max_length + block_size), draft.mask_token_id,
                             dtype=torch.long, device=target.device)
    position_ids = torch.arange(output_ids.shape[1], device=target.device).unsqueeze(0)

    past_kv_target = DynamicCache()
    past_kv_draft = DynamicCache()

    output = target(input_ids, position_ids=position_ids[:, :num_input_tokens],
                     past_key_values=past_kv_target, use_cache=True,
                     logits_to_keep=1, output_hidden_states=True)
    output_ids[:, :num_input_tokens] = input_ids
    output_ids[:, num_input_tokens:num_input_tokens + 1] = sample(output.logits, temperature)
    target_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids)

    verification_steps = 0
    start = input_ids.shape[1]
    while start < max_length:
        block_output_ids = output_ids[:, start:start + block_size].clone()
        block_position_ids = position_ids[:, start:start + block_size]
        noise_embedding = target.model.embed_tokens(block_output_ids)
        draft_hidden = draft(target_hidden=target_hidden, noise_embedding=noise_embedding,
                              position_ids=position_ids[:, past_kv_draft.get_seq_length():start + block_size],
                              past_key_values=past_kv_draft, use_cache=True, is_causal=False)
        past_kv_draft.crop(start)
        block_output_ids[:, 1:] = draft._sample_draft_tokens(target, draft_hidden, block_output_ids)

        output = target(block_output_ids, position_ids=block_position_ids,
                         past_key_values=past_kv_target, use_cache=True, output_hidden_states=True)
        posterior = sample(output.logits, temperature)
        acceptance_length = (block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item()
        output_ids[:, start:start + acceptance_length + 1] = block_output_ids[:, :acceptance_length + 1]
        output_ids[:, start + acceptance_length + 1] = posterior[:, acceptance_length]
        start += acceptance_length + 1
        past_kv_target.crop(start)
        target_hidden = extract_context_feature(output.hidden_states, draft.target_layer_ids)[:, :acceptance_length + 1, :]
        verification_steps += 1
        if stop_token_ids is not None and any(t in output_ids[:, num_input_tokens:] for t in stop_token_ids):
            break

    output_ids = output_ids[:, :max_length]
    output_ids = output_ids[:, output_ids[0] != draft.mask_token_id]
    if stop_token_ids is not None:
        stop_ids_t = torch.tensor(stop_token_ids, device=output_ids.device)
        stop_idx = torch.isin(output_ids[0][num_input_tokens:], stop_ids_t).nonzero(as_tuple=True)[0]
        if stop_idx.numel() > 0:
            output_ids = output_ids[:, :num_input_tokens + stop_idx[0] + 1]
    return output_ids, verification_steps


def run_eval(name, draft, target, tokenizer, rows, cap, mask_token_id=151669):
    # Warm up (kernel compilation / cache allocation) before timing, so neither
    # model's numbers absorb the other's one-time cold-start cost.
    warmup_ids = torch.tensor([rows[0]["prompt_token_ids"]], device="cuda")
    spec_generate_with_stats(draft, target, warmup_ids, 32, [tokenizer.eos_token_id], 0.0)

    total_tokens, total_seconds, total_steps = 0, 0.0, 0
    per_request_ratios = []
    results = []
    for row in rows:
        prompt_ids = torch.tensor([row["prompt_token_ids"]], device="cuda")
        t0 = time.perf_counter()
        out_ids, steps = spec_generate_with_stats(
            draft, target, prompt_ids, cap, [tokenizer.eos_token_id], 0.0,
        )
        dt = time.perf_counter() - t0
        n_new = out_ids.shape[1] - prompt_ids.shape[1]
        total_tokens += n_new
        total_seconds += dt
        total_steps += steps
        per_request_ratios.append(n_new / dt if dt > 0 else 0.0)
        results.append({"group_id": row["group_id"], "tokens": n_new, "seconds": dt, "verification_steps": steps})
    mean_tps = sum(per_request_ratios) / len(per_request_ratios)  # Appendix A.3: "Mean throughput ... Table 1 uses [this]"
    pooled_tps = total_tokens / total_seconds if total_seconds else 0.0
    tau = total_tokens / total_steps if total_steps else 0.0  # pooled emitted tokens per verification step
    log(f"{name}: {len(rows)} prompts, {total_tokens} tokens, {total_seconds:.1f}s, "
        f"mean_tps={mean_tps:.2f}, pooled_tps={pooled_tps:.2f}, tau={tau:.3f}")
    return {"name": name, "tokens_per_second": mean_tps, "pooled_tokens_per_second": pooled_tps,
            "tau": tau, "total_tokens": total_tokens, "total_seconds": total_seconds,
            "total_verification_steps": total_steps, "rows": results}


def run_ar(target, tokenizer, rows, cap):
    warmup_ids = torch.tensor([rows[0]["prompt_token_ids"]], device="cuda")
    with torch.inference_mode():
        target.generate(warmup_ids, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    total_tokens, total_seconds = 0, 0.0
    per_request_ratios = []
    for row in rows:
        prompt_ids = torch.tensor([row["prompt_token_ids"]], device="cuda")
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = target.generate(prompt_ids, max_new_tokens=cap, do_sample=False,
                                   pad_token_id=tokenizer.eos_token_id)
        dt = time.perf_counter() - t0
        n_new = out.shape[1] - prompt_ids.shape[1]
        total_tokens += n_new
        total_seconds += dt
        per_request_ratios.append(n_new / dt if dt > 0 else 0.0)
    mean_tps = sum(per_request_ratios) / len(per_request_ratios)
    pooled_tps = total_tokens / total_seconds if total_seconds else 0.0
    log(f"AR: {len(rows)} prompts, {total_tokens} tokens, {total_seconds:.1f}s, "
        f"mean_tps={mean_tps:.2f}, pooled_tps={pooled_tps:.2f}")
    return {"name": "ar", "tokens_per_second": mean_tps, "pooled_tokens_per_second": pooled_tps,
            "total_tokens": total_tokens, "total_seconds": total_seconds}


def load_cached_ar_unadapted(domain, seed):
    """Reuse ar/unadapted from an existing AUF eval run for this domain+seed
    when evaluating a different objective (e.g. kl) -- same target+LoRA and
    same unmodified drafter, so nothing would differ from re-running it."""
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
    ap.add_argument("--objective", default="auf", choices=["auf", "kl"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-ar", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true", help="force fresh AR/unadapted runs")
    ap.add_argument("--full", action="store_true",
                     help="evaluate the SD^2-full (--train-drafter) checkpoint instead of the "
                          "frozen-drafter steering checkpoint")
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
    # For objective="kl", reuse ar/unadapted from the AUF run at the same
    # domain+seed if present -- same target+LoRA, same unmodified drafter.
    cached = None if (args.objective == "auf" or args.no_cache) else load_cached_ar_unadapted(args.domain, args.seed)
    if cached:
        log(f"reusing ar/unadapted from existing results/{args.domain}_seed{args.seed}_eval.json cache")
        results.update(cached)

    if "ar" not in results and not args.skip_ar:
        results["ar"] = run_ar(target, tokenizer, rows, cap)

    if "unadapted" not in results:
        unadapted = build_draft(args.domain, steering_ckpt=None)
        results["unadapted"] = run_eval("unadapted", unadapted, target, tokenizer, rows, cap)
        del unadapted
        torch.cuda.empty_cache()

    seed_dir = f"seed{args.seed}" if args.objective == "auf" else f"seed{args.seed}_kl"
    if args.full:
        seed_dir += "_full"
        ckpt_dir = OUT_FULL / args.domain / seed_dir
    else:
        ckpt_dir = ROOT / "modules" / args.domain / seed_dir
    steering_ckpt = ckpt_dir / "steering.pt"
    drafter_ckpt = (ckpt_dir / "drafter.pt") if args.full else None
    steered = build_draft(args.domain, steering_ckpt=steering_ckpt, drafter_ckpt=drafter_ckpt)
    result_key = "sd2_steered" if args.objective == "auf" else "sd2_kl_steered"
    if args.full:
        result_key += "_full"
    results[result_key] = run_eval(f"sd2_{args.objective}_steered_seed{args.seed}{'_full' if args.full else ''}",
                                    steered, target, tokenizer, rows, cap)

    if "ar" in results and results["ar"]["tokens_per_second"] > 0:
        ar_tps = results["ar"]["tokens_per_second"]
        results["unadapted"].setdefault("speedup_vs_ar", results["unadapted"]["tokens_per_second"] / ar_tps)
        results[result_key]["speedup_vs_ar"] = results[result_key]["tokens_per_second"] / ar_tps
    results[result_key]["speedup_vs_unadapted"] = (
        results[result_key]["tokens_per_second"] / results["unadapted"]["tokens_per_second"]
    )

    suffix = "" if args.objective == "auf" else "_kl"
    if args.full:
        suffix += "_full"
    out_path = ROOT / "results" / f"{args.domain}_seed{args.seed}{suffix}_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, default=str))
    log(f"speedup_vs_unadapted = {results[result_key]['speedup_vs_unadapted']:.3f}x")
    if "speedup_vs_ar" in results[result_key]:
        log(f"unadapted speedup_vs_ar = {results['unadapted']['speedup_vs_ar']:.3f}x, "
            f"{result_key} speedup_vs_ar = {results[result_key]['speedup_vs_ar']:.3f}x")
    log(f"wrote {out_path}")


if __name__ == "__main__":
    main()
