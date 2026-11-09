"""Target(+LoRA)-generated responses for the 4,096 train / 128 eval prompts per
domain, matching Appendix A.2's contract: greedy (T=0), thinking disabled,
BF16 Transformers, response caps 4,096 (train) / 2,048 or 8,192 (eval).
Saves one JSON per split with {group_id, prompt_token_ids, full_ids,
output_ids, finish_reason} rows, ready for the feature-extraction pass.
"""
import argparse
import json
import time
import resource
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ROOT = Path.home() / "sd2_baseline"
SPLITS = ROOT / "data" / "splits"
OUT = ROOT / "data" / "responses"
OUT.mkdir(parents=True, exist_ok=True)

TARGET_PATH = ROOT / "model_staging" / "dflash_qwen3_4b" / "target"
ADAPTERS = {
    "gsm8k": ROOT / "model_staging" / "adapters" / "gsm8k",
    "kicad": ROOT / "model_staging" / "adapters" / "kicad",
    "nanocoder": ROOT / "model_staging" / "adapters" / "nanocoder",
}
EVAL_CAP = {"gsm8k": 2048, "kicad": 8192, "nanocoder": 2048}
TRAIN_CAP = 4096


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def build_prompt_text(tokenizer, prompt):
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def generate_split(model, tokenizer, rows, cap, batch_size, device, checkpoint_path=None):
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    out_rows = []
    done = 0
    if checkpoint_path is not None and checkpoint_path.exists():
        out_rows = json.loads(checkpoint_path.read_text())
        done = len(out_rows)
        log(f"  resuming from checkpoint: {done} rows already done")
        rows = rows[done:]
    total = done + len(rows)
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        texts = [build_prompt_text(tokenizer, r["prompt"]) for r in batch]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        t_batch = time.perf_counter()
        with torch.inference_mode():
            gen = model.generate(
                **enc, max_new_tokens=cap, do_sample=False, temperature=None, top_p=None,
                pad_token_id=tokenizer.pad_token_id,
            )
        for i, r in enumerate(batch):
            prompt_ids = enc["input_ids"][i]
            prompt_mask = enc["attention_mask"][i].bool()
            prompt_token_ids = prompt_ids[prompt_mask].tolist()
            full = gen[i]
            new_tokens = full[enc["input_ids"].shape[1]:]
            eos_positions = (new_tokens == tokenizer.eos_token_id).nonzero()
            if eos_positions.numel() > 0:
                cut = eos_positions[0].item() + 1
                output_ids = new_tokens[:cut].tolist()
                finish_reason = "stop"
            else:
                output_ids = new_tokens.tolist()
                finish_reason = "length"
            out_rows.append({
                "group_id": done + start + i,
                "prompt_token_ids": prompt_token_ids,
                "full_ids": prompt_token_ids + output_ids,
                "output_ids": output_ids,
                "finish_reason": finish_reason,
            })
        del gen, enc
        torch.cuda.empty_cache()
        if checkpoint_path is not None:
            checkpoint_path.write_text(json.dumps(out_rows))
        log(f"  generated {done + min(start + batch_size, len(rows))}/{total} "
            f"(batch_seconds={time.perf_counter()-t_batch:.1f}, peak RSS {peak_rss_mb():.0f} MB, "
            f"peak CUDA {torch.cuda.max_memory_allocated()/2**20:.0f} MB)")
    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["gsm8k", "kicad", "nanocoder"])
    ap.add_argument("--split", required=True, choices=["train", "eval"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="debug: only process first N rows")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = "cuda"
    log(f"domain={args.domain} split={args.split}: loading target + LoRA")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_PATH)
    base = AutoModelForCausalLM.from_pretrained(TARGET_PATH, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, ADAPTERS[args.domain])
    model = model.merge_and_unload()
    model.to(device).eval()
    log(f"model loaded in {time.perf_counter()-t0:.1f}s, peak CUDA {torch.cuda.max_memory_allocated()/2**20:.0f} MB")

    rows = json.loads((SPLITS / f"{args.domain}_{args.split}.json").read_text())
    if args.limit:
        rows = rows[:args.limit]
    cap = TRAIN_CAP if args.split == "train" else EVAL_CAP[args.domain]
    log(f"generating {len(rows)} rows, cap={cap}, batch_size={args.batch_size}")

    out_path = OUT / f"{args.domain}_{args.split}.json"
    ckpt_path = OUT / f".{args.domain}_{args.split}.ckpt.json"
    t_gen = time.perf_counter()
    out_rows = generate_split(model, tokenizer, rows, cap, args.batch_size, device, checkpoint_path=ckpt_path)
    dt_gen = time.perf_counter() - t_gen

    out_path.write_text(json.dumps(out_rows))
    if ckpt_path.exists():
        ckpt_path.unlink()
    stop_count = sum(r["finish_reason"] == "stop" for r in out_rows)
    total_dt = time.perf_counter() - t0
    log(f"DONE domain={args.domain} split={args.split}: {len(out_rows)} rows, "
        f"{stop_count} stopped / {len(out_rows)-stop_count} capped, "
        f"generation_seconds={dt_gen:.1f}, total_seconds={total_dt:.1f}, "
        f"peak_rss_mb={peak_rss_mb():.0f}, peak_cuda_mb={torch.cuda.max_memory_allocated()/2**20:.0f}")
    log(f"wrote {out_path}")


if __name__ == "__main__":
    main()
