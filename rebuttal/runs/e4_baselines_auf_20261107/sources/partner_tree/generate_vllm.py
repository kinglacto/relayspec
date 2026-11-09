"""Target(+LoRA)-generated responses via vLLM, matching the exact backend and
config the repo's own generation scripts use per domain:
  - GSM8K:     experiments/dflash_lora_pilot_20260906/benchmark_safe_r3.py
  - KiCad:     experiments/dflash_kicad_mapping_20260908/runtime.py
  - NanoCoder: experiments/dflash_nanocoder_20260909/runtime.py
LoRA is attached natively via vllm.lora.request.LoRARequest (not merged into
the model) -- same as every existing rollout/eval script in the repo.
Shards of 32 rows, checkpointed by file existence (matches generate.py's
`if p.exists(): continue` pattern), so a killed/resumed run costs nothing.
"""
import argparse
import json
import os
import time
import resource
from pathlib import Path

os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")

ROOT = Path.home() / "sd2_baseline"
SPLITS = ROOT / "data" / "splits"
OUT = ROOT / "data" / "responses_vllm"
OUT.mkdir(parents=True, exist_ok=True)

TARGET_PATH = ROOT / "model_staging" / "dflash_qwen3_4b" / "target"
ADAPTERS = {
    "gsm8k": ROOT / "model_staging" / "adapters" / "gsm8k",
    "kicad": ROOT / "model_staging" / "adapters" / "kicad",
    "nanocoder": ROOT / "model_staging" / "adapters" / "nanocoder",
}
# Per-domain vLLM config, copied from the repo's own runtime.py / benchmark_safe_r3.py.
DOMAIN_CFG = {
    "gsm8k": dict(lora_rank=32, max_model_len=5120, tokenizer=None),
    "kicad": dict(lora_rank=64, max_model_len=16384, tokenizer=None),
    "nanocoder": dict(lora_rank=32, max_model_len=8192, tokenizer="adapter"),
}
TRAIN_CAP = 4096
SHARD_SIZE = 128  # prompts submitted to engine.generate() per call / per checkpoint shard
EVAL_CAP = {"gsm8k": 2048, "kicad": 2048, "nanocoder": 2048}  # user directive: match gsm8k/nanocoder's 2048 eval cap


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def build_llm(domain, rollout: bool):
    from vllm import LLM
    cfg = DOMAIN_CFG[domain]
    adapter = ADAPTERS[domain]
    # Using an existing local vLLM 0.17.0 env for generation only (documented
    # deviation from the paper's pinned 0.28.0 -- same category as the repo's
    # own accepted deviations, e.g. kicad_contract.json's "vLLM versus author
    # Transformers"). Some 0.28-era kwargs (attention_config=, generation_config=)
    # aren't in 0.17's LLM() signature, so they're dropped here.
    kw = dict(
        model=str(TARGET_PATH), dtype="bfloat16", enable_lora=True,
        max_lora_rank=cfg["lora_rank"], max_loras=1, max_model_len=cfg["max_model_len"],
        # Concurrency headroom (KV cache) scales with max_model_len, not our actual
        # response cap (2048). At 2048 tokens/request the true achievable concurrency
        # is far above the 32/16 originally sized for longer contexts -- raise both
        # the slot count and the per-step token budget to actually use it.
        max_num_seqs=SHARD_SIZE if rollout else 64, max_num_batched_tokens=16384,
        gpu_memory_utilization=0.85, enable_prefix_caching=False, seed=0,
        attention_config={"backend": "FLASH_ATTN"},
    )
    if cfg["tokenizer"] == "adapter":
        kw["tokenizer"] = str(adapter)
    return LLM(**kw)


def build_request(domain):
    from vllm.lora.request import LoRARequest
    return LoRARequest(domain, 1, str(ADAPTERS[domain]))


def build_inputs(engine, rows):
    # rows carry a full "messages" list (system + contract-wrapped user) from
    # prepare_splits.py -- apply the chat template to that directly rather
    # than reconstructing a user-only turn, which previously silently dropped
    # GSM8K's instruction wrapper and NanoCoder's system prompt.
    tok = engine.get_tokenizer()
    out = []
    for r in rows:
        ids = tok.apply_chat_template(
            r["messages"],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
        out.append({"prompt_token_ids": ids})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["gsm8k", "kicad", "nanocoder"])
    ap.add_argument("--split", required=True, choices=["train", "eval"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    assert 0 <= args.worker < args.workers

    t0 = time.perf_counter()
    from vllm import SamplingParams

    rows = json.loads((SPLITS / f"{args.domain}_{args.split}.json").read_text())
    if args.limit:
        rows = rows[:args.limit]
    for i, r in enumerate(rows):
        r["group_id"] = i
    cap = TRAIN_CAP if args.split == "train" else EVAL_CAP[args.domain]

    log(f"domain={args.domain} split={args.split}: building vLLM engine "
        f"(cfg={DOMAIN_CFG[args.domain]}, cap={cap}, n={len(rows)})")
    engine = build_llm(args.domain, rollout=(args.split == "train"))
    log(f"engine ready in {time.perf_counter()-t0:.1f}s")

    out_dir = OUT / args.domain / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    request = build_request(args.domain)
    params = SamplingParams(temperature=0, top_p=1, top_k=-1, max_tokens=cap, seed=0)

    n_shards = 0
    n_generated = 0
    for start in range(0, len(rows), SHARD_SIZE):
        if (start // SHARD_SIZE) % args.workers != args.worker:
            continue
        shard_path = out_dir / f"{start:05d}.json"
        expected_n = len(rows[start:start + SHARD_SIZE])
        if shard_path.exists():
            existing_n = len(json.loads(shard_path.read_text())["rows"])
            if existing_n == expected_n:
                n_shards += 1
                continue
            log(f"  shard {start:05d}: found incomplete ({existing_n}/{expected_n} rows), regenerating")
        batch = rows[start:start + SHARD_SIZE]
        ins = build_inputs(engine, batch)
        t_shard = time.perf_counter()
        outs = engine.generate(ins, params, lora_request=request, use_tqdm=False)
        dt = time.perf_counter() - t_shard
        saved = []
        for x, inp, o in zip(batch, ins, outs):
            out0 = o.outputs[0]
            ids = list(out0.token_ids)
            saved.append({
                "group_id": x["group_id"], "prompt_token_ids": inp["prompt_token_ids"],
                "output_ids": ids, "full_ids": inp["prompt_token_ids"] + ids,
                "finish_reason": out0.finish_reason,
            })
        tmp = shard_path.with_suffix(".part")
        tmp.write_text(json.dumps({"rows": saved, "seconds": dt}))
        tmp.replace(shard_path)
        n_shards += 1
        n_generated += len(saved)
        log(f"  shard {start:05d}: {len(saved)} rows in {dt:.1f}s "
            f"({dt/len(saved):.2f}s/row), peak RSS {peak_rss_mb():.0f} MB")

    all_rows = []
    for p in sorted(out_dir.glob("*.json")):
        all_rows.extend(json.loads(p.read_text())["rows"])
    final_path = (ROOT / "data" / "responses" / f"{args.domain}_{args.split}.json")
    final_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.write_text(json.dumps(all_rows))

    stop_count = sum(r["finish_reason"] == "stop" for r in all_rows)
    dt_total = time.perf_counter() - t0
    log(f"DONE domain={args.domain} split={args.split}: {len(all_rows)} rows "
        f"({n_generated} newly generated this run), {stop_count} stopped / "
        f"{len(all_rows)-stop_count} capped, total_seconds={dt_total:.1f}, "
        f"peak_rss_mb={peak_rss_mb():.0f}")
    log(f"wrote {final_path}")


if __name__ == "__main__":
    main()
