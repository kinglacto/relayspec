"""Build the 128-prompt eval splits for the Qwen3-8B stretch targets.

gsm8k_8b: reuses the existing 4B GSM8K eval split verbatim -- same official
openai/gsm8k test-set prompts, same tokenizer (verified byte-identical
between the Qwen3-4B and Qwen3-8B checkpoints), so the split is valid
regardless of target size.

codealpaca_8b: fresh split via the same recipe already used for nanocoder
(HuggingFaceH4/CodeAlpaca_20K's own official train/test split, seed 20260909
shuffle, dedup, exclude eval prompts seen in train), tokenized with the
Qwen3-8B target's chat template and the codealpaca adapter's own tokenizer.

No generation needed here -- eval_speedup.py runs spec_generate live, so we
only need tokenized prompts, not pre-generated responses.
"""
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path.home() / "sd2_baseline"
ROOT_8B = Path("/tmp/mukund.hebbar/sd2_8b")
OUT = ROOT / "data" / "responses"
OUT.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stripped_sha256(s):
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()


def build_gsm8k_8b():
    src = ROOT / "data" / "responses" / "gsm8k_eval.json"
    rows = json.loads(src.read_text())
    log(f"gsm8k_8b: reusing {len(rows)} rows verbatim from {src.name}")
    (OUT / "gsm8k_8b_eval.json").write_text(json.dumps(rows))


def build_codealpaca_8b():
    from datasets import load_dataset
    from transformers import AutoTokenizer

    target_path = ROOT_8B / "model_staging" / "dflash_qwen3_8b" / "target"
    adapter_path = ROOT_8B / "model_staging" / "adapters8b" / "codealpaca"
    tokenizer = AutoTokenizer.from_pretrained(target_path)

    rev = "798c567f69c8f4b12fc191015e59ee34e9afe00d"
    d = load_dataset("HuggingFaceH4/CodeAlpaca_20K", revision=rev)
    log(f"codealpaca_8b: publisher pre-split train={len(d['train'])} test={len(d['test'])}")

    def dedup(rows):
        seen, out = set(), []
        for r in rows:
            h = stripped_sha256(r["prompt"])
            if h in seen:
                continue
            seen.add(h)
            out.append(r)
        return out

    train_pool = dedup(list(d["train"]))
    test_pool = dedup(list(d["test"]))
    train_hashes_all = {stripped_sha256(r["prompt"]) for r in train_pool}

    eval_pool = [r for r in test_pool if stripped_sha256(r["prompt"]) not in train_hashes_all]
    rng_eval = random.Random(20260909)
    eidx = list(range(len(eval_pool)))
    rng_eval.shuffle(eidx)
    eval_sel = [eval_pool[i] for i in eidx[:128]]
    log(f"codealpaca_8b: eval pool after train-overlap exclusion = {len(eval_pool)}; selected {len(eval_sel)}")

    rows = []
    for i, r in enumerate(eval_sel):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
        rows.append({"group_id": i, "prompt_token_ids": ids})
    (OUT / "codealpaca_8b_eval.json").write_text(json.dumps(rows))
    log(f"codealpaca_8b: wrote {len(rows)} eval rows")


if __name__ == "__main__":
    build_gsm8k_8b()
    build_codealpaca_8b()
