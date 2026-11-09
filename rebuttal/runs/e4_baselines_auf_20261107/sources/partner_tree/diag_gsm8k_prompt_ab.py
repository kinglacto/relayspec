"""A/B the GSM8K prompt contract, unadapted drafter only.

Same 128 questions, same target+LoRA, same drafter -- the ONLY difference is
whether the question is wrapped in the GRPO adapter's trained instruction
template (experiments/dflash_lora_pilot_20260906/setup/math_contract.json).

If our high unadapted tau (5.95 vs the project's recorded 4.472) is caused by
prompting the RL-tuned target outside its trained contract, wrapping should
pull tau down toward 4.47.
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path.home() / "sd2_baseline"
sys.path.insert(0, str(ROOT / "SpecForge"))
sys.path.insert(0, str(ROOT))

from eval_speedup import build_target, build_draft, run_eval, EVAL_CAP, log  # noqa: E402

CONTRACT_PROMPT = (
    "Solve the math problem. Show brief reasoning, then end with '#### <answer>'.\n\n"
    "Problem: {q}\nSolution:"
)


def extract_question(text: str) -> str:
    """Pull the bare question out of our stored chat-templated prompt."""
    a = text.split("<|im_start|>user\n", 1)[1]
    return a.split("<|im_end|>", 1)[0].strip()


def main():
    target, tokenizer = build_target("gsm8k")
    rows = json.loads((ROOT / "data" / "responses" / "gsm8k_eval.json").read_text())
    cap = EVAL_CAP["gsm8k"]

    bare_rows, wrapped_rows = [], []
    for r in rows:
        q = extract_question(tokenizer.decode(r["prompt_token_ids"]))
        wrapped_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": CONTRACT_PROMPT.format(q=q)}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=False,
        )
        bare_rows.append({"group_id": r["group_id"], "prompt_token_ids": r["prompt_token_ids"]})
        wrapped_rows.append({"group_id": r["group_id"], "prompt_token_ids": list(wrapped_ids)})

    log("sample WRAPPED prompt:")
    print(repr(tokenizer.decode(wrapped_rows[0]["prompt_token_ids"])), flush=True)

    draft = build_draft("gsm8k", steering_ckpt=None)
    a = run_eval("unadapted_BARE(ours)", draft, target, tokenizer, bare_rows, cap)
    b = run_eval("unadapted_WRAPPED(contract)", draft, target, tokenizer, wrapped_rows, cap)

    log("=" * 60)
    log(f"bare    : tau={a['tau']:.3f}  tps={a['tokens_per_second']:.2f}  tokens={a['total_tokens']}")
    log(f"wrapped : tau={b['tau']:.3f}  tps={b['tokens_per_second']:.2f}  tokens={b['total_tokens']}")
    log(f"project's recorded GSM8K native/unadapted tau = 4.472")


if __name__ == "__main__":
    main()
