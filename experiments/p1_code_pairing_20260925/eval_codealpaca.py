#!/usr/bin/env python3
"""P1: evaluate an arbitrary fitted T1/T2/T4 checkpoint (or native) on the fixed CodeAlpaca heldout.

Minimal copy of experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py:
prompt rendering (incl. the fixed Llama template date), warmup, facade, T4 bridge, seeds and
timer are unchanged. Changes: T1 allowed, --checkpoint path for mapped runs, outputs and
releases in this folder, timing passes allowed for every method.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "experiments/dflash_matched_domain_20260922"
EXPANSION = ROOT / "experiments/paper_expansion_20260919"
OLD = ROOT / "experiments/dflash_phase2_20260913"
UPSTREAM = ROOT / "experiments/dflash_transformers_20260912/upstream"
LLAMA_DATE = "22 Sep 2026"
sys.path.insert(0, str(EXPANSION))
from common import digest, read, require_release, resolve, sha, write  # noqa: E402
from evaluate import asset_pins  # noqa: E402


def guard(preflight: bool) -> None:
    policy = read(HERE / "execution_policy.json")
    key = "evaluation_preflight_authorized" if preflight else "evaluation_authorized"
    if not policy.get(key, False):
        raise RuntimeError(f"{key} is false; prepared evaluation is not released")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Evaluation requires a recorded Slurm allocation")


def rows(domain: str, split: str) -> list[dict]:
    values = read(BASE / f"data/frozen/{domain}_{split}.json")["rows"]
    expected = 128 if split == "confirmation" else 4
    if len(values) != expected:
        raise RuntimeError(f"Expected {expected} {split} rows, found {len(values)}")
    return values


def checkpoint(pair: str, domain: str) -> Path:
    run_id = f"{pair}_subsetmatched_{domain}_20260922_fivew"
    return HERE / "fits" / run_id / "export/overrides.safetensors"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True, choices=["T1", "T2", "T4"])
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    parser.add_argument("--checkpoint", help="repo-relative fitted checkpoint for --method mapped")
    parser.add_argument("--method", required=True, choices=["ar", "native", "mapped"])
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--timing-pass", type=int, choices=[0, 1, 2], default=0)
    args = parser.parse_args()
    guard(args.preflight)

    config = read(OLD / f"configs/{args.pair}.json")
    case = {
        "target": config["target_model"], "tokenizer": config["target_model"],
        "draft": (config["native_draft"] if args.method == "native" else
                  config["source_draft"] if args.method == "mapped" else config["target_model"]),
        "source_model": config["source_model"],
        "layers": config["native_layers"] if args.method == "native" else config["target_layers"],
        "pair": args.pair,
    }
    if (args.method == "mapped") != bool(args.checkpoint):
        raise RuntimeError("--checkpoint is required exactly for mapped runs")
    fitted = resolve(args.checkpoint) if args.method == "mapped" else None
    if fitted is not None and not fitted.is_file():
        raise RuntimeError(f"Missing fitted checkpoint: {fitted}")
    contract = {
        "pair": args.pair, "domain": args.domain, "method": args.method,
        "case": case,
        "eval_sha256": sha(BASE / f"data/frozen/{args.domain}_confirmation.json"),
        "warmup_sha256": sha(BASE / f"data/frozen/{args.domain}_warmup.json"),
        "checkpoint": args.checkpoint, "checkpoint_sha256": sha(fitted) if fitted else None, "cap": 2048,
        "temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 42,
        "precision": "bfloat16", "attention": "sdpa", "engine": "transformers",
        "block_size": 1 if args.method == "ar" else 16,
        "timer_contract": "cuda-synchronized generation only; tokenization and CPU output conversion outside",
        "upstream_sha256": sha(UPSTREAM / "dflash/model.py"),
        "bridge_sha256": sha(OLD / "t4/generation.py") if args.pair == "T4" else None,
        "code_sha256": sha(__file__), "artifact_sha256": asset_pins(case),
        "versions": {name: importlib.metadata.version(name)
                     for name in ["torch", "transformers", "safetensors"]},
    }
    key = digest(contract)
    if not args.preflight:
        require_release(HERE / "validation" / f"eval_{key}_release.json", key)

    selected = rows(args.domain, "confirmation")
    if args.preflight:
        family = "llama" if args.pair == "T4" else "qwen"
        selected = sorted(selected, key=lambda row: row["prompt_tokens_by_family"][family])
        selected = [selected[index] for index in [0, 18, 36, 54, 72, 90, 108, 127]]
    output = HERE / ("preflight_evaluations" if args.preflight else "evaluations") / key / f"pass{args.timing_pass}.json"
    result = read(output) if output.exists() else {
        "key": key, "contract": contract, "timing_pass": args.timing_pass,
        "rows": [], "complete": False, "preflight": args.preflight,
    }
    if result["complete"]:
        print("EVALUATION_ALREADY_COMPLETE", args.pair, args.domain, args.timing_pass)
        return

    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(UPSTREAM))
    from dflash.benchmark import stop_token_ids
    from dflash.model import DFlashDraftModel, dflash_generate

    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    target = AutoModelForCausalLM.from_pretrained(
        resolve(case["target"]), dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True,
    ).cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(resolve(case["tokenizer"]), local_files_only=True)
    wrapped = target
    generate = dflash_generate
    extra = {}
    if args.method == "ar":
        draft = SimpleNamespace(config=target.config, block_size=1, mask_token_id=0)
    else:
        draft = DFlashDraftModel.from_pretrained(
            resolve(case["draft"]), dtype=torch.bfloat16,
            attn_implementation="sdpa", local_files_only=True,
        ).cuda().eval()
        draft.target_layer_ids = case["layers"]
        if args.method == "mapped":
            weights = load_file(str(fitted))
            weight = weights["fc.weight"]
            draft.fc = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False,
                                       device="cuda", dtype=torch.bfloat16)
            _, unexpected = draft.load_state_dict(weights, strict=False)
            if unexpected:
                raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")
            # Match the canonical transfer runtime: source embedding/head facade.
            sys.modules.pop("common", None)
            sys.path.insert(0, str(OLD))
            from assets import embeddings_head
            from runtime import TargetFacade
            embedding, head = embeddings_head(resolve(case["source_model"]))
            wrapped = TargetFacade(target, embedding, head)
            if args.pair == "T4":
                sys.path.insert(0, str(OLD / "t4"))
                spec = importlib.util.spec_from_file_location("matched_t4_bridge", OLD / "t4/generation.py")
                bridge = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(bridge)
                generate = bridge.cross_generate
                extra = {
                    "source_tokenizer": AutoTokenizer.from_pretrained(
                        resolve(case["source_model"]), local_files_only=True),
                    "target_tokenizer": tokenizer,
                }
    stops = stop_token_ids(target, tokenizer)
    family = "llama" if args.pair == "T4" else "qwen"

    def prompt_ids(row: dict) -> list[int]:
        stored = row["prompt_token_ids_by_family"][family]
        kwargs = dict(tokenize=True, return_dict=False, add_generation_prompt=True)
        if args.pair == "T4":
            kwargs["date_string"] = LLAMA_DATE
        else:
            kwargs["enable_thinking"] = False
        actual = tokenizer.apply_chat_template(row["messages"], **kwargs)
        if stored != actual:
            raise RuntimeError(f"Runtime prompt contract changed: {row['source_row_id']}")
        return stored

    def call(row: dict, cap: int):
        torch.manual_seed(42)
        ids = prompt_ids(row)
        return generate(
            draft, wrapped, torch.tensor([ids], device="cuda"), cap, stops,
            0.0, 1.0, 0, block_size=1 if args.method == "ar" else 16,
            return_stats=True, **extra,
        )

    for row in rows(args.domain, "warmup")[:2]:
        call(row, 64)
    completed = {row["id"] for row in result["rows"]}
    caps = [1, 16, 64, 64, 64, 64, 64, 2048]
    for index, row in enumerate(selected):
        if row["id"] in completed:
            continue
        cap = caps[index] if args.preflight else 2048
        ids = prompt_ids(row)
        torch.manual_seed(42)
        torch.cuda.synchronize()
        start = time.perf_counter()
        stats = generate(
            draft, wrapped, torch.tensor([ids], device="cuda"), cap, stops,
            0.0, 1.0, 0, block_size=1 if args.method == "ar" else 16,
            return_stats=True, **extra,
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        generated = stats.output_ids[0, len(ids):].tolist()
        if not (0 < len(generated) <= cap):
            raise RuntimeError("Invalid output length")
        result["rows"].append({
            "id": row["id"], "source_row_id": row["source_row_id"],
            "input_ids": ids, "output_ids": generated,
            "text": tokenizer.decode(generated, skip_special_tokens=True),
            "seconds": seconds, "cap": cap,
            "finish_reason": "stop" if generated[-1] in stops else "length",
            "acceptance_lengths": stats.acceptance_lengths,
            "ttft": stats.time_to_first_token,
        })
        write(output, result)
        print("EVAL", args.pair, args.domain, row["source_row_id"], seconds, len(generated), flush=True)
    result.update(complete=True, job_id=os.environ["SLURM_JOB_ID"],
                  gpu_name=torch.cuda.get_device_name(),
                  peak_cuda_bytes=torch.cuda.max_memory_allocated())
    write(output, result)


if __name__ == "__main__":
    main()
