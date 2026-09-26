#!/usr/bin/env python3
"""Pinned Transformers T1 evaluation on held-out matched-domain prompts."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPANSION = ROOT / "experiments/paper_expansion_20260919"
sys.path.insert(0, str(EXPANSION))
from common import digest, read, require_release, resolve, sha, source_hashes, write  # noqa: E402
from evaluate import asset_pins  # noqa: E402


AUDITED_ORIGINAL_MAPPED_CONTRACT = {
    "codealpaca": "ccf6d9c86fc2fd14422f39d78aeef412ca8a9a8896c594496ecd9f8f42fdc9a5",
    "chat": "5d57da5f3a67cb08e2859baf46afb16bb04de0a8311cbbc31dd64650cd1db73d",
}


def rows(domain: str, split: str) -> list[dict]:
    record = read(HERE / f"data/frozen/{domain}_{split}.json")
    values = record["rows"]
    expected = 128 if split == "confirmation" else 4
    if len(values) != expected:
        raise RuntimeError(f"Expected {expected} {split} rows; found {len(values)}")
    return values


def checkpoint(domain: str, checkpoint_seed: int) -> Path:
    return EXPANSION / "fits" / f"T1_subsetmatched_{domain}_{checkpoint_seed}_fivew" / "export" / "overrides.safetensors"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    parser.add_argument("--method", required=True, choices=["ar", "native", "mapped"])
    parser.add_argument("--checkpoint-seed", type=int, default=20260922)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument(
        "--timing-pass", type=int, default=0,
        help="Independent timing repetition. Pass 0 preserves the original contract.",
    )
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Evaluation requires a recorded Slurm allocation")

    config = read(ROOT / "experiments/dflash_phase2_20260913/configs/T1.json")
    case = {
        "target": config["target_model"],
        "tokenizer": config["target_model"],
        "draft": config["native_draft"] if args.method == "native" else config["source_draft"],
        "source_model": config["source_model"],
        "layers": config["native_layers"] if args.method == "native" else config["target_layers"],
        "pair": "T1",
    }
    eval_rows = rows(args.domain, "confirmation")
    warmup_rows = rows(args.domain, "warmup")
    mapped_checkpoint = checkpoint(args.domain, args.checkpoint_seed) if args.method == "mapped" else None
    if mapped_checkpoint is not None and not mapped_checkpoint.is_file():
        raise RuntimeError(f"Missing fitted checkpoint: {mapped_checkpoint}")

    upstream = ROOT / "experiments/dflash_transformers_20260912/upstream"
    contract = {
        "domain": args.domain,
        "method": args.method,
        "checkpoint_selection_seed": args.checkpoint_seed if args.method == "mapped" else None,
        "case": case,
        "eval_sha256": sha(HERE / f"data/frozen/{args.domain}_confirmation.json"),
        "warmup_sha256": sha(HERE / f"data/frozen/{args.domain}_warmup.json"),
        "checkpoint_sha256": sha(mapped_checkpoint) if mapped_checkpoint else None,
        "cap": 2048,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "seed": 42,
        "precision": "bfloat16",
        "attention": "sdpa",
        "engine": "transformers",
        "block_size": 1 if args.method == "ar" else 16,
        "timer_contract": "cuda-synchronized generation only; tokenization and CPU output conversion outside",
        "upstream_sha256": sha(upstream / "dflash/model.py"),
        "code_sha256": sha(__file__),
        "artifact_sha256": asset_pins(case),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ["torch", "transformers", "safetensors"]
        },
    }
    base_key = digest(contract)
    if args.timing_pass < 0:
        raise RuntimeError("timing pass must be non-negative")
    if args.timing_pass:
        # Pass 0 was produced and manually audited before the timing-pass CLI
        # was added. Pin that immutable audited contract explicitly rather than
        # pretending the source-file hash remained unchanged.
        if args.method != "mapped":
            raise RuntimeError("Timing repetitions are authorized only for mapped DFlash")
        if args.checkpoint_seed == 20260922:
            base_key = AUDITED_ORIGINAL_MAPPED_CONTRACT[args.domain]
        contract["timing_pass"] = args.timing_pass
        contract["validated_parent_contract"] = base_key
    key = digest(contract)
    if not args.preflight:
        # A timing repetition changes no model, prompt, decoding, or output
        # contract. It inherits the manually audited pass-0 release while
        # receiving a distinct immutable output key.
        require_release(HERE / "validation" / f"eval_{base_key}_release.json", base_key)

    selected = eval_rows
    if args.preflight:
        ordered = sorted(eval_rows, key=lambda row: row["prompt_tokens_by_family"]["qwen"])
        selected = [ordered[index] for index in [0, 18, 36, 54, 72, 90, 108, 127]]
    output = HERE / ("preflight_evaluations" if args.preflight else "evaluations") / key / "part0.json"
    result = read(output) if output.exists() else {
        "key": key, "contract": contract, "rows": [], "complete": False,
        "preflight": args.preflight,
    }
    if result["complete"]:
        print("EVALUATION_ALREADY_COMPLETE", args.domain, args.method)
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import load_file

    sys.path.insert(0, str(upstream))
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
    stops = stop_token_ids(target, tokenizer)
    wrapped = target
    if args.method == "ar":
        draft = SimpleNamespace(config=target.config, block_size=1, mask_token_id=0)
    else:
        draft = DFlashDraftModel.from_pretrained(
            resolve(case["draft"]), dtype=torch.bfloat16,
            attn_implementation="sdpa", local_files_only=True,
        ).cuda().eval()
        draft.target_layer_ids = case["layers"]
        if args.method == "mapped":
            weights = load_file(str(mapped_checkpoint))
            weight = weights["fc.weight"]
            draft.fc = torch.nn.Linear(
                weight.shape[1], weight.shape[0], bias=False,
                device="cuda", dtype=torch.bfloat16,
            )
            _, unexpected = draft.load_state_dict(weights, strict=False)
            if unexpected:
                raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")
            del sys.modules["common"]
            old = ROOT / "experiments/dflash_phase2_20260913"
            sys.path.insert(0, str(old))
            from assets import embeddings_head
            from runtime import TargetFacade
            embedding, head = embeddings_head(resolve(case["source_model"]))
            wrapped = TargetFacade(target, embedding, head)

    def prompt_ids(row: dict) -> list[int]:
        stored = row["prompt_token_ids_by_family"]["qwen"]
        actual = tokenizer.apply_chat_template(
            row["messages"], tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        if stored != actual:
            raise RuntimeError(f"Runtime prompt contract changed: {row['source_row_id']}")
        return stored

    def call(row: dict, cap: int):
        torch.manual_seed(42)
        ids = prompt_ids(row)
        return dflash_generate(
            draft, wrapped, torch.tensor([ids], device="cuda"), cap, stops,
            0.0, 1.0, 0, block_size=1 if args.method == "ar" else 16,
            return_stats=True,
        )

    for row in warmup_rows[:2]:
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
        stats = dflash_generate(
            draft, wrapped, torch.tensor([ids], device="cuda"), cap, stops,
            0.0, 1.0, 0, block_size=1 if args.method == "ar" else 16,
            return_stats=True,
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        generated = stats.output_ids[0, len(ids):].tolist()
        if not (0 < len(generated) <= cap):
            raise RuntimeError("Invalid output length")
        item = {
            "id": row["id"], "source_row_id": row["source_row_id"],
            "input_ids": ids, "output_ids": generated,
            "text": tokenizer.decode(generated, skip_special_tokens=True),
            "seconds": seconds, "cap": cap,
            "finish_reason": "stop" if generated[-1] in stops else "length",
            "acceptance_lengths": stats.acceptance_lengths,
            "ttft": stats.time_to_first_token,
        }
        result["rows"].append(item)
        write(output, result)
        print("EVAL", args.domain, args.method, row["source_row_id"], seconds, len(generated), flush=True)
    result.update(
        complete=True, job_id=os.environ["SLURM_JOB_ID"],
        gpu_name=torch.cuda.get_device_name(),
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
    )
    write(output, result)


if __name__ == "__main__":
    main()
