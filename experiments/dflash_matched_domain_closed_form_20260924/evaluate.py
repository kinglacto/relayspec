#!/usr/bin/env python3
"""Canonical mapped-only Transformers evaluation for the closed-form export."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
import sys
import time
from pathlib import Path

from common import HERE, ROOT, digest, guard, read, resolve, run_id, sha, write


BASE = ROOT / "experiments/dflash_matched_domain_20260922"
OLD = ROOT / "experiments/dflash_phase2_20260913"
UPSTREAM = ROOT / "experiments/dflash_transformers_20260912/upstream"
LLAMA_DATE = "22 Sep 2026"


def rows(domain, split):
    path = BASE / f"data/frozen/{domain}_{split}.json"
    values = read(path)["rows"]
    expected = 128 if split == "confirmation" else 4
    if len(values) != expected:
        raise RuntimeError(f"Expected {expected} {split} rows")
    return values, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True, choices=["T1", "T2", "T4"])
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--timing-pass", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    guard("eval", args.preflight)
    if args.preflight:
        audit = read(HERE / f"validation/{args.pair}_{args.domain}_solver_machine_audit.json")
        if not audit.get("passed") or audit.get("unresolved_disagreements"):
            raise RuntimeError("Solver preflight has not passed its machine gate")

    checkpoint = resolve(args.checkpoint) if args.checkpoint else (
        HERE / ("preflight" if args.preflight else "fits") /
        run_id(args.pair, args.domain) / "export/overrides.safetensors"
    )
    if not checkpoint.is_file():
        raise RuntimeError(f"Missing closed-form checkpoint: {checkpoint}")
    config = read(OLD / f"configs/{args.pair}.json")
    case = {
        "target": config["target_model"],
        "tokenizer": config["target_model"],
        "draft": config["source_draft"],
        "source_model": config["source_model"],
        "layers": config["target_layers"],
    }
    selected, eval_path = rows(args.domain, "confirmation")
    warmup, warmup_path = rows(args.domain, "warmup")
    contract = {
        "scope": "same_domain_closed_form_feature_only",
        "pair": args.pair,
        "domain": args.domain,
        "method": "mapped_closed_form",
        "checkpoint_sha256": sha(checkpoint),
        "eval_sha256": sha(eval_path),
        "warmup_sha256": sha(warmup_path),
        "cap": 2048,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "seed": 42,
        "precision": "bfloat16",
        "attention": "sdpa",
        "engine": "transformers",
        "timer_contract": "cuda-synchronized generation only; tokenization and CPU conversion outside",
        "upstream_sha256": sha(UPSTREAM / "dflash/model.py"),
        "bridge_sha256": sha(OLD / "t4/generation.py") if args.pair == "T4" else None,
        "code_sha256": sha(__file__),
        "versions": {name: importlib.metadata.version(name) for name in ["torch", "transformers", "safetensors"]},
    }
    key = digest(contract)
    if not args.preflight:
        release = read(HERE / f"validation/eval_{key}_release.json")
        if not (release.get("passed") and release.get("manual_audit") and release.get("contract") == key):
            raise RuntimeError("Missing or stale full-evaluation release")
    if args.preflight:
        family = "llama" if args.pair == "T4" else "qwen"
        selected = sorted(selected, key=lambda row: row["prompt_tokens_by_family"][family])
        selected = [selected[index] for index in [0, 18, 36, 54, 72, 90, 108, 127]]
    output = HERE / ("preflight_evaluations" if args.preflight else "evaluations") / key / f"pass{args.timing_pass}.json"
    result = read(output) if output.exists() else {
        "key": key, "contract": contract, "rows": [], "complete": False,
        "preflight": args.preflight, "timing_pass": args.timing_pass,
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
    draft = DFlashDraftModel.from_pretrained(
        resolve(case["draft"]), dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True,
    ).cuda().eval()
    draft.target_layer_ids = case["layers"]
    weights = load_file(str(checkpoint))
    if set(weights) != {"fc.weight"}:
        raise RuntimeError("Closed-form export must contain only fc.weight")
    weight = weights["fc.weight"]
    draft.fc = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="cuda", dtype=torch.bfloat16)
    _, unexpected = draft.load_state_dict(weights, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")

    # Use the existing, audited cross-transfer embedding/head facade.
    sys.modules.pop("common", None)
    sys.path.insert(0, str(OLD))
    from assets import embeddings_head
    from runtime import TargetFacade
    embedding, head = embeddings_head(resolve(case["source_model"]))
    wrapped = TargetFacade(target, embedding, head)
    generate = dflash_generate
    extra = {}
    if args.pair == "T4":
        sys.path.insert(0, str(OLD / "t4"))
        spec = importlib.util.spec_from_file_location("closed_form_t4_bridge", OLD / "t4/generation.py")
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        generate = bridge.cross_generate
        extra = {
            "source_tokenizer": AutoTokenizer.from_pretrained(resolve(case["source_model"]), local_files_only=True),
            "target_tokenizer": tokenizer,
        }
    stops = stop_token_ids(target, tokenizer)
    family = "llama" if args.pair == "T4" else "qwen"

    def prompt_ids(row):
        stored = row["prompt_token_ids_by_family"][family]
        kwargs = {"tokenize": True, "return_dict": False, "add_generation_prompt": True}
        if args.pair == "T4":
            kwargs["date_string"] = LLAMA_DATE
        else:
            kwargs["enable_thinking"] = False
        actual = tokenizer.apply_chat_template(row["messages"], **kwargs)
        if actual != stored:
            raise RuntimeError(f"Runtime prompt contract changed: {row['source_row_id']}")
        return stored

    def call(row, cap):
        ids = prompt_ids(row)
        torch.manual_seed(42)
        return generate(
            draft, wrapped, torch.tensor([ids], device="cuda"), cap, stops,
            0.0, 1.0, 0, block_size=16, return_stats=True, **extra,
        )

    for row in warmup[:2]:
        call(row, 64)
    complete = {row["id"] for row in result["rows"]}
    caps = [1, 16, 64, 64, 64, 64, 64, 2048]
    for index, row in enumerate(selected):
        if row["id"] in complete:
            continue
        cap = caps[index] if args.preflight else 2048
        ids = prompt_ids(row)
        torch.manual_seed(42)
        torch.cuda.synchronize()
        started = time.perf_counter()
        stats = generate(
            draft, wrapped, torch.tensor([ids], device="cuda"), cap, stops,
            0.0, 1.0, 0, block_size=16, return_stats=True, **extra,
        )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        generated = stats.output_ids[0, len(ids):].tolist()
        if not (0 < len(generated) <= cap):
            raise RuntimeError("Invalid generated length")
        result["rows"].append({
            "id": row["id"],
            "source_row_id": row["source_row_id"],
            "input_ids": ids,
            "output_ids": generated,
            "text": tokenizer.decode(generated, skip_special_tokens=True),
            "seconds": seconds,
            "cap": cap,
            "finish_reason": "stop" if generated[-1] in stops else "length",
            "acceptance_lengths": stats.acceptance_lengths,
            "ttft": stats.time_to_first_token,
        })
        write(output, result)
        print("EVAL", args.pair, args.domain, row["source_row_id"], seconds, len(generated), flush=True)
    result.update(
        complete=True,
        job_id=os.environ["SLURM_JOB_ID"],
        gpu_name=torch.cuda.get_device_name(),
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
    )
    write(output, result)


if __name__ == "__main__":
    main()
