#!/usr/bin/env python3
"""Replace one unusable T4 Chat rollout with a released reserve example."""

from __future__ import annotations

import argparse
import hashlib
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
sys.path.insert(0, str(EXPANSION))
from common import digest, read, resolve, sha, write  # noqa: E402
from evaluate import resolve_case  # noqa: E402

BAD_ID = "b38f49d865f14c2d6fb0aa2864490b3af12f3da576c1e0e845b3c625116d0477"
REPLACEMENT_ID = "00078cdbd9f0be20169c7335ccc51f40ebe3d2932070f6eabb0bf8266ae9ded3"
LLAMA_DATE = "22 Sep 2026"


def released_candidate() -> dict:
    receipt_path = BASE / "data/seed_extension/release_receipt.json"
    receipt = read(receipt_path)
    candidate_path = BASE / "data/seed_extension/chat.json"
    if not (receipt["passed"] and receipt["manual_audit"]):
        raise RuntimeError("Reserve cohort is not released")
    if sha(candidate_path) != receipt["artifacts"]["chat.json"]:
        raise RuntimeError("Reserve Chat cohort changed after release")
    matches = [row for row in read(candidate_path)["rows"] if row["id"] == REPLACEMENT_ID]
    if len(matches) != 1:
        raise RuntimeError("Pinned replacement is missing or duplicated")
    frozen_ids = set()
    for split in ["train", "warmup", "development", "confirmation"]:
        frozen_ids.update(row["id"] for row in read(BASE / f"data/frozen/chat_{split}.json")["rows"])
    if REPLACEMENT_ID in frozen_ids:
        raise RuntimeError("Replacement overlaps the frozen cohort")
    return matches[0]


def setup() -> tuple[dict, object, dict, str, Path]:
    from transformers import AutoTokenizer

    case = resolve_case(SimpleNamespace(pair="T4", size="4b", domain=None, task="chat", method="mapped"))
    tokenizer = AutoTokenizer.from_pretrained(resolve(case["tokenizer"]), local_files_only=True)
    row = released_candidate()
    prompt_ids = tokenizer.apply_chat_template(
        row["messages"], tokenize=True, return_dict=False,
        add_generation_prompt=True, date_string=LLAMA_DATE,
    )
    if prompt_ids != row["prompt_token_ids_by_family"]["llama"]:
        raise RuntimeError("Runtime Llama tokenizer disagrees with the released reserve row")
    prepared = {
        "id": row["id"], "source_row_id": row["source_row_id"],
        "messages": row["messages"], "prompt_token_ids": prompt_ids,
    }
    original_release = next((HERE / "validation").glob("pair_collection_T4_chat_*_release.json"))
    quarantine_audit = HERE / "validation/T4_chat_alignment_eligibility_audit.json"
    contract = {
        "scope": "T4_matched_chat_single_record_repair",
        "bad_id": BAD_ID, "replacement_id": REPLACEMENT_ID,
        "reserve_release_sha256": sha(BASE / "data/seed_extension/release_receipt.json"),
        "reserve_chat_sha256": sha(BASE / "data/seed_extension/chat.json"),
        "original_collection_release_sha256": sha(original_release),
        "eligibility_audit_sha256": sha(quarantine_audit),
        "target": case["target"], "source_model": case["source_model"],
        "generation": "vLLM greedy BF16; TP1; max_num_seqs=128; 8192 batch tokens; prefix cache disabled; seed 42",
        "response_cap": 4096, "max_model_len": 8192,
        "llama_date": LLAMA_DATE,
        "code_sha256": sha(__file__),
    }
    key = digest(contract)
    folder = HERE / "repairs/T4/chat" / key
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "contract.json", contract)
    return case, tokenizer, prepared, key, folder


def generate() -> None:
    from transformers import AutoTokenizer, GenerationConfig
    from vllm import LLM, SamplingParams

    case, tokenizer, prepared, key, folder = setup()
    rollout_path = folder / "rollouts" / f"{digest(prepared['id'])}.json"
    if not rollout_path.exists():
        generation_config = GenerationConfig.from_pretrained(resolve(case["target"]), local_files_only=True)
        stops = generation_config.eos_token_id
        stops = stops if isinstance(stops, list) else [stops]
        engine = LLM(
            model=str(resolve(case["target"])), tokenizer=str(resolve(case["tokenizer"])),
            dtype="bfloat16", seed=42, tensor_parallel_size=1,
            enable_prefix_caching=False, max_num_seqs=128,
            max_num_batched_tokens=8192, max_model_len=8192,
            gpu_memory_utilization=0.9, generation_config="vllm",
        )
        params = SamplingParams(
            temperature=0, top_p=1, top_k=-1, max_tokens=4096,
            seed=42, stop_token_ids=stops,
        )
        start = time.perf_counter()
        result = engine.generate(
            [{"prompt_token_ids": prepared["prompt_token_ids"]}], params, use_tqdm=False,
        )[0]
        output = result.outputs[0]
        output_ids = list(output.token_ids)
        if not output_ids or output.finish_reason not in ["stop", "length"]:
            raise RuntimeError("Invalid replacement rollout")
        write(rollout_path, {
            **prepared, "output_ids": output_ids,
            "full_ids": prepared["prompt_token_ids"] + output_ids,
            "finish_reason": output.finish_reason, "stop_reason": output.stop_reason,
            "contract": key, "batch_seconds": time.perf_counter() - start,
        })
    rollout = read(rollout_path)
    source_tokenizer = AutoTokenizer.from_pretrained(resolve(case["source_model"]), local_files_only=True)
    sys.path.insert(0, str(ROOT / "experiments/dflash_phase2_20260913/t4/upstream"))
    from experiments.handoff_transfer.cross.alignment import aligned_blocks

    full = rollout["full_ids"]
    alignment = aligned_blocks(
        full, 1, source_tokenizer, tokenizer,
        candidate_positions=range(1, len(full) - 1),
    )
    population = sorted(alignment["blocks"], key=lambda block: block["target_anchor"])
    npre = sum(block["target_anchor"] < len(rollout["prompt_token_ids"]) for block in population)
    passed = 0 < npre < len(population)
    write(folder / "alignment.json", alignment)
    audit = {
        "passed": passed, "manual_audit": False, "contract": key,
        "bad_id": BAD_ID, "replacement_id": REPLACEMENT_ID,
        "prompt_tokens": len(rollout["prompt_token_ids"]),
        "response_tokens": len(rollout["output_ids"]),
        "finish_reason": rollout["finish_reason"],
        "aligned_blocks": len(population), "aligned_prompt_blocks": npre,
        "aligned_response_blocks": len(population) - npre,
        "decoded_response": tokenizer.decode(rollout["output_ids"], skip_special_tokens=False),
    }
    write(HERE / "validation/T4_chat_repair_preflight_audit.json", audit)
    if not passed:
        raise RuntimeError("Pinned reserve record also lacks eligible aligned endpoints")
    print(HERE / "validation/T4_chat_repair_preflight_audit.json")


def capture() -> None:
    import importlib.util

    case, tokenizer, prepared, key, folder = setup()
    release = read(HERE / "validation/T4_chat_repair_release.json")
    if not (release["passed"] and release["manual_audit"] and release["contract"] == key):
        raise RuntimeError("Replacement preflight has not been manually released")
    alignment = read(folder / "alignment.json")
    sys.path.insert(0, str(ROOT / "experiments/dflash_phase2_20260913/t4/upstream"))
    from experiments.handoff_transfer.cross import alignment as alignment_module

    def cached(ids, prompt_length, source_tokenizer, target_tokenizer, block_size=16, candidate_positions=None):
        rollout = read(folder / "rollouts" / f"{digest(prepared['id'])}.json")
        if ids != rollout["full_ids"]:
            raise RuntimeError("Replacement alignment requested for unknown IDs")
        return alignment

    alignment_module.aligned_blocks = cached
    spec = importlib.util.spec_from_file_location("repair_collect_missing", EXPANSION / "collect_missing.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.capture(SimpleNamespace(scope="T4", preflight=False), case, tokenizer, [prepared], folder, key)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["generate", "capture"])
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Repair requires a recorded Slurm allocation")
    generate() if args.stage == "generate" else capture()


if __name__ == "__main__":
    main()
