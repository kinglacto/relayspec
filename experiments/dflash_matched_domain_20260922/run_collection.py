#!/usr/bin/env python3
"""Canonical T1 rollout generation and paired feature capture for matched data.

Generation intentionally mirrors paper_expansion_20260919/collect_missing.py.
Feature capture delegates to that audited collector's cross-transfer path.
"""

from __future__ import annotations

import argparse
import hashlib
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
from common import digest, read, resolve, sha, write  # noqa: E402
from evaluate import resolve_case  # noqa: E402
from collect_missing import capture  # noqa: E402


def released_rows(domain: str) -> list[dict]:
    frozen = HERE / "data/frozen"
    receipt = read(frozen / "release_receipt.json")
    if not (
        receipt["training_ready"]
        and receipt["manual_audit_complete"]
        and receipt["unresolved_disagreements"] == 0
    ):
        raise RuntimeError("Matched-domain dataset has not passed its release gate")
    path = frozen / f"{domain}_train.json"
    expected = receipt["artifact_sha256_before_release_receipt"][path.name]
    if sha(path) != expected:
        raise RuntimeError(f"Frozen {domain} manifest changed after manual audit")
    rows = read(path)["rows"]
    if len(rows) != 16_384 or len({row["id"] for row in rows}) != 16_384:
        raise RuntimeError("Expected 16,384 unique frozen training prompts")
    return rows


def build_contract(domain: str, case: dict, prepared: list[dict]) -> dict:
    artifacts = [
        resolve(case["target"]) / "config.json",
        resolve(case["tokenizer"]) / "tokenizer_config.json",
        resolve(case["draft"]) / "config.json",
        ROOT / "experiments/dflash_phase2_20260913/configs/T1.json",
        ROOT / "experiments/dflash_transformers_20260912/upstream/dflash/model.py",
        ROOT / "experiments/dflash_mse25_20260914/sampling.py",
        ROOT / "experiments/dflash_phase2_20260913/common.py",
        EXPANSION / "collect_missing.py",
    ]
    for name in ["tokenizer.json", "vocab.json", "merges.txt", "special_tokens_map.json"]:
        path = resolve(case["tokenizer"]) / name
        if path.is_file():
            artifacts.append(path)
    for field in ["target", "source_model"]:
        directory = resolve(case[field])
        artifacts.extend(directory.glob("*.safetensors"))
        for name in ["config.json", "model.safetensors.index.json"]:
            path = directory / name
            if path.is_file():
                artifacts.append(path)
    return {
        "scope": f"T1_matched_{domain}",
        "pair": "T1",
        "domain": domain,
        "case": case,
        "dataset_release_sha256": sha(HERE / "data/frozen/release_receipt.json"),
        "train_manifest_sha256": sha(HERE / f"data/frozen/{domain}_train.json"),
        "artifacts": {str(path): sha(path) for path in artifacts},
        "selected_ids_sha256": digest([row["id"] for row in prepared]),
        "selected_count": len(prepared),
        "response_cap": 4096,
        "seed": 42,
        "code_sha256": sha(__file__),
        "upstream_collector_sha256": sha(EXPANSION / "collect_missing.py"),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ["torch", "transformers", "vllm", "peft"]
        },
        "generator": "vLLM greedy BF16; TP1; 128 sequences; 8192 batch tokens; prefix cache disabled",
        "capture_backend": "Transformers BF16 SDPA; paired target/source teacher-forced passes",
        "position_sampling": "Canonical dflash_mse25_20260914 prompt_response 25% selection",
    }


def prepare(domain: str, preflight: bool):
    rows = released_rows(domain)
    case = resolve_case(SimpleNamespace(pair="T1", size="4b", domain=None, task="chat", method="mapped"))
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(resolve(case["tokenizer"]), local_files_only=True)
    prepared = []
    for row in rows:
        stored = row["prompt_token_ids_by_family"]["qwen"]
        actual = tokenizer.apply_chat_template(
            row["messages"], tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False
        )
        if stored != actual:
            raise RuntimeError(f"Runtime tokenizer disagrees for {row['source_row_id']}")
        if len(stored) > 1024 or len(stored) + 4096 > 8192:
            raise RuntimeError("Frozen training prompt violates collection context contract")
        prepared.append({
            "id": row["id"], "source_row_id": row["source_row_id"],
            "messages": row["messages"], "prompt_token_ids": stored,
        })
    contract = build_contract(domain, case, prepared)
    key = digest(contract)
    folder = HERE / ("preflight_collection" if preflight else "collection") / domain / key
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "contract.json", contract)
    if preflight:
        ranked = sorted(prepared, key=lambda row: len(row["prompt_token_ids"]))
        indices = sorted(set([0, len(ranked) // 3, 2 * len(ranked) // 3, len(ranked) - 1]))
        prepared = [dict(ranked[index], cap=cap) for index, cap in zip(indices, [1, 64, 256, 4096])]
    return case, tokenizer, prepared, contract, key, folder


def generate(domain: str, preflight: bool) -> None:
    case, _, prepared, contract, key, folder = prepare(domain, preflight)
    if not preflight:
        release = read(HERE / f"validation/collection_{domain}_{key}_release.json")
        if not (release.get("passed") and release.get("manual_audit") and release.get("contract") == key):
            raise RuntimeError("Missing or stale reviewed full-collection release")
    for variable, leaf in [
        ("VLLM_CACHE_ROOT", "vllm"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"),
    ]:
        os.environ[variable] = str(HERE / "runtime_cache" / domain / leaf)

    pending = []
    for row in prepared:
        path = folder / "rollouts" / f"{digest(row['id'])}.json"
        if path.exists():
            saved = read(path)
            if saved["contract"] != key or saved["prompt_token_ids"] != row["prompt_token_ids"]:
                raise RuntimeError("Stale rollout encountered")
        else:
            pending.append(row)
    if not pending:
        print("GENERATION_ALREADY_COMPLETE", domain)
        return

    from transformers import GenerationConfig
    from vllm import LLM, SamplingParams

    generation_config = GenerationConfig.from_pretrained(resolve(case["target"]), local_files_only=True)
    stops = generation_config.eos_token_id
    stops = stops if isinstance(stops, list) else [stops]
    engine = LLM(
        model=str(resolve(case["target"])), tokenizer=str(resolve(case["tokenizer"])),
        dtype="bfloat16", seed=42, tensor_parallel_size=1,
        enable_prefix_caching=False, max_num_seqs=128, max_num_batched_tokens=8192,
        max_model_len=8192, gpu_memory_utilization=.9, generation_config="vllm",
    )
    for offset in range(0, len(pending), 128):
        batch = pending[offset : offset + 128]
        params = [
            SamplingParams(
                temperature=0, top_p=1, top_k=-1,
                max_tokens=row.get("cap", 4096), seed=42, stop_token_ids=stops,
            )
            for row in batch
        ]
        start = time.perf_counter()
        outputs = engine.generate(
            [{"prompt_token_ids": row["prompt_token_ids"]} for row in batch],
            params, use_tqdm=False,
        )
        elapsed = time.perf_counter() - start
        if len(outputs) != len(batch):
            raise RuntimeError("vLLM output count mismatch")
        for row, result in zip(batch, outputs):
            output = result.outputs[0]
            ids = list(output.token_ids)
            cap = row.get("cap", 4096)
            if list(result.prompt_token_ids) != row["prompt_token_ids"]:
                raise RuntimeError("vLLM changed prompt IDs")
            if not (0 < len(ids) <= cap) or output.finish_reason not in ["stop", "length"]:
                raise RuntimeError("Invalid generated rollout")
            if output.finish_reason == "length" and len(ids) != cap:
                raise RuntimeError("Length finish below cap")
            write(folder / "rollouts" / f"{digest(row['id'])}.json", {
                **row, "output_ids": ids, "full_ids": row["prompt_token_ids"] + ids,
                "finish_reason": output.finish_reason, "stop_reason": output.stop_reason,
                "contract": key, "batch_seconds": elapsed,
            })
        print(domain, "generated", offset + len(batch), "/", len(pending), flush=True)
    write(folder / "generation_summary.json", {
        "complete": True, "preflight": preflight, "records": len(prepared),
        "contract": key, "gpu_job_id": os.environ.get("SLURM_JOB_ID"),
    })


def run_capture(domain: str, preflight: bool) -> None:
    case, tokenizer, prepared, _, key, folder = prepare(domain, preflight)
    if not preflight:
        release = read(HERE / f"validation/collection_{domain}_{key}_release.json")
        if not (release.get("passed") and release.get("manual_audit") and release.get("contract") == key):
            raise RuntimeError("Missing or stale reviewed full-collection release")
    args = SimpleNamespace(scope="T1", preflight=preflight)
    capture(args, case, tokenizer, prepared, folder, key)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    parser.add_argument("--stage", required=True, choices=["generate", "capture"])
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Collection requires a recorded Slurm allocation")
    if args.stage == "generate":
        generate(args.domain, args.preflight)
    else:
        run_capture(args.domain, args.preflight)


if __name__ == "__main__":
    main()

