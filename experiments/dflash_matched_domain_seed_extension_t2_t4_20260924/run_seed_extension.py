#!/usr/bin/env python3
"""Collect target-specific features for rows newly introduced by seeds 23/24."""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T1 = ROOT / "experiments/dflash_matched_domain_20260922"
SOURCE = ROOT / "experiments/dflash_matched_domain_t2_t4_20260923"
EXPANSION = ROOT / "experiments/paper_expansion_20260919"
sys.path.insert(0, str(EXPANSION))
from common import digest, read, resolve, sha, write  # noqa: E402
from collect_missing import capture  # noqa: E402
from evaluate import resolve_case  # noqa: E402

LLAMA_DATE = "22 Sep 2026"
PREFLIGHT_CAPS = [1, 16, 64, 256, 1024, 4096]


def policy(name: str) -> None:
    value = read(HERE / "execution_policy.json")
    if not value.get(name, False):
        raise RuntimeError(f"{name} is false")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("A recorded Slurm allocation is required")


def released_rows(domain: str) -> list[dict]:
    folder = T1 / "data/seed_extension"
    receipt = read(folder / "release_receipt.json")
    path = folder / f"{domain}.json"
    if not (receipt.get("passed") and receipt.get("manual_audit")):
        raise RuntimeError("Seed-extension prompt union is not released")
    if sha(path) != receipt["artifacts"][path.name]:
        raise RuntimeError("Seed-extension prompt union changed after release")
    rows = read(path)["rows"]
    expected = {"codealpaca": 1622, "chat": 2896}[domain]
    if len(rows) != expected or len({row["id"] for row in rows}) != expected:
        raise RuntimeError(f"Expected {expected} unique {domain} extension rows")
    return rows


def chat_ids(tokenizer, messages: list[dict], pair: str) -> list[int]:
    kwargs = dict(tokenize=True, return_dict=False, add_generation_prompt=True)
    if pair == "T4":
        kwargs["date_string"] = LLAMA_DATE
    else:
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **kwargs)


def artifact_paths(case: dict, pair: str) -> list[Path]:
    paths = [
        resolve(case["target"]) / "config.json",
        resolve(case["tokenizer"]) / "tokenizer_config.json",
        resolve(case["draft"]) / "config.json",
        ROOT / f"experiments/dflash_phase2_20260913/configs/{pair}.json",
        ROOT / "experiments/dflash_transformers_20260912/upstream/dflash/model.py",
        ROOT / "experiments/dflash_mse25_20260914/sampling.py",
        EXPANSION / "collect_missing.py",
        SOURCE / "run_pair_collection.py",
        HERE / "run_seed_extension.py",
    ]
    if pair == "T4":
        paths.append(ROOT / "experiments/dflash_phase2_20260913/t4/upstream/experiments/handoff_transfer/cross/alignment.py")
    for role in ["target", "source_model"]:
        directory = resolve(case[role])
        paths.extend(sorted(directory.glob("*.safetensors")))
        for name in ["config.json", "model.safetensors.index.json"]:
            path = directory / name
            if path.is_file():
                paths.append(path)
    for name in ["tokenizer.json", "vocab.json", "merges.txt", "special_tokens_map.json"]:
        path = resolve(case["tokenizer"]) / name
        if path.is_file():
            paths.append(path)
    return list(dict.fromkeys(paths))


def build_contract(pair: str, domain: str, case: dict, prepared: list[dict]) -> dict:
    return {
        "scope": f"{pair}_matched_seed_extension_{domain}",
        "pair": pair,
        "domain": domain,
        "case": case,
        "dataset_release_sha256": sha(T1 / "data/seed_extension/release_receipt.json"),
        "train_manifest_sha256": sha(T1 / f"data/seed_extension/{domain}.json"),
        "artifacts": {str(path): sha(path) for path in artifact_paths(case, pair)},
        "selected_ids_sha256": digest([row["id"] for row in prepared]),
        "selected_count": len(prepared),
        "response_cap": 4096,
        "seed": 42,
        "llama_template_date": LLAMA_DATE if pair == "T4" else None,
        "code_sha256": sha(__file__),
        "versions": {name: importlib.metadata.version(name) for name in ["torch", "transformers", "vllm", "peft"]},
        "generator": "vLLM greedy BF16; TP1; 128 sequences; 8192 batch tokens; prefix cache disabled",
        "capture_backend": "Transformers BF16 SDPA; paired target/source teacher-forced passes",
        "position_sampling": "25% prompt and response positions; aligned shared-text endpoints for T4",
    }


def prepare(pair: str, domain: str, preflight: bool):
    case = resolve_case(SimpleNamespace(pair=pair, size="4b", domain=None, task="chat", method="mapped"))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(resolve(case["tokenizer"]), local_files_only=True)
    family = "llama" if pair == "T4" else "qwen"
    prepared = []
    for row in released_rows(domain):
        stored = row["prompt_token_ids_by_family"][family]
        if chat_ids(tokenizer, row["messages"], pair) != stored:
            raise RuntimeError(f"Runtime tokenizer disagrees for {row['source_row_id']}")
        if len(stored) > 1024 or len(stored) + 4096 > 8192:
            raise RuntimeError("Prompt violates collection context contract")
        prepared.append({"id": row["id"], "source_row_id": row["source_row_id"], "messages": row["messages"], "prompt_token_ids": stored})
    contract = build_contract(pair, domain, case, prepared)
    key = digest(contract)
    folder = HERE / ("preflight_collection" if preflight else "collection") / pair / domain / key
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "contract.json", contract)
    if preflight:
        ranked = sorted(prepared, key=lambda row: len(row["prompt_token_ids"]))
        indices = [round(i * (len(ranked) - 1) / (len(PREFLIGHT_CAPS) - 1)) for i in range(len(PREFLIGHT_CAPS))]
        prepared = [dict(ranked[index], cap=cap) for index, cap in zip(indices, PREFLIGHT_CAPS)]
    return case, tokenizer, prepared, key, folder


def generate(pair: str, domain: str, preflight: bool) -> None:
    policy("preflight_collection_authorized" if preflight else "full_collection_authorized")
    case, _, prepared, key, folder = prepare(pair, domain, preflight)
    if not preflight:
        release = read(HERE / f"validation/collection_{pair}_{domain}_{key}_release.json")
        if not (release.get("passed") and release.get("manual_audit") and release.get("contract") == key):
            raise RuntimeError("Missing full-collection release")
    for variable, leaf in [("VLLM_CACHE_ROOT", "vllm"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton")]:
        os.environ[variable] = str(HERE / "runtime_cache" / pair / domain / leaf)
    pending = []
    for row in prepared:
        path = folder / "rollouts" / f"{digest(row['id'])}.json"
        if path.exists():
            saved = read(path)
            if saved["contract"] != key or saved["prompt_token_ids"] != row["prompt_token_ids"]:
                raise RuntimeError("Stale rollout")
        else:
            pending.append(row)
    if not pending:
        print("GENERATION_ALREADY_COMPLETE", pair, domain)
        return
    from transformers import GenerationConfig
    from vllm import LLM, SamplingParams
    config = GenerationConfig.from_pretrained(resolve(case["target"]), local_files_only=True)
    stops = config.eos_token_id if isinstance(config.eos_token_id, list) else [config.eos_token_id]
    engine = LLM(model=str(resolve(case["target"])), tokenizer=str(resolve(case["tokenizer"])), dtype="bfloat16", seed=42, tensor_parallel_size=1, enable_prefix_caching=False, max_num_seqs=128, max_num_batched_tokens=8192, max_model_len=8192, gpu_memory_utilization=.9, generation_config="vllm")
    for offset in range(0, len(pending), 128):
        batch = pending[offset:offset + 128]
        params = [SamplingParams(temperature=0, top_p=1, top_k=-1, max_tokens=row.get("cap", 4096), seed=42, stop_token_ids=stops) for row in batch]
        started = time.perf_counter()
        outputs = engine.generate([{"prompt_token_ids": row["prompt_token_ids"]} for row in batch], params, use_tqdm=False)
        elapsed = time.perf_counter() - started
        if len(outputs) != len(batch):
            raise RuntimeError("vLLM output count mismatch")
        for row, result in zip(batch, outputs):
            output = result.outputs[0]; ids = list(output.token_ids); cap = row.get("cap", 4096)
            if list(result.prompt_token_ids) != row["prompt_token_ids"] or not (0 < len(ids) <= cap):
                raise RuntimeError("Invalid generated rollout")
            if output.finish_reason not in ["stop", "length"] or (output.finish_reason == "length" and len(ids) != cap):
                raise RuntimeError("Invalid finish contract")
            write(folder / "rollouts" / f"{digest(row['id'])}.json", {**row, "output_ids": ids, "full_ids": row["prompt_token_ids"] + ids, "finish_reason": output.finish_reason, "stop_reason": output.stop_reason, "contract": key, "batch_seconds": elapsed})
        print(pair, domain, "generated", offset + len(batch), "/", len(pending), flush=True)
    write(folder / "generation_summary.json", {"complete": True, "preflight": preflight, "records": len(prepared), "contract": key, "gpu_job_id": os.environ["SLURM_JOB_ID"]})


def run_capture(pair: str, domain: str, preflight: bool) -> None:
    policy("preflight_collection_authorized" if preflight else "full_collection_authorized")
    case, tokenizer, prepared, key, folder = prepare(pair, domain, preflight)
    if not preflight:
        release = read(HERE / f"validation/collection_{pair}_{domain}_{key}_release.json")
        if not (release.get("passed") and release.get("manual_audit") and release.get("contract") == key):
            raise RuntimeError("Missing full-collection release")
    capture(SimpleNamespace(scope=pair, preflight=preflight), case, tokenizer, prepared, folder, key)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True, choices=["T2", "T4"])
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    parser.add_argument("--stage", required=True, choices=["generate", "capture"])
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    (generate if args.stage == "generate" else run_capture)(args.pair, args.domain, args.preflight)


if __name__ == "__main__":
    main()
