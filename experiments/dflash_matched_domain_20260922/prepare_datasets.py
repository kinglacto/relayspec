#!/usr/bin/env python3
"""Prepare source-level matched-domain train/eval manifests.

This program performs no model inference and stores no tokenizer-dependent
selection. `bind_and_validate.py` freezes the final common Qwen/Llama cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Iterable

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SEED = 20260922
TRAIN_COUNT = 16_384
EVAL_COUNT = 128
DEV_COUNT = 128
WARMUP_COUNT = 4

CODE_REVISION = "798c567f69c8f4b12fc191015e59ee34e9afe00d"
CHAT_REVISION = "40b436560ca83a8dba36114c22ab3c66e43f6d5e"
CODE_TRAIN_SHA = "3c272d70281bc2087c90d83daf4c4208c6e66e20becd3e14be4936061e2cb3fc"
CODE_TEST_SHA = "107aa76954fc37887f5a63c54f47f1cab6da57e9b9d3e625492ca55353a6c807"
CHAT_SHA = "f0b7ef2bf54d100acb056646c2993c5f66429ee6d621e2e19105041aa271ef4c"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_prompt(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split())


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(normalize_prompt(text).encode("utf-8")).hexdigest()


def stable_rank(seed: int, source_id: str) -> bytes:
    return hashlib.sha256(f"{seed}:{source_id}".encode()).digest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def load_json(path: Path):
    return json.loads(path.read_text())


def row(source_id: str, prompt: str, reference: str | None, source_split: str) -> dict:
    normalized = normalize_prompt(prompt)
    if not normalized:
        raise ValueError(f"Empty prompt at {source_id}")
    result = {
        "id": hashlib.sha256(f"{source_id}\n{normalized}".encode()).hexdigest(),
        "source_row_id": source_id,
        "source_split": source_split,
        "messages": [{"role": "user", "content": prompt}],
        "normalized_prompt_sha256": hashlib.sha256(normalized.encode()).hexdigest(),
    }
    if reference is not None:
        result["source_reference"] = reference
    return result


def deduplicate(rows: Iterable[dict]) -> tuple[list[dict], list[dict]]:
    unique: dict[str, dict] = {}
    duplicates = []
    for item in rows:
        key = item["normalized_prompt_sha256"]
        if key in unique:
            duplicates.append(
                {"kept": unique[key]["source_row_id"], "removed": item["source_row_id"], "reason": "normalized_exact"}
            )
        else:
            unique[key] = item
    return list(unique.values()), duplicates


def codealpaca_rows(train_path: Path, test_path: Path) -> tuple[list[dict], list[dict], dict]:
    if file_sha256(train_path) != CODE_TRAIN_SHA:
        raise RuntimeError("CodeAlpaca train file does not match the pinned revision")
    if file_sha256(test_path) != CODE_TEST_SHA:
        raise RuntimeError("CodeAlpaca test file does not match the pinned revision")

    splits = {}
    duplicate_report = {}
    for split, path in (("train", train_path), ("test", test_path)):
        prepared = []
        for index, source in enumerate(pq.read_table(path).to_pylist()):
            prompt = source.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                continue
            prepared.append(row(f"codealpaca/{split}/{index}", prompt, source.get("completion"), split))
        splits[split], duplicate_report[split] = deduplicate(prepared)

    train_hashes = {item["normalized_prompt_sha256"] for item in splits["train"]}
    test = [item for item in splits["test"] if item["normalized_prompt_sha256"] not in train_hashes]
    ranked_test = sorted(test, key=lambda item: stable_rank(SEED, item["source_row_id"]))

    # Preserve the historical NanoCoder source-test cohort as confirmation.
    historical_path = ROOT / "experiments/dflash_nanocoder_scale_20260909/setup/eval.json"
    historical = load_json(historical_path)
    historical_ids = [f"codealpaca/test/{item['source_index']}" for item in historical]
    by_id = {item["source_row_id"]: item for item in test}
    if len(historical_ids) != EVAL_COUNT or any(source_id not in by_id for source_id in historical_ids):
        raise RuntimeError("Unable to reconstruct the pinned historical CodeAlpaca evaluation cohort")
    confirmation = [{**by_id[source_id], "source_split": "confirmation"} for source_id in historical_ids]
    used = set(historical_ids)
    remainder = [item for item in ranked_test if item["source_row_id"] not in used]
    warmup = [{**item, "source_split": "warmup"} for item in remainder[:WARMUP_COUNT]]
    development = [
        {**item, "source_split": "development"}
        for item in remainder[WARMUP_COUNT : WARMUP_COUNT + DEV_COUNT]
    ]

    audit = {
        "source_train_records": len(splits["train"]),
        "source_test_records": len(splits["test"]),
        "eligible_test_after_train_exact_exclusion": len(test),
        "normalized_duplicates": duplicate_report,
        "confirmation_selection": "Historical NanoCoder 128 source-test indices; user-only messages",
    }
    return splits["train"], warmup + development + confirmation, audit


def existing_chat_splits() -> tuple[dict[str, list[dict]], set[int]]:
    base = ROOT / "experiments/dflash_phase2_20260913/data/workloads/qwen"
    result = {}
    blocked_indices = set()
    for split in ("warmup", "development", "confirmation"):
        records = load_json(base / f"chat_{split}.json")
        if len(records) != {"warmup": 4, "development": 128, "confirmation": 128}[split]:
            raise RuntimeError(f"Unexpected historical Chat {split} size")
        result[split] = records
        for item in records:
            match = re.fullmatch(r"sharegpt-derived:(\d+)", item["source_row_id"])
            if not match:
                raise RuntimeError(f"Unexpected UltraFeedback source ID: {item['source_row_id']}")
            blocked_indices.add(int(match.group(1)))
    return result, blocked_indices


def ultrafeedback_rows(path: Path) -> tuple[list[dict], list[dict], dict]:
    if file_sha256(path) != CHAT_SHA:
        raise RuntimeError("UltraFeedback file does not match the pinned revision")
    historical, blocked_indices = existing_chat_splits()
    prepared = []
    source_by_index = {}
    malformed = []
    with path.open() as handle:
        for index, line in enumerate(handle):
            source = json.loads(line)
            instruction = source.get("instruction")
            if not isinstance(instruction, str) or not instruction.strip():
                malformed.append({"source_row_id": f"sharegpt-derived:{index}", "reason": "empty instruction"})
                continue
            item = row(f"sharegpt-derived:{index}", instruction, None, "all")
            source_by_index[index] = item
            prepared.append(item)
    if len(source_by_index) != 19_949:
        raise RuntimeError(f"Pinned UltraFeedback source should contain 19,949 usable rows; got {len(source_by_index)}")

    disagreements = []
    heldout = []
    for split in ("warmup", "development", "confirmation"):
        for historical_item in historical[split]:
            index = int(historical_item["source_row_id"].split(":", 1)[1])
            source_item = source_by_index[index]
            historical_prompt = "\n".join(
                message["content"] for message in historical_item["messages"] if message["role"] == "user"
            )
            if normalize_prompt(historical_prompt) != normalize_prompt(source_item["messages"][0]["content"]):
                disagreements.append(
                    {"source_row_id": source_item["source_row_id"], "split": split, "reason": "historical/source text mismatch"}
                )
            heldout.append({**source_item, "source_split": split})
    if disagreements:
        raise RuntimeError(f"UltraFeedback historical binding disagreements: {len(disagreements)}")

    unique, duplicate_report = deduplicate(prepared)
    blocked_hashes = {item["normalized_prompt_sha256"] for item in heldout}
    candidates = [
        item for item in unique
        if int(item["source_row_id"].split(":", 1)[1]) not in blocked_indices
        and item["normalized_prompt_sha256"] not in blocked_hashes
    ]
    audit = {
        "source_records": len(source_by_index),
        "heldout_records": len(heldout),
        "candidate_records_before_token_filter": len(candidates),
        "normalized_duplicates": duplicate_report,
        "malformed": malformed,
        "historical_binding_disagreements": disagreements,
        "confirmation_selection": "Existing Phase 2 UltraFeedback confirmation IDs",
    }
    return candidates, heldout, audit


def split_heldout(rows: list[dict]) -> dict[str, list[dict]]:
    result = {"warmup": [], "development": [], "confirmation": []}
    for item in rows:
        split = item["source_split"]
        result[split].append(item)
    expected = {"warmup": WARMUP_COUNT, "development": DEV_COUNT, "confirmation": EVAL_COUNT}
    if {key: len(value) for key, value in result.items()} != expected:
        raise RuntimeError(f"Heldout split counts do not match contract: { {k: len(v) for k,v in result.items()} }")
    return result


def save_domain(output: Path, domain: str, candidates: list[dict], heldout: list[dict], audit: dict, provenance: dict) -> None:
    heldout_splits = split_heldout(heldout)
    train_hashes = {item["normalized_prompt_sha256"] for item in candidates}
    eval_hashes = {item["normalized_prompt_sha256"] for item in heldout}
    if train_hashes & eval_hashes:
        raise RuntimeError(f"{domain}: normalized train/eval prompt overlap")
    write_json(output / f"{domain}_candidates.json", {
        "schema": "relayspec_matched_source_candidates_v1",
        "domain": domain,
        "provenance": provenance,
        "rows": candidates,
    })
    for split, rows in heldout_splits.items():
        write_json(output / f"{domain}_{split}.json", {
            "schema": "relayspec_matched_source_heldout_v1",
            "domain": domain,
            "split": split,
            "provenance": provenance,
            "rows": rows,
        })
    write_json(output / f"{domain}_source_audit.json", audit)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ultrafeedback", type=Path, required=True)
    parser.add_argument(
        "--code-train",
        type=Path,
        default=ROOT / "experiments/dflash_nanocoder_20260909/dataset/data/train-00000-of-00001.parquet",
    )
    parser.add_argument(
        "--code-test",
        type=Path,
        default=ROOT / "experiments/dflash_nanocoder_20260909/dataset/data/test-00000-of-00001.parquet",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    code_candidates, code_heldout, code_audit = codealpaca_rows(args.code_train, args.code_test)
    chat_candidates, chat_heldout, chat_audit = ultrafeedback_rows(args.ultrafeedback)

    save_domain(args.output, "codealpaca", code_candidates, code_heldout, code_audit, {
        "dataset": "HuggingFaceH4/CodeAlpaca_20K",
        "revision": CODE_REVISION,
        "train_sha256": CODE_TRAIN_SHA,
        "test_sha256": CODE_TEST_SHA,
        "upstream_preprocessing": "Publisher prompt=instruction.strip()+newline+input.strip(); publisher 90/10 split seed42",
    })
    save_domain(args.output, "chat", chat_candidates, chat_heldout, chat_audit, {
        "dataset": "openbmb/UltraFeedback",
        "revision": CHAT_REVISION,
        "file": "sharegpt.jsonl",
        "sha256": CHAT_SHA,
        "field": "instruction",
    })
    write_json(args.output / "source_preparation_receipt.json", {
        "selection_seed": SEED,
        "training_examples_requested": TRAIN_COUNT,
        "prompt_contract": "Verbatim source prompt as a single user turn; family chat template bound later",
        "code_candidates": len(code_candidates),
        "chat_candidates": len(chat_candidates),
        "gpu_jobs_launched": False,
        "training_ready": False,
        "next_gate": "Bind both pinned tokenizers, inspect audit samples, resolve all disagreements, and record manual audit",
    })
    print(f"SOURCE_READY code={len(code_candidates)} chat={len(chat_candidates)} output={args.output}")


if __name__ == "__main__":
    main()
