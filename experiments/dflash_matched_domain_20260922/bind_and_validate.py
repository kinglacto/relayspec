#!/usr/bin/env python3
"""Bind pinned tokenizer contracts and freeze shared matched-domain cohorts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer


DEFAULT_SELECTION_SEED = 20260922
TRAIN_COUNT = 16_384
MAX_PROMPT_TOKENS = 1_024
MAX_HELDOUT_PROMPT_TOKENS = 3_056
LLAMA_DATE = "22 Sep 2026"


def load(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def stable_rank(item: dict, selection_seed: int) -> bytes:
    return hashlib.sha256(f"{selection_seed}:{item['source_row_id']}".encode()).digest()


def token_hash(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenize(tokenizer, messages: list[dict], family: str) -> list[int]:
    kwargs = dict(tokenize=True, add_generation_prompt=True, return_dict=False)
    if family == "qwen":
        kwargs["enable_thinking"] = False
    else:
        kwargs.update(enable_thinking=False, date_string=LLAMA_DATE)
    ids = tokenizer.apply_chat_template(messages, **kwargs)
    if not isinstance(ids, list) or not ids or not all(isinstance(value, int) for value in ids):
        raise RuntimeError(f"{family} tokenizer returned an invalid prompt-ID sequence")
    return ids


def bind_rows(rows: list[dict], qwen, llama, max_prompt_tokens: int) -> tuple[list[dict], list[dict]]:
    bound, rejected = [], []
    for item in rows:
        qwen_ids = tokenize(qwen, item["messages"], "qwen")
        llama_ids = tokenize(llama, item["messages"], "llama")
        lengths = {"qwen": len(qwen_ids), "llama": len(llama_ids)}
        if max(lengths.values()) > max_prompt_tokens:
            rejected.append({"source_row_id": item["source_row_id"], "reason": "over_prompt_limit", "lengths": lengths})
            continue
        bound.append({
            **item,
            "prompt_token_ids_by_family": {"qwen": qwen_ids, "llama": llama_ids},
            "prompt_token_sha256_by_family": {"qwen": token_hash(qwen_ids), "llama": token_hash(llama_ids)},
            "prompt_tokens_by_family": lengths,
        })
    return bound, rejected


def audit_samples(domain: str, train: list[dict], heldout: dict[str, list[dict]]) -> list[dict]:
    samples = []
    for split, rows in [("train", train), *heldout.items()]:
        ordered = sorted(rows, key=lambda item: max(item["prompt_tokens_by_family"].values()))
        indices = sorted(set([0, len(ordered) // 2, len(ordered) - 1]))
        for index in indices:
            item = ordered[index]
            samples.append({
                "domain": domain,
                "split": split,
                "source_row_id": item["source_row_id"],
                "messages": item["messages"],
                "lengths": item["prompt_tokens_by_family"],
                "manual_status": "pending",
            })
    return samples


def verify_disjoint(domain: str, train: list[dict], heldout: dict[str, list[dict]]) -> list[dict]:
    disagreements = []
    eval_rows = [item for rows in heldout.values() for item in rows]
    for field in ("source_row_id", "normalized_prompt_sha256"):
        overlap = {item[field] for item in train} & {item[field] for item in eval_rows}
        if overlap:
            disagreements.append({"domain": domain, "field": field, "overlap_count": len(overlap), "values": sorted(overlap)[:20]})
    for family in ("qwen", "llama"):
        train_hashes = {item["prompt_token_sha256_by_family"][family] for item in train}
        eval_hashes = {item["prompt_token_sha256_by_family"][family] for item in eval_rows}
        overlap = train_hashes & eval_hashes
        if overlap:
            disagreements.append({"domain": domain, "field": f"{family}_token_hash", "overlap_count": len(overlap), "values": sorted(overlap)[:20]})
    return disagreements


def bind(source: Path, output: Path, qwen_path: Path, llama_path: Path,
         selection_seed: int) -> None:
    qwen = AutoTokenizer.from_pretrained(qwen_path, local_files_only=True)
    llama = AutoTokenizer.from_pretrained(llama_path, local_files_only=True)
    all_disagreements, all_samples, summary = [], [], {}

    for domain in ("codealpaca", "chat"):
        candidate_record = load(source / f"{domain}_candidates.json")
        bound_candidates, rejected = bind_rows(
            candidate_record["rows"], qwen, llama, MAX_PROMPT_TOKENS
        )
        if len(bound_candidates) < TRAIN_COUNT:
            raise RuntimeError(f"{domain}: only {len(bound_candidates)} shared eligible prompts; need {TRAIN_COUNT}")
        train = sorted(
            bound_candidates, key=lambda item: stable_rank(item, selection_seed)
        )[:TRAIN_COUNT]
        heldout = {}
        for split in ("warmup", "development", "confirmation"):
            record = load(source / f"{domain}_{split}.json")
            rows, heldout_rejected = bind_rows(
                record["rows"], qwen, llama, MAX_HELDOUT_PROMPT_TOKENS
            )
            if heldout_rejected:
                all_disagreements.extend(
                    {"domain": domain, "split": split, **item} for item in heldout_rejected
                )
            if len(rows) != len(record["rows"]):
                raise RuntimeError(f"{domain}/{split}: heldout prompt failed the shared token limit")
            heldout[split] = rows

        all_disagreements.extend(verify_disjoint(domain, train, heldout))
        all_samples.extend(audit_samples(domain, train, heldout))
        write(output / f"{domain}_train.json", {
            "schema": "relayspec_matched_frozen_v1",
            "domain": domain,
            "split": "train",
            "selection_seed": selection_seed,
            "rows": train,
        })
        for split, rows in heldout.items():
            write(output / f"{domain}_{split}.json", {
                "schema": "relayspec_matched_frozen_v1", "domain": domain, "split": split, "rows": rows
            })
        summary[domain] = {
            "source_candidates": len(candidate_record["rows"]),
            "shared_eligible": len(bound_candidates),
            "selected_train": len(train),
            "over_prompt_limit": len(rejected),
            "heldout": {split: len(rows) for split, rows in heldout.items()},
        }

    write(output / "audit_samples.json", {"samples": all_samples})
    write(output / "disagreements.json", {"disagreements": all_disagreements})
    write(output / "binding_receipt.json", {
        "selection_seed": selection_seed,
        "max_prompt_tokens_both_families": MAX_PROMPT_TOKENS,
        "max_heldout_prompt_tokens_both_families": MAX_HELDOUT_PROMPT_TOKENS,
        "llama_date": LLAMA_DATE,
        "qwen_tokenizer": str(qwen_path),
        "llama_tokenizer": str(llama_path),
        "summary": summary,
        "unresolved_disagreements": len(all_disagreements),
        "manual_audit_complete": False,
        "training_ready": False,
        "gpu_jobs_launched": False,
    })
    print(f"BOUND output={output} unresolved={len(all_disagreements)}")


def record_manual_audit(root: Path, auditor: str, note: str) -> None:
    receipt = load(root / "binding_receipt.json")
    disagreements = load(root / "disagreements.json")["disagreements"]
    if disagreements:
        raise RuntimeError("Cannot release while automated disagreements remain")
    samples = load(root / "audit_samples.json")["samples"]
    if not samples:
        raise RuntimeError("No representative audit samples were created")
    for sample in samples:
        sample["manual_status"] = "passed"
        sample["manual_auditor"] = auditor
    write(root / "audit_samples.json", {"samples": samples, "manual_audit_note": note})
    artifacts = {}
    for path in sorted(root.glob("*.json")):
        if path.name not in {"release_receipt.json"}:
            artifacts[path.name] = file_sha256(path)
    write(root / "release_receipt.json", {
        **receipt,
        "manual_audit_complete": True,
        "auditor": auditor,
        "manual_audit_note": note,
        "audited_sample_count": len(samples),
        "artifact_sha256_before_release_receipt": artifacts,
        "unresolved_disagreements": 0,
        "training_ready": True,
    })
    print(root / "release_receipt.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--qwen-tokenizer", type=Path)
    parser.add_argument("--llama-tokenizer", type=Path)
    parser.add_argument("--selection-seed", type=int, default=DEFAULT_SELECTION_SEED)
    parser.add_argument("--record-manual-audit", type=Path)
    parser.add_argument("--auditor")
    parser.add_argument("--note")
    args = parser.parse_args()
    if args.record_manual_audit:
        if not args.auditor or not args.note:
            parser.error("--record-manual-audit requires --auditor and --note")
        record_manual_audit(args.record_manual_audit, args.auditor, args.note)
        return
    required = (args.source, args.output, args.qwen_tokenizer, args.llama_tokenizer)
    if any(value is None for value in required):
        parser.error("binding requires --source, --output, --qwen-tokenizer, and --llama-tokenizer")
    bind(
        args.source, args.output, args.qwen_tokenizer, args.llama_tokenizer,
        args.selection_seed,
    )


if __name__ == "__main__":
    main()
