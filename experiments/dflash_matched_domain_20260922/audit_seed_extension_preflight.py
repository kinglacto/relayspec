#!/usr/bin/env python3
"""Emit a human-reviewable audit packet for the seed-extension preflight."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path: Path):
    return json.loads(path.read_text())


def digest(value: str) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "model_staging/dflash_qwen3_8b/target", local_files_only=True
    )
    audit = {"rows": [], "automated_disagreements": []}
    for domain in ("codealpaca", "chat"):
        folders = list((HERE / "preflight_seed_extension" / domain).glob("*"))
        if len(folders) != 1:
            raise RuntimeError(f"Expected one {domain} preflight folder")
        folder = folders[0]
        contract = read(folder / "contract.json")
        key = digest(contract)
        if folder.name != key:
            raise RuntimeError("Preflight folder does not match its immutable contract")
        summary = read(folder / "capture_summary.json")
        if not (summary.get("complete") and summary.get("contract") == key):
            raise RuntimeError("Capture is incomplete")
        for path in sorted((folder / "rollouts").glob("*.json")):
            row = read(path)
            problems = []
            if row["contract"] != key:
                problems.append("rollout contract mismatch")
            if row["full_ids"] != row["prompt_token_ids"] + row["output_ids"]:
                problems.append("full token sequence mismatch")
            if not (0 < len(row["output_ids"]) <= row["cap"]):
                problems.append("invalid output length")
            features = {}
            for side, width in (("target", 20_480), ("source", 12_800)):
                feature_path = folder / "features" / f"{path.stem}_{side}.pt"
                if row["cap"] == 1:
                    if feature_path.exists():
                        problems.append(f"unexpected {side} feature for one-token boundary")
                    continue
                value = torch.load(feature_path, map_location="cpu", mmap=True, weights_only=True)
                tensor = value["features"]
                if value["fingerprint"] != key or tensor.ndim != 2 or tensor.shape[1] != width:
                    problems.append(f"invalid {side} feature contract/shape")
                if not torch.isfinite(tensor).all():
                    problems.append(f"nonfinite {side} feature")
                features[side] = list(tensor.shape)
            record = {
                "domain": domain,
                "id": row["id"],
                "source_row_id": row["source_row_id"],
                "messages": row["messages"],
                "cap": row["cap"],
                "output_tokens": len(row["output_ids"]),
                "finish_reason": row["finish_reason"],
                "decoded_output": tokenizer.decode(row["output_ids"], skip_special_tokens=True),
                "feature_shapes": features,
                "automated_problems": problems,
            }
            audit["rows"].append(record)
            if problems:
                audit["automated_disagreements"].append(record)
    output = Path("/home/yashas.kotre/spec_decode/seed_extension_preflight_audit_candidates.json")
    output.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()
