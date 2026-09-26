#!/usr/bin/env python3
"""Audit every cached T4 alignment for the canonical prompt/response sampler."""

import argparse
import json
from pathlib import Path

from t4_alignment_cache import descriptor, digest, folder, read_cache


HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    args = parser.parse_args()
    pin = digest(descriptor(args.domain))
    rows = []
    failures = []
    rollout_files = sorted((folder(args.domain) / "rollouts").glob("*.json"))
    if len(rollout_files) != 16_384:
        raise RuntimeError(f"Expected 16,384 rollouts, found {len(rollout_files)}")
    for index, path in enumerate(rollout_files):
        row = json.loads(path.read_text())
        full = row["full_ids"]
        pre = len(row["prompt_token_ids"])
        aligned = read_cache(args.domain, full, pin)
        population = sorted(aligned["blocks"], key=lambda block: block["target_anchor"])
        npre = sum(block["target_anchor"] < pre for block in population)
        diagnostic = {
            "id": row["id"],
            "source_row_id": row["source_row_id"],
            "prompt_tokens": pre,
            "response_tokens": len(row["output_ids"]),
            "aligned_blocks": len(population),
            "aligned_prompt_blocks": npre,
            "aligned_response_blocks": len(population) - npre,
            "finish_reason": row["finish_reason"],
        }
        if not (0 < npre < len(population)):
            failures.append(diagnostic)
        if index % 1024 == 0:
            print(index, "failures", len(failures), flush=True)
        rows.append(diagnostic)
    result = {
        "complete": True,
        "domain": args.domain,
        "pin": pin,
        "records": len(rows),
        "eligible": len(rows) - len(failures),
        "ineligible": len(failures),
        "failures": failures,
    }
    output = HERE / "validation" / f"T4_{args.domain}_alignment_eligibility_audit.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(output)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
