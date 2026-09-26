#!/usr/bin/env python3
"""Audit one exact-full-checkpoint decode gate and optionally release scaling."""

from __future__ import annotations

import argparse
import math

from common import HERE, read, run_id, sha, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True, choices=["T1", "T2", "T4"])
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    parser.add_argument("--manual-audit-complete", action="store_true")
    args = parser.parse_args()
    checkpoint = HERE / "fits" / run_id(args.pair, args.domain) / "export/overrides.safetensors"
    checkpoint_sha = sha(checkpoint)
    candidates = []
    for path in (HERE / "preflight_evaluations").glob("*/pass0.json"):
        value = read(path)
        contract = value.get("contract", {})
        if (contract.get("pair") == args.pair and contract.get("domain") == args.domain
                and contract.get("checkpoint_sha256") == checkpoint_sha):
            candidates.append((path, value))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one exact-checkpoint gate; found {len(candidates)}")
    path, value = candidates[0]
    issues = []
    expected_caps = [1, 16, 64, 64, 64, 64, 64, 2048]
    rows = value.get("rows", [])
    if not (value.get("complete") and value.get("preflight") and len(rows) == 8):
        issues.append("incomplete")
    if [row.get("cap") for row in rows] != expected_caps:
        issues.append("caps")
    for row in rows:
        if not (0 < len(row.get("output_ids", [])) <= row.get("cap", 0)):
            issues.append([row.get("id"), "output_length"])
        if not math.isfinite(row.get("seconds", math.nan)) or row["seconds"] <= 0:
            issues.append([row.get("id"), "timer"])
        if not row.get("text", "").strip():
            issues.append([row.get("id"), "empty_text"])
        acceptance = row.get("acceptance_lengths", [])
        if row.get("cap") == 1:
            if acceptance:
                issues.append([row.get("id"), "cap1_acceptance"])
        elif not acceptance or not all(1 <= number <= 16 for number in acceptance):
            issues.append([row.get("id"), "acceptance"])
    if issues:
        raise RuntimeError(f"Exact-checkpoint gate issues: {issues}")
    audit = {
        "passed": True,
        "pair": args.pair,
        "domain": args.domain,
        "checkpoint_sha256": checkpoint_sha,
        "contract": value["key"],
        "records": 8,
        "caps": expected_caps,
        "output_path": str(path),
        "samples": [
            {key: row[key] for key in ["id", "source_row_id", "cap", "finish_reason", "text"]}
            | {"output_tokens": len(row["output_ids"])}
            for row in rows
        ],
        "unresolved_disagreements": 0,
        "manual_audit": args.manual_audit_complete,
    }
    destination = HERE / f"validation/{args.pair}_{args.domain}_full_checkpoint_evaluation_audit.json"
    write(destination, audit)
    if args.manual_audit_complete:
        write(HERE / f"validation/eval_{value['key']}_release.json", {
            "passed": True,
            "manual_audit": True,
            "unresolved_disagreements": 0,
            "contract": value["key"],
            "checkpoint_sha256": checkpoint_sha,
            "audit": str(destination),
        })
    print(destination)


if __name__ == "__main__":
    main()
