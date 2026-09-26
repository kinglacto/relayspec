#!/usr/bin/env python3
"""Audit all bounded mapped-evaluation preflights for one transfer pair."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "experiments/dflash_matched_domain_20260922"


def read(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True, choices=["T2", "T4"])
    args = parser.parse_args()
    cases = []
    for domain in ["codealpaca", "chat"]:
        heldout = {row["id"] for row in read(BASE / f"data/frozen/{domain}_confirmation.json")["rows"]}
        for seed in [20260923, 20260924]:
            candidates = []
            for path in (HERE / "preflight_evaluations").glob("*/pass0.json"):
                value = read(path); contract = value.get("contract", {})
                if (contract.get("pair") == args.pair and contract.get("domain") == domain
                        and contract.get("method") == "mapped"
                        and contract.get("checkpoint_selection_seed") == seed):
                    candidates.append((path, value))
            if len(candidates) != 1:
                raise RuntimeError(f"Expected one preflight for {args.pair}/{domain}/{seed}; found {len(candidates)}")
            path, value = candidates[0]
            rows = value.get("rows", [])
            problems = []
            if not (value.get("complete") and value.get("preflight") and len(rows) == 8):
                problems.append("incomplete")
            if [row.get("cap") for row in rows] != [1, 16, 64, 64, 64, 64, 64, 2048]:
                problems.append("caps")
            if {row.get("id") for row in rows} - heldout:
                problems.append("nonheldout_row")
            for row in rows:
                if not row.get("output_ids") or len(row["output_ids"]) > row["cap"]:
                    problems.append([row.get("id"), "output_length"])
                if not math.isfinite(row.get("seconds", float("nan"))) or row["seconds"] <= 0:
                    problems.append([row.get("id"), "timing"])
                acceptance = row.get("acceptance_lengths", [])
                if row["cap"] == 1:
                    if acceptance:
                        problems.append([row["id"], "cap1_acceptance"])
                elif not acceptance or not all(math.isfinite(x) and 1 <= x <= 16 for x in acceptance):
                    problems.append([row["id"], "acceptance"])
            manifest = read(HERE / f"manifests/{args.pair}_matched_{domain}_{seed}.json")
            train_ids = {item["id"] for item in manifest["items"]}
            if len(train_ids) != 16_384 or train_ids & heldout:
                problems.append("train_eval_disjointness")
            cases.append({
                "pair": args.pair, "domain": domain, "selection_seed": seed,
                "contract": value["key"], "records": len(rows), "problems": problems,
                "representative_samples": [
                    {"source_row_id": row["source_row_id"], "cap": row["cap"],
                     "output_tokens": len(row["output_ids"]), "text": row["text"]}
                    for row in ([rows[1], rows[-1]] if len(rows) == 8 else [])
                ],
            })
    result = {
        "passed": all(not case["problems"] for case in cases),
        "pair": args.pair, "cases": cases,
        "unresolved_disagreements": [case for case in cases if case["problems"]],
    }
    output = Path(f"/home/yashas.kotre/spec_decode/{args.pair.lower()}_seed_extension_eval_preflight_audit.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
