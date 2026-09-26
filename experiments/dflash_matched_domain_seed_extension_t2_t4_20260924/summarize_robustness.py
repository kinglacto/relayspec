#!/usr/bin/env python3
"""Validate and summarize T2/T4 matched-domain timing repetitions.

The output schema matches the T1 ``robustness_summary.json`` contract.  The
only added checkpoint field is ``pair``, which is required because this study
contains both T2 and T4.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent


def metric(record: dict) -> dict:
    rows = record["rows"]
    tokens = sum(len(row["output_ids"]) for row in rows)
    seconds = sum(row["seconds"] for row in rows)
    lengths = [value for row in rows for value in row["acceptance_lengths"]]
    request_tps = [len(row["output_ids"]) / row["seconds"] for row in rows]
    return {
        "requests": len(rows),
        "tokens": tokens,
        "seconds": seconds,
        "mean_request_tps": statistics.mean(request_tps),
        "pooled_tps": tokens / seconds,
        "acceptance_length": sum(lengths) / len(lengths),
        "verification_steps": len(lengths),
    }


def build(evaluation_roots: list[Path]) -> dict:
    grouped: dict[tuple[str, str, int], dict[int, dict]] = defaultdict(dict)
    for root in evaluation_roots:
        for path in root.glob("*/pass*.json"):
            value = json.loads(path.read_text())
            contract = value["contract"]
            if not value.get("complete") or contract.get("method") != "mapped":
                continue
            key = (
                contract["pair"],
                contract["domain"],
                int(contract.get("checkpoint_selection_seed") or 20260922),
            )
            timing_pass = int(value["timing_pass"])
            if timing_pass in grouped[key]:
                raise RuntimeError(f"Duplicate pass {key}/{timing_pass}: {path}")
            if len(value["rows"]) != 128:
                raise RuntimeError(f"Incomplete cohort at {path}")
            grouped[key][timing_pass] = value

    disagreements = []
    for pair, domain in sorted({(p, d) for p, d, _ in grouped}):
        candidates = [
            value
            for (p, d, _), passes in grouped.items()
            if (p, d) == (pair, domain)
            for timing_pass, value in passes.items()
            if timing_pass == 0
        ]
        if not candidates:
            continue
        reference = {
            row["source_row_id"]: row["output_ids"] for row in candidates[0]["rows"]
        }
        for (p, d, seed), passes in grouped.items():
            if (p, d) != (pair, domain):
                continue
            for timing_pass, value in passes.items():
                for row in value["rows"]:
                    if reference.get(row["source_row_id"]) != row["output_ids"]:
                        disagreements.append(
                            {
                                "pair": pair,
                                "domain": domain,
                                "checkpoint_seed": seed,
                                "timing_pass": timing_pass,
                                "source_row_id": row["source_row_id"],
                            }
                        )

    summary = {"checkpoints": [], "automated_output_disagreements": disagreements}
    for (pair, domain, seed), passes in sorted(grouped.items()):
        metrics = {str(index): metric(value) for index, value in sorted(passes.items())}
        row = {
            "pair": pair,
            "domain": domain,
            "checkpoint_seed": seed,
            "passes": metrics,
        }
        if set(passes) == {0, 1, 2}:
            mean_request_tps = [metrics[str(index)]["mean_request_tps"] for index in range(3)]
            pooled_tps = [metrics[str(index)]["pooled_tps"] for index in range(3)]
            acceptance = [metrics[str(index)]["acceptance_length"] for index in range(3)]
            row.update(
                complete=True,
                mean_request_tps_mean=statistics.mean(mean_request_tps),
                mean_request_tps_sample_std=statistics.stdev(mean_request_tps),
                pooled_tps_mean=statistics.mean(pooled_tps),
                pooled_tps_sample_std=statistics.stdev(pooled_tps),
                acceptance_mean=statistics.mean(acceptance),
            )
        else:
            row["complete"] = False
        summary["checkpoints"].append(row)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-root", action="append", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results/robustness_summary.json")
    args = parser.parse_args()
    roots = args.evaluation_root or [HERE / "evaluations"]
    summary = build(roots)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
