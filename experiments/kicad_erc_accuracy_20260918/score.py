"""Aggregate unchanged publisher ERC-v2 scores for a completed three-way run."""
import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--measurements", type=Path, required=True)
p.add_argument("--workers", type=int, required=True)
p.add_argument("--baseline-suite", default="rerun_baselines")
p.add_argument("--mapped-suite", default="rerun_architectures")
p.add_argument("--output", type=Path, required=True)
args = p.parse_args()

spec = importlib.util.spec_from_file_location("publisher_erc", HERE / "upstream" / "erc_validator.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

methods = {"ar": [], "native": [], "maps_full": []}
for worker in range(args.workers):
    baseline = json.loads(
        (args.measurements / f"kicad_bfloat16_full_{args.baseline_suite}_part{worker}.json").read_text()
    )
    mapped = json.loads(
        (args.measurements / f"kicad_bfloat16_full_{args.mapped_suite}_part{worker}.json").read_text()
    )
    assert baseline["complete"] and mapped["complete"]
    assert baseline["cap"] == mapped["cap"] == 8192
    methods["ar"].extend(baseline["methods"]["ar"])
    methods["native"].extend(baseline["methods"]["native"])
    methods["maps_full"].extend(mapped["methods"]["maps_full"])

summary = {}
for name, rows in methods.items():
    assert len(rows) == 128 and len({row["group_id"] for row in rows}) == 128
    scored = []
    for row in rows:
        erc = module.run_erc(row["text"])
        scored.append(
            {
                "group_id": row["group_id"],
                "score": erc.score,
                "valid": erc.is_valid,
                "errors": erc.errors,
                "warnings": erc.warnings,
                "stats": erc.stats,
                "finish_reason": row["finish_reason"],
                "output_tokens": len(row["output_ids"]),
            }
        )
    scores = [item["score"] for item in scored]
    summary[name] = {
        "count": len(scored),
        "mean_erc": sum(scores) / len(scores),
        "erc_over_0_7": sum(score > 0.7 for score in scores),
        "erc_over_0_4": sum(score > 0.4 for score in scores),
        "valid": sum(item["valid"] for item in scored),
        "finish_reasons": dict(Counter(item["finish_reason"] for item in scored)),
        "mean_output_tokens": sum(item["output_tokens"] for item in scored) / len(scored),
        "rows": scored,
    }

args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(
    json.dumps(
        {
            "complete": True,
            "scorer": "publisher ERC v2, unchanged",
            "scorer_source": "AbijahKaj/qwen3-4b-kicad-netlist@ba1878e0777bf02c22bcef1c3e9b79095181d455",
            "generation": "existing held-out KiCad prompts; Transformers BF16 SDPA; greedy non-thinking; cap 8192",
            "summary": summary,
        },
        indent=2,
    )
    + "\n"
)
