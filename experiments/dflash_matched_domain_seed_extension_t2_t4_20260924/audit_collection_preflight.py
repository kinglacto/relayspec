#!/usr/bin/env python3
"""Machine-audit every materially different extension collection preflight."""

import argparse
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent


def read(path): return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True, choices=["T2", "T4"])
    args = parser.parse_args()
    report = {"passed": True, "cases": [], "unresolved_disagreements": []}
    widths = {"T2": (12_800, 20_480), "T4": (20_480, 12_800)}
    for pair in [args.pair]:
        for domain in ["codealpaca", "chat"]:
            roots = list((HERE / "preflight_collection" / pair / domain).glob("*"))
            if len(roots) != 1:
                raise RuntimeError(f"Expected one {pair}/{domain} preflight root")
            root = roots[0]; generation = read(root / "generation_summary.json"); capture = read(root / "capture_summary.json")
            contract = read(root / "contract.json")
            tokenizer = AutoTokenizer.from_pretrained(contract["case"]["tokenizer"], local_files_only=True)
            problems = []
            if not (generation.get("complete") and generation.get("records") == 6): problems.append("generation summary")
            expected_skip_reason = "Intentional one-token cap boundary check; not a fitting record"
            skipped = capture.get("skipped", [])
            if not (capture.get("complete") and capture.get("records") == 5): problems.append("capture summary")
            if len(skipped) != 1 or skipped[0].get("reason") != expected_skip_reason:
                problems.append(f"unexpected_skips={skipped}")
            rollouts = []
            for rollout_path in sorted((root / "rollouts").glob("*.json")):
                rollout = read(rollout_path)
                output_ids = rollout["output_ids"]
                rollouts.append({
                    "id": rollout["id"],
                    "source_row_id": rollout["source_row_id"],
                    "messages": rollout["messages"],
                    "cap": rollout.get("cap", 4096),
                    "output_tokens": len(output_ids),
                    "finish_reason": rollout["finish_reason"],
                    "decoded_output": tokenizer.decode(output_ids, skip_special_tokens=True),
                })
            if len(rollouts) != 6: problems.append(f"rollouts={len(rollouts)}")
            samples = []
            for target_path in sorted((root / "features").glob("*_target.pt")):
                source_path = target_path.with_name(target_path.name.replace("_target.pt", "_source.pt"))
                target = torch.load(target_path, map_location="cpu", mmap=True, weights_only=True)
                source = torch.load(source_path, map_location="cpu", mmap=True, weights_only=True)
                item_problems = []
                if target["id"] != source["id"]: item_problems.append("id")
                target_positions = target["positions"]
                source_positions = source["positions"]
                if pair == "T2" and target_positions != source_positions:
                    item_problems.append("shared-tokenizer positions")
                for side, positions in [("target", target_positions), ("source", source_positions)]:
                    if len(positions) != target["features"].shape[0] or positions != sorted(set(positions)) or any(position < 0 for position in positions):
                        item_problems.append(f"{side} aligned positions")
                if target["features"].shape[1] != widths[pair][0] or source["features"].shape[1] != widths[pair][1]: item_problems.append("width")
                if target["features"].shape[0] != source["features"].shape[0]: item_problems.append("rows")
                if not torch.isfinite(target["features"]).all() or not torch.isfinite(source["features"]).all(): item_problems.append("nonfinite")
                samples.append({"id": target["id"], "positions": len(target["positions"]), "target_shape": list(target["features"].shape), "source_shape": list(source["features"].shape), "problems": item_problems})
                problems.extend(item_problems)
            if len(samples) != 5: problems.append(f"feature_pairs={len(samples)}")
            case = {"pair": pair, "domain": domain, "contract": root.name, "rollouts": rollouts, "samples": samples, "problems": problems}
            report["cases"].append(case)
            if problems: report["unresolved_disagreements"].append(case)
    report["passed"] = not report["unresolved_disagreements"]
    output = Path(f"/home/yashas.kotre/spec_decode/{args.pair.lower()}_seed_extension_preflight_audit.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output, report["passed"])


if __name__ == "__main__": main()
