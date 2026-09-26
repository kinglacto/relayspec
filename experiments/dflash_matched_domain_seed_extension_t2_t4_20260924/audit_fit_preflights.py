#!/usr/bin/env python3
"""Validate all four bounded fitting preflights for one transfer pair."""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
SHAPES = {
    "T2": {"maps": [5, 4096, 2560], "folded": [4096, 12800]},
    "T4": {"maps": [5, 2560, 4096], "folded": [2560, 20480]},
}


def read(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True, choices=["T2", "T4"])
    parser.add_argument("--domain", choices=["codealpaca", "chat"])
    args = parser.parse_args()
    pair = args.pair
    report = {"passed": True, "pair": pair, "cases": [], "unresolved_disagreements": []}
    domains = [args.domain] if args.domain else ["codealpaca", "chat"]
    for domain in domains:
        for seed in [20260923, 20260924]:
            run_id = f"{pair}_subsetmatched_{domain}_{seed}_fivew"
            folder = HERE / "preflight" / run_id
            problems = []
            summary = read(folder / "summary.json")
            manifest = read(HERE / "manifests" / f"{pair}_matched_{domain}_{seed}.json")
            interface = torch.load(folder / "interface.pt", map_location="cpu", weights_only=True)
            exported = load_file(str(folder / "export" / "overrides.safetensors"), device="cpu")
            export_meta = read(folder / "export" / "export.json")
            if not (summary.get("complete") and summary.get("preflight") and summary.get("updates") == 2 and summary.get("training_seconds", 0) > 0):
                problems.append("summary")
            history = summary.get("history", [])
            if [row.get("step") for row in history] != [1, 2] or any(not math.isfinite(row.get("loss", math.nan)) for row in history):
                problems.append("history")
            if len(manifest.get("items", [])) != 16_384 or manifest.get("pair") != pair or manifest.get("selection_seed") != seed:
                problems.append("manifest")
            maps = interface["maps"]
            folded = exported["fc.weight"]
            if list(maps.shape) != SHAPES[pair]["maps"] or list(folded.shape) != SHAPES[pair]["folded"]:
                problems.append("shape")
            if not torch.isfinite(maps).all() or not torch.isfinite(folded).all():
                problems.append("nonfinite")
            if export_meta.get("pair") != pair or export_meta.get("kind") != "fivew" or export_meta.get("expansion_contract") != summary.get("contract"):
                problems.append("export metadata")
            case = {
                "domain": domain,
                "selection_seed": seed,
                "run_id": run_id,
                "contract": summary.get("contract"),
                "losses": [row.get("loss") for row in history],
                "training_seconds": summary.get("training_seconds"),
                "maps_shape": list(maps.shape),
                "folded_shape": list(folded.shape),
                "problems": problems,
            }
            report["cases"].append(case)
            if problems:
                report["unresolved_disagreements"].append(case)
    report["passed"] = not report["unresolved_disagreements"]
    suffix = f"_{args.domain}" if args.domain else ""
    output = Path(f"/home/yashas.kotre/spec_decode/{pair.lower()}_seed_extension_fit_preflight{suffix}_audit.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output, report["passed"], flush=True)


if __name__ == "__main__":
    main()
