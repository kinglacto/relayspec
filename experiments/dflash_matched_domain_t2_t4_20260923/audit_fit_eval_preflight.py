#!/usr/bin/env python3
"""Machine-audit bounded fit/evaluation outputs; never releases full work."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "dflash_matched_domain_20260922"


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def run_id(pair: str, domain: str) -> str:
    return f"{pair}_subsetmatched_{domain}_20260922_fivew"


def audit_fit(pair: str, domain: str) -> dict:
    import torch
    from safetensors import safe_open

    root = HERE / "preflight" / run_id(pair, domain)
    summary = read(root / "summary.json")
    if not (summary.get("complete") and summary.get("preflight")
            and summary.get("updates") == 2 and len(summary.get("history", [])) >= 1):
        raise RuntimeError("Fit preflight summary is incomplete")
    if not all(math.isfinite(row["loss"]) for row in summary["history"]):
        raise RuntimeError("Nonfinite fit-preflight loss")
    config = read(HERE.parent / f"dflash_phase2_20260913/configs/{pair}.json")
    expected = (config["source_width_expected"], 5 * config["target_width_expected"])
    export = root / "export/overrides.safetensors"
    with safe_open(export, framework="pt", device="cpu") as handle:
        if set(handle.keys()) != {"fc.weight"}:
            raise RuntimeError("Unexpected export keys")
        shape = tuple(handle.get_slice("fc.weight").get_shape())
    if shape != expected:
        raise RuntimeError(f"Export shape {shape} != {expected}")
    interface = torch.load(root / "interface.pt", weights_only=True, map_location="cpu")
    maps = interface["maps"]
    expected_maps = (5, config["source_width_expected"], config["target_width_expected"])
    if tuple(maps.shape) != expected_maps or not torch.isfinite(maps).all():
        raise RuntimeError("Invalid learned-map tensor")
    manifest = read(HERE / f"manifests/{pair}_matched_{domain}.json")
    train_ids = {row["id"] for row in manifest["items"]}
    heldout = {row["id"] for row in read(BASE / f"data/frozen/{domain}_confirmation.json")["rows"]}
    if len(train_ids) != 16_384 or train_ids & heldout:
        raise RuntimeError("Training manifest count/disjointness failure")
    return {
        "passed": True, "stage": "fit", "pair": pair, "domain": domain,
        "contract": summary["contract"], "updates": 2,
        "export_shape": list(shape), "map_shape": list(maps.shape),
        "training_records": len(train_ids), "heldout_overlap": 0,
        "manual_audit": False,
    }


def audit_eval(pair: str, domain: str, method: str) -> dict:
    candidates = []
    for path in (HERE / "preflight_evaluations").glob("*/pass0.json"):
        value = read(path)
        contract = value.get("contract", {})
        if (contract.get("pair") == pair and contract.get("domain") == domain
                and contract.get("method") == method):
            candidates.append((path, value))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one evaluation preflight, found {len(candidates)}")
    path, value = candidates[0]
    if not (value.get("complete") and value.get("preflight") and len(value.get("rows", [])) == 8):
        raise RuntimeError("Evaluation preflight is incomplete")
    caps = [row["cap"] for row in value["rows"]]
    if caps != [1, 16, 64, 64, 64, 64, 64, 2048]:
        raise RuntimeError(f"Unexpected preflight caps: {caps}")
    issues = []
    for row in value["rows"]:
        if not row["output_ids"] or len(row["output_ids"]) > row["cap"]:
            issues.append([row["id"], "output_length"])
        if not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
            issues.append([row["id"], "timing"])
        flat = row.get("acceptance_lengths", [])
        # A one-token cap performs no verification/decode transition, so an empty
        # acceptance trace is canonical. For longer AR rows every transition is
        # represented by acceptance length 1; speculative rows must have a
        # nonempty trace bounded by the 15-token draft block plus bonus token.
        if row["cap"] == 1:
            if flat:
                issues.append([row["id"], "unexpected_cap1_acceptance"])
        elif method == "ar":
            if not flat or not all(number == 1 for number in flat):
                issues.append([row["id"], "ar_acceptance"])
        elif not flat or not all(math.isfinite(number) and 1 <= number <= 16 for number in flat):
            issues.append([row["id"], "speculative_acceptance"])
    if issues:
        raise RuntimeError(f"Evaluation preflight issues: {issues}")
    return {
        "passed": True, "stage": "eval", "pair": pair, "domain": domain,
        "method": method,
        "contract": value["key"], "records": 8, "caps": caps,
        "output_path": str(path), "issues": [], "manual_audit": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["fit", "eval"])
    parser.add_argument("--pair", required=True, choices=["T2", "T4"])
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    parser.add_argument("--method", choices=["ar", "native", "mapped"])
    args = parser.parse_args()
    if args.stage == "eval" and not args.method:
        raise RuntimeError("--method is required for an evaluation audit")
    result = audit_fit(args.pair, args.domain) if args.stage == "fit" else audit_eval(args.pair, args.domain, args.method)
    suffix = f"_{args.method}" if args.stage == "eval" else ""
    output = HERE / f"validation/{args.pair}_{args.domain}_{args.stage}{suffix}_machine_audit.json"
    write(output, result)
    print(output)


if __name__ == "__main__":
    main()
