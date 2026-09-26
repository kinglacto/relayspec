#!/usr/bin/env python3
"""Audit every bounded T2/T4 matched-domain preflight output and feature."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPANSION = ROOT / "experiments/paper_expansion_20260919"
sys.path.insert(0, str(EXPANSION))
from common import digest, read, resolve, write  # noqa: E402


def load_sampling():
    path = ROOT / "experiments/dflash_mse25_20260914/sampling.py"
    spec = importlib.util.spec_from_file_location("matched_sampling", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_historical():
    path = ROOT / "experiments/dflash_phase2_20260913/common.py"
    spec = importlib.util.spec_from_file_location("matched_historical", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit_domain(pair: str, domain: str) -> tuple[dict, list[dict]]:
    roots = list((HERE / "preflight_pair_collection" / pair / domain).glob("*"))
    roots = [path for path in roots if path.is_dir()]
    if len(roots) != 1:
        raise RuntimeError(f"Expected one preflight contract for {pair}/{domain}, found {roots}")
    folder = roots[0]
    contract = read(folder / "contract.json")
    key = digest(contract)
    if key != folder.name:
        raise RuntimeError("Contract directory does not match its content")
    summary = read(folder / "capture_summary.json")
    if not summary.get("complete") or summary.get("contract") != key:
        raise RuntimeError("Capture summary is incomplete or stale")

    from transformers import AutoTokenizer

    target_tok = AutoTokenizer.from_pretrained(resolve(contract["case"]["tokenizer"]), local_files_only=True)
    source_tok = AutoTokenizer.from_pretrained(resolve(contract["case"]["source_model"]), local_files_only=True)
    cfg = read(ROOT / f"experiments/dflash_phase2_20260913/configs/{pair}.json")
    target_width = cfg["target_width_expected"] * len(cfg["target_layers"])
    source_width = cfg["source_width_expected"] * len(cfg["source_layers"])
    sampling = load_sampling()
    historical = load_historical()
    if pair == "T4":
        sys.path.insert(0, str(ROOT / "experiments/dflash_phase2_20260913/t4/upstream"))
        from experiments.handoff_transfer.cross.alignment import aligned_blocks

    disagreements = []
    samples = []
    rollout_files = sorted((folder / "rollouts").glob("*.json"))
    if len(rollout_files) != 6:
        disagreements.append({"kind": "rollout_count", "found": len(rollout_files)})
    for rollout_file in rollout_files:
        row = read(rollout_file)
        rid = row["id"]
        issues = []
        if row["contract"] != key:
            issues.append("contract")
        if row["full_ids"] != row["prompt_token_ids"] + row["output_ids"]:
            issues.append("full_ids")
        cap = row["cap"]
        if not (0 < len(row["output_ids"]) <= cap):
            issues.append("output_length")
        if row["finish_reason"] == "length" and len(row["output_ids"]) != cap:
            issues.append("finish_reason")
        text = target_tok.decode(row["output_ids"], skip_special_tokens=True)
        if cap > 1 and not text.strip():
            issues.append("empty_decoded_output")

        target_path = folder / "features" / f"{digest(rid)}_target.pt"
        source_path = folder / "features" / f"{digest(rid)}_source.pt"
        if cap == 1:
            if target_path.exists() or source_path.exists():
                issues.append("one_token_boundary_was_not_skipped")
        else:
            if not target_path.exists() or not source_path.exists():
                issues.append("missing_feature")
            else:
                target = torch.load(target_path, weights_only=True, mmap=True, map_location="cpu")
                source = torch.load(source_path, weights_only=True, mmap=True, map_location="cpu")
                if target["fingerprint"] != key or source["fingerprint"] != key:
                    issues.append("feature_fingerprint")
                if target["features"].ndim != 2 or target["features"].shape[1] != target_width:
                    issues.append("target_shape")
                if source["features"].ndim != 2 or source["features"].shape[1] != source_width:
                    issues.append("source_shape")
                if not torch.isfinite(target["features"]).all() or not torch.isfinite(source["features"]).all():
                    issues.append("nonfinite_feature")
                if len(target["positions"]) != len(source["positions"]):
                    issues.append("position_count")
                full = row["full_ids"]
                pre = len(row["prompt_token_ids"])
                if pair == "T2":
                    positions = sampling.select_positions(historical.digest(full), pre, len(full), "prompt_response")
                    if target["positions"] != positions or source["positions"] != positions:
                        issues.append("T2_sampling")
                else:
                    aligned = aligned_blocks(full, 1, source_tok, target_tok, candidate_positions=range(1, len(full) - 1))
                    population = sorted(aligned["blocks"], key=lambda block: block["target_anchor"])
                    npre = sum(block["target_anchor"] < pre for block in population)
                    indices = sampling.select_positions(historical.digest(full), npre, len(population), "prompt_response")
                    selected = [population[index] for index in indices]
                    expected_target = [block["target_anchor"] for block in selected]
                    expected_source = [block["source_anchor"] for block in selected]
                    if target["positions"] != expected_target or source["positions"] != expected_source:
                        issues.append("T4_alignment_or_sampling")
        sample = {
            "pair": pair,
            "domain": domain,
            "id": rid,
            "source_row_id": row["source_row_id"],
            "cap": cap,
            "output_tokens": len(row["output_ids"]),
            "finish_reason": row["finish_reason"],
            "prompt": row["messages"][0]["content"],
            "decoded_output": text,
            "issues": issues,
        }
        samples.append(sample)
        disagreements.extend({"id": rid, "domain": domain, "kind": issue} for issue in issues)
    return {"domain": domain, "contract": key, "folder": str(folder), "samples": samples}, disagreements


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True, choices=["T2", "T4"])
    args = parser.parse_args()
    domains = []
    disagreements = []
    for domain in ["codealpaca", "chat"]:
        report, found = audit_domain(args.pair, domain)
        domains.append(report)
        disagreements.extend(found)
    result = {
        "pair": args.pair,
        "passed": not disagreements,
        "manual_audit_complete": False,
        "sample_count": sum(len(domain["samples"]) for domain in domains),
        "domains": domains,
        "disagreements": disagreements,
    }
    write(HERE / f"validation/{args.pair}_preflight_machine_audit.json", result)
    if disagreements:
        raise RuntimeError(json.dumps(disagreements, indent=2))
    print("PASS", args.pair, result["sample_count"], "preflight records")


if __name__ == "__main__":
    main()

