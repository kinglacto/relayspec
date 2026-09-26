#!/usr/bin/env python3
"""Audit every collection artifact and export representative decoded records."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
EXPECTED = {"codealpaca": 1622, "chat": 2896}
WIDTHS = {"T2": (12_800, 20_480), "T4": (20_480, 12_800)}


def read(path: Path):
    return json.loads(path.read_text())


def sampled_indices(size: int, count: int = 32) -> list[int]:
    if size <= count:
        return list(range(size))
    return sorted({round(i * (size - 1) / (count - 1)) for i in range(count)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True, choices=["T2", "T4"])
    parser.add_argument("--domain", choices=["codealpaca", "chat"])
    args = parser.parse_args()
    pair = args.pair
    report = {
        "passed": True,
        "pair": pair,
        "machine_checks": "all rollout/feature filenames, fingerprints, IDs, shapes, row alignment and positions; finiteness on 32 deterministic feature pairs/domain",
        "cases": [],
        "unresolved_disagreements": [],
    }
    domains = [args.domain] if args.domain else ["codealpaca", "chat"]
    for domain in domains:
        roots = list((HERE / "collection" / pair / domain).glob("*"))
        if len(roots) != 1:
            raise RuntimeError(f"Expected one {pair}/{domain} collection root, found {roots}")
        root = roots[0]
        contract = read(root / "contract.json")
        generation = read(root / "generation_summary.json")
        capture = read(root / "capture_summary.json")
        tokenizer = AutoTokenizer.from_pretrained(contract["case"]["tokenizer"], local_files_only=True)
        expected = EXPECTED[domain]
        problems = []
        if not (generation.get("complete") and generation.get("records") == expected and generation.get("contract") == root.name):
            problems.append("generation summary")
        if not (capture.get("complete") and capture.get("records") == expected and capture.get("contract") == root.name and not capture.get("skipped")):
            problems.append("capture summary")
        rollout_paths = sorted((root / "rollouts").glob("*.json"))
        target_paths = sorted((root / "features").glob("*_target.pt"))
        source_paths = sorted((root / "features").glob("*_source.pt"))
        if len(rollout_paths) != expected:
            problems.append(f"rollouts={len(rollout_paths)}")
        if len(target_paths) != expected or len(source_paths) != expected:
            problems.append(f"feature_pairs={len(target_paths)}/{len(source_paths)}")
        target_by_stem = {p.name.removesuffix("_target.pt"): p for p in target_paths}
        source_by_stem = {p.name.removesuffix("_source.pt"): p for p in source_paths}
        if target_by_stem.keys() != source_by_stem.keys():
            problems.append("feature filename sets")
        sample_stems = {sorted(target_by_stem)[i] for i in sampled_indices(len(target_by_stem))} if target_by_stem else set()
        feature_samples = []
        for stem in sorted(target_by_stem.keys() & source_by_stem.keys()):
            target = torch.load(target_by_stem[stem], map_location="cpu", mmap=True, weights_only=True)
            source = torch.load(source_by_stem[stem], map_location="cpu", mmap=True, weights_only=True)
            item = []
            if target.get("fingerprint") != root.name or source.get("fingerprint") != root.name:
                item.append("fingerprint")
            if target["id"] != source["id"]:
                item.append("id")
            if list(target["features"].shape)[1] != WIDTHS[pair][0] or list(source["features"].shape)[1] != WIDTHS[pair][1]:
                item.append("width")
            if target["features"].shape[0] != source["features"].shape[0]:
                item.append("rows")
            tp, sp = target["positions"], source["positions"]
            if pair == "T2" and tp != sp:
                item.append("shared-tokenizer positions")
            for side, positions in [("target", tp), ("source", sp)]:
                if len(positions) != target["features"].shape[0] or positions != sorted(set(positions)) or any(x < 0 for x in positions):
                    item.append(f"{side} positions")
            if stem in sample_stems:
                if not torch.isfinite(target["features"]).all() or not torch.isfinite(source["features"]).all():
                    item.append("nonfinite")
                feature_samples.append({"id": target["id"], "target_shape": list(target["features"].shape), "source_shape": list(source["features"].shape), "problems": item})
            problems.extend(item)
        rollout_meta = []
        for path in rollout_paths:
            row = read(path)
            if row.get("contract") != root.name or row.get("full_ids") != row.get("prompt_token_ids", []) + row.get("output_ids", []):
                problems.append(f"rollout contract {path.name}")
            rollout_meta.append((len(row["output_ids"]), path, row))
        rollout_meta.sort(key=lambda item: (item[0], item[1].name))
        decoded_samples = []
        for index in sampled_indices(len(rollout_meta), 12):
            _, path, row = rollout_meta[index]
            decoded_samples.append({
                "id": row["id"],
                "source_row_id": row["source_row_id"],
                "messages": row["messages"],
                "output_tokens": len(row["output_ids"]),
                "finish_reason": row["finish_reason"],
                "decoded_output": tokenizer.decode(row["output_ids"], skip_special_tokens=True),
                "rollout_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        case = {"domain": domain, "contract": root.name, "counts": {"expected": expected, "rollouts": len(rollout_paths), "feature_pairs": len(target_paths)}, "feature_samples": feature_samples, "decoded_samples": decoded_samples, "problems": sorted(set(problems))}
        report["cases"].append(case)
        if problems:
            report["unresolved_disagreements"].append(case)
    report["passed"] = not report["unresolved_disagreements"]
    suffix = f"_{args.domain}" if args.domain else ""
    output = Path(f"/home/yashas.kotre/spec_decode/{pair.lower()}_seed_extension_full_collection{suffix}_audit.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(output, report["passed"], flush=True)


if __name__ == "__main__":
    main()
