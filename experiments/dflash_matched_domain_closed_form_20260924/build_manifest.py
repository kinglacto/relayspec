#!/usr/bin/env python3
"""Bind released same-domain paired features to an explicit LS manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from common import HERE, ROOT, digest, read, write


T1 = ROOT / "experiments/dflash_matched_domain_20260922"
T24 = ROOT / "experiments/dflash_matched_domain_t2_t4_20260923"


def feature_row(folder: Path, rollout: dict) -> dict | None:
    stem = digest(rollout["id"])
    target = folder / "features" / f"{stem}_target.pt"
    source = folder / "features" / f"{stem}_source.pt"
    if not target.exists() and not source.exists() and rollout.get("cap") == 1:
        return None
    if not (target.is_file() and source.is_file()):
        raise RuntimeError(f"Incomplete paired features for {rollout['id']}")
    left = torch.load(target, weights_only=True, mmap=True, map_location="cpu")
    right = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
    if left["id"] != right["id"] or left["id"] != rollout["id"]:
        raise RuntimeError("Feature/rollout identity mismatch")
    if left["fingerprint"] != right["fingerprint"]:
        raise RuntimeError("Feature fingerprint mismatch")
    if left["positions"] != sorted(set(left["positions"])):
        raise RuntimeError("Target positions are not unique and ordered")
    if right["positions"] != sorted(set(right["positions"])):
        raise RuntimeError("Source positions are not unique and ordered")
    if len(left["features"]) != len(right["features"]):
        raise RuntimeError("Paired feature row counts differ")
    return {
        "id": rollout["id"],
        "target_path": str(target),
        "source_path": str(source),
        "fraction": 0.25,
        "segment": "prompt_response",
        "prompt_length": len(rollout["prompt_token_ids"]),
        "response_length": len(rollout["output_ids"]),
        "preflight_cap": rollout.get("cap"),
    }


def one_root(pattern: Path) -> Path:
    roots = sorted(path for path in pattern.parent.glob(pattern.name) if path.is_dir())
    if len(roots) != 1:
        raise RuntimeError(f"Expected one released collection at {pattern}; found {roots}")
    return roots[0]


def preflight_manifest(pair: str, domain: str) -> dict:
    if pair == "T1":
        folder = one_root(T1 / "preflight_collection" / domain / "*")
        audit_path = T1 / "validation/preflight_audit.json"
    else:
        folder = one_root(T24 / "preflight_pair_collection" / pair / domain / "*")
        audit_path = T24 / f"validation/{pair}_preflight_machine_audit.json"
    audit = read(audit_path)
    if audit.get("unresolved_disagreements", 0) != 0:
        raise RuntimeError("Upstream matched-domain preflight has unresolved discrepancies")
    rollouts = [read(path) for path in sorted((folder / "rollouts").glob("*.json"))]
    items = [feature_row(folder, rollout) for rollout in rollouts]
    items = [row for row in items if row is not None]
    if len(items) < 3:
        raise RuntimeError("Too few valid preflight feature pairs")
    return {
        "pair": pair,
        "domain": domain,
        "cohort": f"matched_{domain}_released_preflight",
        "fraction": 0.25,
        "segment": "prompt_response",
        "items": items,
        "preflight_only": True,
        "upstream_collection": str(folder),
        "upstream_audit": str(audit_path),
    }


def full_manifest(pair: str, domain: str) -> dict:
    if pair == "T1":
        path = T1 / "manifests" / f"T1_matched_{domain}.json"
    else:
        path = T24 / "manifests" / f"{pair}_matched_{domain}.json"
    if not path.is_file():
        raise RuntimeError(f"Missing released full manifest: {path}")
    value = read(path)
    if value.get("pair") != pair or value.get("fraction") != 0.25:
        raise RuntimeError("Full manifest contract mismatch")
    if len(value.get("items", [])) != 16_384:
        raise RuntimeError("Full same-domain cohort must contain exactly 16,384 records")
    missing = []
    for row in value["items"]:
        for field in ["target_path", "source_path"]:
            candidate = Path(row[field])
            if not candidate.is_file():
                missing.append(str(candidate))
                break
        if len(missing) == 8:
            break
    if missing:
        message = "Released full feature tensors are missing"
        if pair == "T1":
            message += "; recapture features from retained rollouts before a full solve"
        raise RuntimeError(message + ": " + json.dumps(missing))
    return {
        **value,
        "domain": domain,
        "preflight_only": False,
        "source_manifest": str(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True, choices=["T1", "T2", "T4"])
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    value = preflight_manifest(args.pair, args.domain) if args.preflight else full_manifest(args.pair, args.domain)
    destination = HERE / "manifests" / (
        f"{args.pair}_{args.domain}_preflight.json" if args.preflight
        else f"{args.pair}_{args.domain}.json"
    )
    write(destination, value)
    print(destination, len(value["items"]))


if __name__ == "__main__":
    main()
