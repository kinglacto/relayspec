#!/usr/bin/env python3
"""Assemble repeat-seed fits from released original and extension features."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path: Path):
    return json.loads(path.read_text())


def digest(value: str) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def one_release(pattern: str) -> dict:
    paths = sorted((HERE / "validation").glob(pattern))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one released contract for {pattern}; found {len(paths)}")
    release = read(paths[0])
    if not (release.get("passed") and release.get("manual_audit")):
        raise RuntimeError(f"Unreleased feature source: {paths[0]}")
    return release


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    parser.add_argument("--selection-seed", required=True, type=int, choices=[20260923, 20260924])
    args = parser.parse_args()
    base_release = one_release(f"collection_{args.domain}_*_release.json")
    extension_release = one_release(f"seed_extension_{args.domain}_*_release.json")
    base_key, extension_key = base_release["contract"], extension_release["contract"]
    base_folder = HERE / "collection" / args.domain / base_key
    extension_folder = HERE / "seed_extension_collection" / args.domain / extension_key
    base_ids = {
        row["id"] for row in read(HERE / f"data/frozen/{args.domain}_train.json")["rows"]
    }
    rows = read(HERE / f"data/seeds/{args.selection_seed}/{args.domain}_train.json")["rows"]
    if len(rows) != 16_384:
        raise RuntimeError("Repeat cohort must contain 16,384 examples")
    items, reused, added = [], 0, 0
    for row in rows:
        folder = base_folder if row["id"] in base_ids else extension_folder
        reused += int(folder == base_folder)
        added += int(folder == extension_folder)
        stem = digest(row["id"])
        target = folder / "features" / f"{stem}_target.pt"
        source = folder / "features" / f"{stem}_source.pt"
        if not (target.is_file() and target.stat().st_size and source.is_file() and source.stat().st_size):
            raise RuntimeError(f"Missing paired features for {row['id']}")
        items.append({
            "id": row["id"], "target_path": str(target), "source_path": str(source),
            "fraction": 0.25, "segment": "prompt_response",
        })
    manifest = {
        "pair": "T1",
        "cohort": f"matched_{args.domain}_{args.selection_seed}",
        "fraction": 0.25,
        "subset_seed": f"matched_{args.domain}_{args.selection_seed}",
        "selection_seed": args.selection_seed,
        "items": items,
        "preflight_only": False,
        "collection_contracts": {"original": base_key, "seed_extension": extension_key},
        "feature_sources": {"reused_original": reused, "new_extension": added},
        "qualification": "Released same-family fitting cohort; fixed disjoint 128-prompt evaluation cohort.",
    }
    output = HERE / "manifests" / f"T1_matched_{args.domain}_{args.selection_seed}.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(output, reused, added)


if __name__ == "__main__":
    main()
