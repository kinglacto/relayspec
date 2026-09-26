#!/usr/bin/env python3
"""Combine released original and new-union features into eight fit manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T1 = ROOT / "experiments/dflash_matched_domain_20260922"
BASE = ROOT / "experiments/dflash_matched_domain_t2_t4_20260923"
T4_CHAT_SHORT_ID = "b38f49d865f14c2d6fb0aa2864490b3af12f3da576c1e0e845b3c625116d0477"


def read(path: Path):
    return json.loads(path.read_text())


def digest(value: str) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def one_release(folder: Path, pattern: str) -> dict:
    paths = sorted(folder.glob(pattern))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one release for {pattern}; found {len(paths)}")
    release = read(paths[0])
    if not (release.get("passed") and release.get("manual_audit")):
        raise RuntimeError(f"Unreleased feature source: {paths[0]}")
    return release


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True, choices=["T2", "T4"])
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    parser.add_argument("--selection-seed", required=True, type=int, choices=[20260923, 20260924])
    args = parser.parse_args()
    base_release = one_release(BASE / "validation", f"pair_collection_{args.pair}_{args.domain}_*_release.json")
    extension_release = one_release(HERE / "validation", f"collection_{args.pair}_{args.domain}_*_release.json")
    if not extension_release.get("full_collection_released"):
        raise RuntimeError("Seed-extension collection has not passed its full-collection audit")
    base_key, extension_key = base_release["contract"], extension_release["contract"]
    base_folder = BASE / "pair_collection" / args.pair / args.domain / base_key
    extension_folder = HERE / "collection" / args.pair / args.domain / extension_key
    supplement_release = None
    supplement_folder = None
    if args.pair == "T4" and args.domain == "chat":
        supplement_release = one_release(HERE / "validation", "T4_chat_short_*_release.json")
        supplement_folder = HERE / "supplemental/T4/chat" / supplement_release["contract"]
    base_ids = {row["id"] for row in read(T1 / f"data/frozen/{args.domain}_train.json")["rows"]}
    rows = read(T1 / f"data/seeds/{args.selection_seed}/{args.domain}_train.json")["rows"]
    if len(rows) != 16_384 or len({row["id"] for row in rows}) != 16_384:
        raise RuntimeError("Repeat cohort must contain 16,384 unique examples")
    items, reused, added, supplemented, missing = [], 0, 0, 0, []
    for row in rows:
        if row["id"] == T4_CHAT_SHORT_ID and supplement_folder is not None:
            folder = supplement_folder
        else:
            folder = base_folder if row["id"] in base_ids else extension_folder
        reused += int(folder == base_folder)
        added += int(folder == extension_folder)
        supplemented += int(supplement_folder is not None and folder == supplement_folder)
        stem = digest(row["id"])
        target = folder / "features" / f"{stem}_target.pt"
        source = folder / "features" / f"{stem}_source.pt"
        if not (target.is_file() and target.stat().st_size and source.is_file() and source.stat().st_size):
            missing.append(row["id"]); continue
        items.append({"id": row["id"], "target_path": str(target), "source_path": str(source), "fraction": .25, "segment": "prompt_response"})
    if missing:
        raise RuntimeError(f"Missing {len(missing)} paired features; first IDs: {missing[:8]}")
    manifest = {
        "pair": args.pair,
        "cohort": f"matched_{args.domain}_{args.selection_seed}",
        "fraction": .25,
        "subset_seed": f"matched_{args.domain}_{args.selection_seed}",
        "selection_seed": args.selection_seed,
        "items": items,
        "preflight_only": False,
        "collection_contracts": {
            "original": base_key,
            "seed_extension": extension_key,
            **({"one_token_prompt_only_supplement": supplement_release["contract"]} if supplement_release else {}),
        },
        "feature_sources": {
            "reused_original": reused,
            "new_extension": added,
            "one_token_prompt_only_supplement": supplemented,
        },
        "qualification": "Released matched-domain subset; fixed disjoint 128-prompt evaluation cohort.",
    }
    output = HERE / "manifests" / f"{args.pair}_matched_{args.domain}_{args.selection_seed}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(output, reused, added)


if __name__ == "__main__":
    main()
