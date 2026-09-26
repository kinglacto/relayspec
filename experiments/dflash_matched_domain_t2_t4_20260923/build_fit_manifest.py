#!/usr/bin/env python3
"""Bind a completed T2/T4 matched-domain capture to the canonical MSE fitter."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "dflash_matched_domain_20260922"


def read(path: Path):
    return json.loads(path.read_text())


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True, choices=["T2", "T4"])
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    args = parser.parse_args()

    releases = sorted((HERE / "validation").glob(f"pair_collection_{args.pair}_{args.domain}_*_release.json"))
    if len(releases) != 1:
        raise RuntimeError(f"Expected one collection release, found {len(releases)}")
    release = read(releases[0])
    if not (release.get("passed") and release.get("manual_audit")):
        raise RuntimeError("Collection preflight was not manually released")
    key = release["contract"]
    collection = HERE / "pair_collection" / args.pair / args.domain / key
    generation = read(collection / "generation_summary.json")
    capture = read(collection / "capture_summary.json")
    expected_capture_records = 16_383 if (args.pair, args.domain) == ("T4", "chat") else 16_384
    for summary, name, expected in [
        (generation, "generation", 16_384),
        (capture, "capture", expected_capture_records),
    ]:
        if not (summary.get("complete") and summary.get("records") == expected
                and summary.get("contract") == key):
            raise RuntimeError(f"Incomplete or stale {name} summary")
    repair = None
    if (args.pair, args.domain) == ("T4", "chat"):
        repair = read(HERE / "validation/T4_chat_repair_release.json")
        if not (repair.get("passed") and repair.get("manual_audit")
                and repair.get("unresolved_disagreements") == 0
                and capture.get("skipped")
                and [row["id"] for row in capture["skipped"]] == repair["quarantined_ids"]):
            raise RuntimeError("T4 Chat quarantine and replacement are not released")
    elif capture.get("skipped"):
        raise RuntimeError(f"Capture skipped records: {capture['skipped'][:8]}")

    frozen_path = BASE / f"data/frozen/{args.domain}_train.json"
    rows = read(frozen_path)["rows"]
    if len(rows) != 16_384 or len({row["id"] for row in rows}) != 16_384:
        raise RuntimeError("Frozen fitting cohort changed")
    items = []
    for row in rows:
        if repair and row["id"] in set(repair["quarantined_ids"]):
            continue
        stem = digest(row["id"])
        target = collection / "features" / f"{stem}_target.pt"
        source = collection / "features" / f"{stem}_source.pt"
        if not (target.is_file() and target.stat().st_size > 0
                and source.is_file() and source.stat().st_size > 0):
            raise RuntimeError(f"Missing feature pair for {row['id']}")
        items.append({
            "id": row["id"], "target_path": str(target),
            "source_path": str(source), "fraction": 0.25,
            "segment": "prompt_response",
        })
    if repair:
        repair_folder = HERE / "repairs/T4/chat" / repair["contract"]
        replacement_id = repair["replacement_ids"][0]
        stem = digest(replacement_id)
        target = repair_folder / "features" / f"{stem}_target.pt"
        source = repair_folder / "features" / f"{stem}_source.pt"
        if not (target.is_file() and target.stat().st_size > 0
                and source.is_file() and source.stat().st_size > 0):
            raise RuntimeError("Missing released T4 Chat replacement feature pair")
        items.append({
            "id": replacement_id, "target_path": str(target),
            "source_path": str(source), "fraction": 0.25,
            "segment": "prompt_response",
        })
    if len(items) != 16_384 or len({row["id"] for row in items}) != 16_384:
        raise RuntimeError("Final fitting cohort is not 16,384 unique records")
    manifest = {
        "pair": args.pair,
        "cohort": f"matched_{args.domain}_20260922",
        "fraction": 0.25,
        "subset_seed": f"matched_{args.domain}_20260922",
        "items": items,
        "preflight_only": False,
        "collection_contract": key,
        "qualification": (
            "Same-domain 16,384-example control using the released T1 cohort; "
            "fixed heldout confirmation IDs are disjoint from fitting IDs. "
            + ("For T4 Chat only, one two-token rollout with no aligned response endpoint "
               "is replaced by the first pinned, released, nonoverlapping reserve row."
               if repair else "")
        ),
    }
    output = HERE / "manifests" / f"{args.pair}_matched_{args.domain}.json"
    output.parent.mkdir(exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(output)
    print(output, len(items))


if __name__ == "__main__":
    main()
