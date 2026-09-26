#!/usr/bin/env python3
"""Build an explicit canonical five-map MSE manifest after feature capture."""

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    args = parser.parse_args()

    releases = sorted((HERE / "validation").glob(f"collection_{args.domain}_*_release.json"))
    if len(releases) != 1:
        raise RuntimeError(f"Expected one collection release for {args.domain}; found {len(releases)}")
    release = read(releases[0])
    if not (release.get("passed") and release.get("manual_audit")):
        raise RuntimeError("Collection is not released")
    key = release["contract"]
    collection = HERE / "collection" / args.domain / key
    summary = read(collection / "capture_summary.json")
    if not (summary.get("complete") and summary.get("records") == 16_384
            and summary.get("contract") == key and not summary.get("skipped")):
        raise RuntimeError("Full paired capture is incomplete or inconsistent")

    frozen = read(HERE / f"data/frozen/{args.domain}_train.json")["rows"]
    if len(frozen) != 16_384:
        raise RuntimeError("Frozen fitting cohort changed")
    items = []
    for row in frozen:
        stem = digest(row["id"])
        target = collection / "features" / f"{stem}_target.pt"
        source = collection / "features" / f"{stem}_source.pt"
        if not (target.is_file() and target.stat().st_size > 0
                and source.is_file() and source.stat().st_size > 0):
            raise RuntimeError(f"Missing paired feature record: {row['id']}")
        items.append({
            "id": row["id"],
            "target_path": str(target),
            "source_path": str(source),
            "fraction": 0.25,
            "segment": "prompt_response",
        })
    manifest = {
        "pair": "T1",
        "cohort": f"matched_{args.domain}_20260922",
        "fraction": 0.25,
        "subset_seed": f"matched_{args.domain}_20260922",
        "items": items,
        "preflight_only": False,
        "collection_contract": key,
        "qualification": (
            "Same-dataset-family fitting control; explicit 16,384 paired feature records; "
            "heldout confirmation IDs and normalized/token hashes are disjoint."
        ),
    }
    output = HERE / "manifests" / f"T1_matched_{args.domain}.json"
    output.parent.mkdir(exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(output)
    print(output, len(items))


if __name__ == "__main__":
    main()
