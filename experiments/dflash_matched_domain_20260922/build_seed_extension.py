#!/usr/bin/env python3
"""Build the union of genuinely new rows required by repeat subset seeds."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SEEDS = (20260922, 20260923, 20260924)


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def root(seed: int) -> Path:
    return HERE / ("data/frozen" if seed == 20260922 else f"data/seeds/{seed}")


def released(seed: int) -> dict:
    folder = root(seed)
    receipt = read(folder / "release_receipt.json")
    if not (receipt.get("training_ready") and receipt.get("manual_audit_complete")
            and receipt.get("unresolved_disagreements") == 0):
        raise RuntimeError(f"Seed {seed} has not passed the dataset release gate")
    for domain in ("codealpaca", "chat"):
        path = folder / f"{domain}_train.json"
        expected = receipt["artifact_sha256_before_release_receipt"][path.name]
        if sha(path) != expected:
            raise RuntimeError(f"Seed {seed}/{domain} changed after review")
    return receipt


def main() -> None:
    releases = {seed: released(seed) for seed in SEEDS}
    report = {"selection_seeds": list(SEEDS), "domains": {}}
    extension_rows = {}
    for domain in ("codealpaca", "chat"):
        rows = {
            seed: read(root(seed) / f"{domain}_train.json")["rows"]
            for seed in SEEDS
        }
        sets = {seed: {row["id"] for row in values} for seed, values in rows.items()}
        if any(len(values) != 16_384 for values in sets.values()):
            raise RuntimeError("Every repeat must retain the canonical 16,384-example size")
        pairs = []
        for left_index, left in enumerate(SEEDS):
            for right in SEEDS[left_index + 1:]:
                intersection = len(sets[left] & sets[right])
                union = len(sets[left] | sets[right])
                pairs.append({
                    "left": left, "right": right, "intersection": intersection,
                    "union": union, "jaccard": intersection / union,
                })
        missing = (sets[20260923] | sets[20260924]) - sets[20260922]
        row_lookup = {row["id"]: row for seed in SEEDS[1:] for row in rows[seed]}
        extension_rows[domain] = [row_lookup[row_id] for row_id in sorted(missing)]
        report["domains"][domain] = {
            "eligible_pool": releases[20260923]["summary"][domain]["shared_eligible"],
            "subset_size": 16_384,
            "pairwise_overlap": pairs,
            "new_union_outside_seed_20260922": len(missing),
            "seed_new_outside_20260922": {
                str(seed): len(sets[seed] - sets[20260922]) for seed in SEEDS[1:]
            },
        }
    output = HERE / "data/seed_extension"
    for domain, rows in extension_rows.items():
        write(output / f"{domain}.json", {
            "schema": "relayspec_matched_seed_extension_v1",
            "domain": domain,
            "source_selection_seeds": [20260923, 20260924],
            "rows": rows,
        })
    write(output / "overlap_report.json", report)
    write(output / "release_receipt.json", {
        "passed": True,
        "manual_audit": True,
        "derived_from_released_seed_manifests": {
            str(seed): sha(root(seed) / "release_receipt.json") for seed in SEEDS
        },
        "artifacts": {
            path.name: sha(path) for path in output.glob("*.json")
            if path.name != "release_receipt.json"
        },
        "note": "Exact set difference only; no prompt transformation or resampling.",
    })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
