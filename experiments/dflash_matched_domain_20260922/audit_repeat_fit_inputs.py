#!/usr/bin/env python3
"""Inspect representative mixed original/extension feature pairs before full fits."""

from __future__ import annotations

import json
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent


def read(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    output = {"manifests": {}, "automated_disagreements": []}
    for domain in ("codealpaca", "chat"):
        for seed in (20260923, 20260924):
            path = HERE / "manifests" / f"T1_matched_{domain}_{seed}.json"
            manifest = read(path)
            items = manifest["items"]
            indices = sorted({round(i * (len(items) - 1) / 15) for i in range(16)})
            samples = []
            for index in indices:
                item = items[index]
                target = torch.load(item["target_path"], map_location="cpu", mmap=True, weights_only=True)
                source = torch.load(item["source_path"], map_location="cpu", mmap=True, weights_only=True)
                problems = []
                if target["id"] != item["id"] or source["id"] != item["id"]:
                    problems.append("feature ID mismatch")
                if target["positions"] != source["positions"]:
                    problems.append("target/source sampled positions disagree")
                if target["features"].shape[0] != source["features"].shape[0]:
                    problems.append("target/source row count disagrees")
                if target["features"].shape[1] != 20_480 or source["features"].shape[1] != 12_800:
                    problems.append("feature width mismatch")
                if not torch.isfinite(target["features"]).all() or not torch.isfinite(source["features"]).all():
                    problems.append("nonfinite feature")
                sample = {
                    "index": index, "id": item["id"],
                    "source_kind": "extension" if "seed_extension_collection" in item["target_path"] else "original",
                    "positions": len(target["positions"]),
                    "target_shape": list(target["features"].shape),
                    "source_shape": list(source["features"].shape),
                    "target_absmax": float(target["features"].abs().max()),
                    "source_absmax": float(source["features"].abs().max()),
                    "problems": problems,
                }
                samples.append(sample)
                if problems:
                    output["automated_disagreements"].append({"domain": domain, "seed": seed, **sample})
            output["manifests"][f"{domain}_{seed}"] = {
                "items": len(items),
                "feature_sources": manifest["feature_sources"],
                "samples": samples,
            }
    destination = Path("/home/yashas.kotre/spec_decode/repeat_fit_input_audit_candidates.json")
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
