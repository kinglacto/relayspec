#!/usr/bin/env python3
"""Download the two pinned prompt sources; never starts a GPU job."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path


SOURCES = {
    "ultrafeedback/sharegpt.jsonl": {
        "url": "https://huggingface.co/datasets/openbmb/UltraFeedback/resolve/40b436560ca83a8dba36114c22ab3c66e43f6d5e/sharegpt.jsonl",
        "sha256": "f0b7ef2bf54d100acb056646c2993c5f66429ee6d621e2e19105041aa271ef4c",
    },
    "codealpaca/train.parquet": {
        "url": "https://huggingface.co/datasets/HuggingFaceH4/CodeAlpaca_20K/resolve/798c567f69c8f4b12fc191015e59ee34e9afe00d/data/train-00000-of-00001.parquet",
        "sha256": "3c272d70281bc2087c90d83daf4c4208c6e66e20becd3e14be4936061e2cb3fc",
    },
    "codealpaca/test.parquet": {
        "url": "https://huggingface.co/datasets/HuggingFaceH4/CodeAlpaca_20K/resolve/798c567f69c8f4b12fc191015e59ee34e9afe00d/data/test-00000-of-00001.parquet",
        "sha256": "107aa76954fc37887f5a63c54f47f1cab6da57e9b9d3e625492ca55353a6c807",
    },
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "RelaySpec-dataset-preparation/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        while True:
            chunk = response.read(8 << 20)
            if not chunk:
                break
            output.write(chunk)
    temporary.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    receipt = {"sources": []}
    for relative, spec in SOURCES.items():
        path = args.output_root / relative
        if not path.exists():
            if args.verify_only:
                raise FileNotFoundError(path)
            download(spec["url"], path)
        observed = file_sha256(path)
        if observed != spec["sha256"]:
            raise RuntimeError(f"SHA256 mismatch for {path}: {observed}")
        receipt["sources"].append(
            {"path": str(path), "url": spec["url"], "sha256": observed, "bytes": path.stat().st_size}
        )
    receipt_path = args.output_root / "download_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt_path)


if __name__ == "__main__":
    main()

