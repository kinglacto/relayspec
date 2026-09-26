#!/usr/bin/env python3
"""Build a source-only fit/evaluation archive separate from active collection."""

from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "dflash_matched_domain_t2_t4_fit_eval_20260923.tar.gz"
FILES = [
    "build_fit_manifest.py", "fit_matched.py", "evaluate_matched.py",
    "audit_fit_eval_preflight.py", "release_fit_eval_preflight.py",
    "render_fit_eval_jobs.py", "execution_policy.json", "README.md",
    "launch_receipt.json", "fit_eval_plan.json",
]


def main() -> None:
    with tarfile.open(OUTPUT, "w:gz") as archive:
        for name in FILES:
            path = HERE / name
            archive.add(path, arcname=str(path.relative_to(ROOT)))
        for path in sorted((HERE / "fit_eval_jobs").glob("*.sbatch")):
            archive.add(path, arcname=str(path.relative_to(ROOT)))
        for path in sorted((HERE / "validation").glob("*.json")):
            archive.add(path, arcname=str(path.relative_to(ROOT)))
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    print(OUTPUT, OUTPUT.stat().st_size, digest)


if __name__ == "__main__":
    main()
