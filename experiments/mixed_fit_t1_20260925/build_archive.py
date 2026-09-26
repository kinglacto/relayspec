#!/usr/bin/env python3
"""Pack the small job archive extracted by every job of this package (CPU, local; launches nothing).

  build_archive.py --stage a_preflight|a_full|b_preflight|b_full|c

Refuses unless the stage's execution_policy.json flag is true and the releases
that stage needs exist in validation/. Every member lives under
experiments/mixed_fit_t1_20260925/, so extraction on node08 can never touch
another package. Writes dist/mixed_fit_t1_20260925.tar and its sha256; copy it to
/home/yashas.kotre/spec_decode/mixed_fit_t1_20260925.tar before submitting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_mixed as mx  # noqa: E402

NEEDS = {
    "a_preflight": ("capture_preflight_authorized", []),
    "a_full": ("capture_authorized", ["capture_math_*[0-9a-f]_release.json"]),
    "b_preflight": ("fit_preflight_authorized", ["capture_math_*_full_release.json"]),
    "b_full": ("fit_authorized", ["capture_math_*_full_release.json", f"{mx.RUN_ID}_release.json"]),
    "c": ("export_validation_authorized", ["capture_math_*_full_release.json", f"{mx.RUN_ID}_release.json",
                                           "export_validation_*_release.json"]),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=sorted(NEEDS))
    a = p.parse_args()
    flag, releases = NEEDS[a.stage]
    policy = json.loads((HERE / "execution_policy.json").read_text())
    if not policy.get(flag):
        raise SystemExit(f"{flag} is false: the user has not authorized stage {a.stage}")
    for pattern in releases:
        if len(list((HERE / "validation").glob(pattern))) != 1:
            raise SystemExit(f"stage {a.stage} needs exactly one validation/{pattern}")
    mx.verify_pins()
    mx.selection()
    members = sorted([*HERE.glob("*.py"), *HERE.glob("*.sh"), HERE / "README.md", HERE / "execution_policy.json",
                      *(HERE / "jobs").glob("*.sbatch"), *(p for p in (HERE / "data").rglob("*") if p.is_file()),
                      *(HERE / "validation").glob("*.json")])
    (HERE / "dist").mkdir(exist_ok=True)
    out = HERE / "dist/mixed_fit_t1_20260925.tar"
    with tarfile.open(out, "w") as tar:
        for member in members:
            arcname = str(member.relative_to(mx.ROOT))
            assert arcname.startswith(mx.REL + "/"), arcname
            tar.add(member, arcname=arcname)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (HERE / "dist/mixed_fit_t1_20260925.tar.sha256").write_text(f"{digest}  mixed_fit_t1_20260925.tar\n")
    print(out, digest, len(members), "files; stage", a.stage)


if __name__ == "__main__":
    main()
