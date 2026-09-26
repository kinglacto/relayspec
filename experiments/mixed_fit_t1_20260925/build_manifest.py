#!/usr/bin/env python3
"""Assemble the explicit 16,384-record mixed-domain T1 fit manifest (CPU; runs inside fit jobs).

Same manifest format as dflash_matched_domain_20260922/build_fit_manifest.py and
build_repeat_fit_manifests.py (items = {id, target_path, source_path,
fraction .25, segment prompt_response}); the trainer consumes all three domains
in one manifest. Feature sources:

  math        this package: collection/math/<key>/features  (requires the full-capture release)
  codealpaca  dflash_matched_domain_20260922/collection/codealpaca/ea3d84ed.../features (released)
  chat        dflash_matched_domain_20260922/collection/chat/ba89d45b.../features       (released)

Items are ordered by the selection rank sha256("20260925-mixed:<domain>:<id>");
the trainer then applies its own seed-42 epoch shuffles.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_mixed as mx  # noqa: E402


def one(folder: Path, pattern: str) -> dict:
    paths = sorted(folder.glob(pattern))
    if len(paths) != 1:
        raise RuntimeError(f"Expected exactly one {pattern} in {folder}; found {len(paths)}")
    value = mx.read(paths[0])
    if not (value.get("passed") and value.get("manual_audit")):
        raise RuntimeError(f"Unreleased feature source {paths[0]}")
    return value


def main() -> None:
    mx.verify_pins()
    chosen = mx.selection()
    math_release = one(HERE / "validation", "capture_math_*_full_release.json")
    contracts = {"math": math_release["contract"], **mx.MATCHED_CONTRACTS}
    folders = {"math": HERE / "collection/math" / contracts["math"]}
    for domain in ("codealpaca", "chat"):
        release = one(mx.MATCHED / "validation", f"collection_{domain}_*_release.json")
        if release["contract"] != contracts[domain]:
            raise RuntimeError(f"{domain}: released collection differs from the pinned contract")
        folders[domain] = mx.MATCHED / "collection" / domain / contracts[domain]
    for domain, folder in folders.items():
        summary = mx.read(folder / "capture_summary.json")
        expected = mx.COUNTS["math"] if domain == "math" else 16_384
        if not (summary.get("complete") and summary.get("contract") == contracts[domain]
                and summary.get("records") == expected and not summary.get("skipped")):
            raise RuntimeError(f"{domain}: paired capture incomplete or inconsistent: {summary}")

    items, composition, missing = [], {}, []
    ranked = sorted(((row["rank"], domain, row) for domain in mx.DOMAINS
                     for row in chosen["domains"][domain]["rows"]), key=lambda x: (x[0], x[1]))
    for _, domain, row in ranked:
        s = mx.stem(row["id"])
        if s != row["feature_stem"]:
            raise RuntimeError("Feature stem rule changed")
        target = folders[domain] / "features" / f"{s}_target.pt"
        source = folders[domain] / "features" / f"{s}_source.pt"
        if not (target.is_file() and target.stat().st_size and source.is_file() and source.stat().st_size):
            missing.append((domain, row["id"]))
            continue
        items.append({"id": row["id"], "target_path": str(target), "source_path": str(source),
                      "fraction": 0.25, "segment": "prompt_response"})
        composition[domain] = composition.get(domain, 0) + 1
    if missing:
        raise RuntimeError(f"Missing {len(missing)} paired feature records; first: {missing[:8]}")
    if composition != mx.COUNTS or len(items) != mx.TOTAL or len({i["id"] for i in items}) != mx.TOTAL:
        raise RuntimeError(f"Unexpected composition {composition}")
    manifest = {
        "pair": mx.PAIR,
        "cohort": "mixed_math_codealpaca_chat_20260925",
        "fraction": 0.25,
        "subset_seed": mx.SUBSET_SEED,
        "selection_seed": mx.SELECTION_SALT,
        "items": items,
        "preflight_only": False,
        "collection_contracts": contracts,
        "feature_sources": composition,
        "selection_sha256": mx.sha(HERE / "data/selection.json"),
        "decontamination_report_sha256": mx.sha(HERE / "data/decontamination_report.json"),
        "qualification": ("Mixed-domain T1 fitting cohort: 5,462 original NuminaMath + 5,461 CodeAlpaca-train + "
                          "5,461 UltraFeedback-chat trajectories from the original fitting subsets; all Qwen3-8B "
                          "greedy non-thinking cap-4,096 rollouts; decontaminated against all evaluation cohorts."),
    }
    output = HERE / "manifests" / "T1_mixed_20260925.json"
    mx.write(output, manifest)
    print(output, composition, flush=True)


if __name__ == "__main__":
    main()
