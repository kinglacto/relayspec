#!/usr/bin/env python3
"""E3b stage B (runs inside the fit jobs, before torchrun): the explicit 16,384-record mixed T2 fit manifest.

Item format of dflash_matched_domain_t2_t4_20260923/build_fit_manifest.py, the T1 mixed build_manifest.py and E3:
items = {id, target_path, source_path, fraction 0.25, segment prompt_response}. Feature sources are this package's three
released T2 collections (pair_collection/T2/<domain>/<contract>/features). Items are ordered by the selection rank
sha256("20260925-mixed:<domain>:<id>") exactly like the T1 mixed fit and E3 (with no ineligible rollout the ID order is
identical to E3's T4 mixed manifest, id_order_sha256 dcde89e6..., reference/e3_t4_identity.json); fit_cross then applies
its own seed-42 epoch shuffles. Requires the manual full-collection release (validation/collection_full_release.json).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402

MANIFEST = c.ROOT / c.MANIFEST_REL


def ordered(finals: dict[str, list[str]]) -> list[tuple[str, str]]:
    """(domain, id) in global selection-rank order (ties impossible: distinct salted hashes)."""
    ranked = sorted(((c.rank(d, rid), d, rid) for d in c.DOMAINS for rid in finals[d]), key=lambda x: (x[0], x[1]))
    return [(d, rid) for _, d, rid in ranked]


def items(finals: dict[str, list[str]], folders: dict[str, Path]) -> tuple[list[dict], dict, list]:
    out, composition, missing = [], {}, []
    for domain, rid in ordered(finals):
        s = c.stem(rid)
        target = folders[domain] / "features" / f"{s}_target.pt"
        source = folders[domain] / "features" / f"{s}_source.pt"
        if not (target.is_file() and target.stat().st_size and source.is_file() and source.stat().st_size):
            missing.append((domain, rid))
            continue
        out.append({"id": rid, "target_path": str(target), "source_path": str(source), "fraction": 0.25,
                    "segment": "prompt_response"})
        composition[domain] = composition.get(domain, 0) + 1
    return out, composition, missing


def main() -> None:
    c.verify_pins()
    release = c.require_release(HERE / "validation/collection_full_release.json")
    contracts, finals, folders = {}, {}, {}
    for domain in c.DOMAINS:
        folder = c.collection_folder(domain)
        contracts[domain], folders[domain], finals[domain] = folder.name, folder, c.final_ids(domain)
        if release["collection_contracts"].get(domain) != folder.name or \
                release["final_selection_sha256"].get(domain) != c.digest(finals[domain]):
            raise RuntimeError(f"{domain}: collection or final selection differs from the full-collection release")
        capture = c.read(folder / "capture_summary.json")
        if not (capture.get("complete") and capture.get("records") == c.COUNTS[domain]
                and capture.get("contract") == folder.name and not capture.get("skipped")):
            raise RuntimeError(f"{domain}: paired capture incomplete or inconsistent: {capture}")
    rows, composition, missing = items(finals, folders)
    if missing:
        raise RuntimeError(f"Missing {len(missing)} paired feature records; first: {missing[:8]}")
    if composition != c.COUNTS or len(rows) != c.TOTAL or len({i["id"] for i in rows}) != c.TOTAL:
        raise RuntimeError(f"Unexpected composition {composition}")
    manifest = {
        "pair": c.PAIR,
        "cohort": "mixed_math_codealpaca_chat_t2_20261107",
        "fraction": 0.25,
        "subset_seed": c.SUBSET_SEED,
        "selection_seed": c.SELECTION_SALT,
        "items": rows,
        "preflight_only": False,
        "collection_contracts": contracts,
        "feature_sources": composition,
        "final_selection_sha256": {d: c.digest(finals[d]) for d in c.DOMAINS},
        "id_order_sha256": c.digest([i["id"] for i in rows]),
        "selection_sha256": c.sha(HERE / "data/selection.json"),
        "decontamination_report_sha256": c.sha(HERE / "data/decontamination_report.json"),
        "qualification": ("Mixed-domain T2 fitting cohort with the T1 mixed fit's (and E3's) prompt IDs: 5,462 NuminaMath + "
                          "5,461 CodeAlpaca-train + 5,461 UltraFeedback-chat prompts from the original fitting pools; fresh "
                          "Qwen3-4B greedy vLLM rollouts (cap 4,096, non-thinking template) through the paper's T2 collector; "
                          "decontaminated against all evaluation cohorts."),
    }
    c.write(MANIFEST, manifest)
    print(MANIFEST, composition, manifest["id_order_sha256"], flush=True)


if __name__ == "__main__":
    main()
