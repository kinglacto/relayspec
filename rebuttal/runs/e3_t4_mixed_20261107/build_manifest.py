#!/usr/bin/env python3
"""E3 stage B (runs inside the fit jobs): the explicit 16,384-record mixed T4 fit manifest.

Same item format as dflash_matched_domain_t2_t4_20260923/build_fit_manifest.py and the T1 mixed build_manifest.py:
items = {id, target_path, source_path, fraction 0.25, segment prompt_response}. Feature sources are this package's
three released T4 collections (pair_collection/T4/<domain>/<contract>/features). Items are ordered by the selection
rank sha256("20260925-mixed:<domain>:<id>") exactly like the T1 mixed fit; fit_cross then applies its own seed-42
epoch shuffles. Requires the manual full-collection release (validation/collection_full_release.json).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

MANIFEST = HERE / "manifests" / f"{e3.PAIR}_mixed_20261107.json"


def main() -> None:
    e3.verify_pins()
    release = e3.require_release(HERE / "validation/collection_full_release.json")
    contracts, finals, folders = {}, {}, {}
    for domain in e3.DOMAINS:
        folder = e3.collection_folder(domain)
        contracts[domain] = folder.name
        finals[domain] = e3.final_ids(domain)
        folders[domain] = folder
        if release["collection_contracts"].get(domain) != folder.name or \
                release["final_selection_sha256"].get(domain) != e3.digest(finals[domain]):
            raise RuntimeError(f"{domain}: collection or final selection differs from the full-collection release")
        capture = e3.read(folder / "capture_summary.json")
        if not (capture.get("complete") and capture.get("records") == e3.COUNTS[domain]
                and capture.get("contract") == folder.name and not capture.get("skipped")):
            raise RuntimeError(f"{domain}: paired capture incomplete or inconsistent: {capture}")
    ranked = sorted(((e3.rank(d, rid), d, rid) for d in e3.DOMAINS for rid in finals[d]), key=lambda x: (x[0], x[1]))
    items, composition, missing = [], {}, []
    for _, domain, rid in ranked:
        s = e3.stem(rid)
        target = folders[domain] / "features" / f"{s}_target.pt"
        source = folders[domain] / "features" / f"{s}_source.pt"
        if not (target.is_file() and target.stat().st_size and source.is_file() and source.stat().st_size):
            missing.append((domain, rid))
            continue
        items.append({"id": rid, "target_path": str(target), "source_path": str(source),
                      "fraction": 0.25, "segment": "prompt_response"})
        composition[domain] = composition.get(domain, 0) + 1
    if missing:
        raise RuntimeError(f"Missing {len(missing)} paired feature records; first: {missing[:8]}")
    if composition != e3.COUNTS or len(items) != e3.TOTAL or len({i["id"] for i in items}) != e3.TOTAL:
        raise RuntimeError(f"Unexpected composition {composition}")
    manifest = {
        "pair": e3.PAIR,
        "cohort": "mixed_math_codealpaca_chat_t4_20261107",
        "fraction": 0.25,
        "subset_seed": e3.SUBSET_SEED,
        "selection_seed": e3.SELECTION_SALT,
        "items": items,
        "preflight_only": False,
        "collection_contracts": contracts,
        "feature_sources": composition,
        "final_selection_sha256": {d: e3.digest(finals[d]) for d in e3.DOMAINS},
        "selection_sha256": e3.sha(HERE / "data/selection.json"),
        "decontamination_report_sha256": e3.sha(HERE / "data/decontamination_report.json"),
        "qualification": ("Mixed-domain T4 fitting cohort with the T1 mixed fit's prompt IDs: 5,462 NuminaMath + 5,461 "
                          "CodeAlpaca-train + 5,461 UltraFeedback-chat prompts from the original T4 fitting pools; fresh "
                          "Llama-3.1-8B-Instruct greedy vLLM rollouts (cap 4,096) with each domain rendered exactly as in "
                          "the paper's T4 single-domain fit; decontaminated against all evaluation cohorts."),
    }
    e3.write(MANIFEST, manifest)
    print(MANIFEST, composition, flush=True)


if __name__ == "__main__":
    main()
