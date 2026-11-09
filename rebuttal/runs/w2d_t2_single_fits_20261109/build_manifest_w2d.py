#!/usr/bin/env python3
"""W2D stage B (runs inside the fit jobs before torchrun): the explicit 16,384-record single-domain T2 fit manifest.

Item format of E3b's build_manifest.py / the paper's build_fit_manifest.py: {id, target_path, source_path, fraction 0.25,
segment prompt_response}. Items in pool order (data/cohort.json). Reused rows -> e3b_features/<domain>/ (verified copies of
E3b's released features, node_reports/copy_e3b_<domain>.json); new rows -> this package's released collection
(pair_collection/T2/<domain>/<contract>/features). fit_cross applies its own seed-42 epoch shuffles.
--check-only (full fit job): rebuild in memory and require byte-equality with the manifest the preflight used.

  build_manifest_w2d.py --domain {math,chat} [--check-only]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_w2d as c  # noqa: E402


def build(domain: str) -> dict:
    cohort = c.read(HERE / "data/cohort.json")[domain]
    copy = c.read(HERE / f"node_reports/copy_e3b_{domain}.json")
    if not (copy.get("complete") and copy["files"] == 2 * c.E3B_COUNTS[domain] and copy["e3b_contract"] == c.E3B_CONTRACTS[domain]):
        raise RuntimeError(f"E3b feature copy for {domain} incomplete: {copy.get('files')}")
    folder = c.collection_folder(domain)
    new_dir, old_dir = folder / "features", HERE / "e3b_features" / domain
    items, missing, comp = [], [], {"e3b": 0, "w2d": 0}
    for rid, src in zip(cohort["ids"], cohort["source"]):
        s = c.stem(rid)
        base = old_dir if src == "e3b" else new_dir
        target, source = base / f"{s}_target.pt", base / f"{s}_source.pt"
        if src == "e3b" and not (copy["file_sha256"].get(target.name) and copy["file_sha256"].get(source.name)):
            missing.append(rid)
            continue
        if not (target.is_file() and target.stat().st_size and source.is_file() and source.stat().st_size):
            missing.append(rid)
            continue
        items.append({"id": rid, "target_path": str(target), "source_path": str(source), "fraction": 0.25,
                      "segment": "prompt_response"})
        comp[src] += 1
    if missing:
        raise RuntimeError(f"{domain}: {len(missing)} records without paired features; first {missing[:5]}")
    if len(items) != c.TOTAL or comp != {"e3b": c.E3B_COUNTS[domain], "w2d": c.NEW_COUNTS[domain]}:
        raise RuntimeError(f"unexpected composition {comp}")
    return {"pair": c.PAIR, "cohort": f"t2_single_domain_{domain}_w2d_20261109", "fraction": 0.25,
            "subset_seed": c.SUBSET_SEED[domain], "selection_seed": None, "items": items, "preflight_only": False,
            "collection_contracts": {"e3b": c.E3B_CONTRACTS[domain], "w2d": folder.name}, "feature_sources": comp,
            "id_order_sha256": c.digest([i["id"] for i in items]), "cohort_ids_sha256": cohort["ids_sha256"],
            "e3b_copy_report_sha256": c.sha(HERE / f"node_reports/copy_e3b_{domain}.json"),
            "qualification": (f"Paper T2 {domain} fit pool, all 16,384 prompts, pool order; fresh Qwen3-4B greedy vLLM rollouts "
                              "(cap 4,096, non-thinking template) through the paper's T2 collector: "
                              f"{c.E3B_COUNTS[domain]} rows from E3b's collection (same pipeline), the rest collected by W2D.")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True, choices=c.DOMAINS)
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    c.verify_pins()
    manifest = build(a.domain)
    path = c.ROOT / c.MANIFEST_REL[a.domain]
    if a.check_only:
        if not path.is_file() or c.read(path) != manifest:
            raise RuntimeError("manifest differs from the one used by the fit preflight")
        print("MANIFEST_UNCHANGED", path, manifest["id_order_sha256"], flush=True)
        return
    if path.is_file() and c.read(path) != manifest:
        raise RuntimeError("refusing to overwrite a different existing manifest")
    c.write(path, manifest)
    print("MANIFEST", path, manifest["feature_sources"], manifest["id_order_sha256"], flush=True)


if __name__ == "__main__":
    main()
