#!/usr/bin/env python3
"""E3b stage B (CPU, 2 cores): machine audit of the bounded or full mixed T2 fit. Never releases.

Adapted from rebuttal/runs/e3_t4_mixed_20261107/audit_fit.py with the T2 shapes:
  * manifest: composition 5,462/5,461/5,461 = the released final selections in global rank order, fraction/segment,
    one collection contract per domain, every path present, disjoint (record IDs) from every E3b evaluation file;
  * 16 representative feature pairs per domain: ID, fingerprint = domain contract, ordered unique positions with equal
    counts, widths 12800 (target) / 20480 (source), BF16, finiteness, identical payload format across domains;
  * summary: complete, update count (2 or 6,144), every logged loss finite, contract = digest(manifest, configs/T2.json,
    sources, interfaces.py sha) recomputed here (fit_cross's formula);
  * maps (5, 4096, 2560) finite = 52,428,800 trainable parameters; frozen fusion == Qwen3-8B DFlash fc.weight;
  * export: one BF16 fc.weight (4096, 12800), CPU re-fold of the saved maps, export.json pair/kind/layers/contract.

  audit_fit.py --stage {preflight,full}
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402
import e3b_fit  # noqa: E402  (SOURCES list only; importing it binds nothing outside fit_cross)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["preflight", "full"])
    a = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside the CPU-only Slurm audit job")
    c.verify_pins()
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    full = a.stage == "full"
    problems: list[str] = []
    manifest_path = c.ROOT / c.MANIFEST_REL
    manifest = c.read(manifest_path)
    items = manifest["items"]
    contracts = manifest["collection_contracts"]
    folders = {d: str(HERE / "pair_collection" / c.PAIR / d / contracts[d]) + "/" for d in c.DOMAINS}
    by_domain = {d: [i for i in items if i["target_path"].startswith(folders[d]) and i["source_path"].startswith(folders[d])]
                 for d in c.DOMAINS}
    composition = {d: len(v) for d, v in by_domain.items()}
    if composition != c.COUNTS or len(items) != c.TOTAL or len({i["id"] for i in items}) != c.TOTAL:
        problems.append(f"manifest composition {composition}")
    finals = {d: c.final_ids(d) for d in c.DOMAINS}
    import build_manifest
    if [i["id"] for i in items] != [rid for _, rid in build_manifest.ordered(finals)]:
        problems.append("manifest IDs/order differ from the released final selections in global rank order")
    for d in c.DOMAINS:
        if contracts[d] != c.collection_folder(d).name:
            problems.append(f"{d}: collection contract differs from the release")
    if not (manifest["fraction"] == 0.25 and all(i["fraction"] == 0.25 and i["segment"] == "prompt_response" for i in items)):
        problems.append("fraction/segment contract violated")
    absent = [i["id"] for i in items if not (Path(i["target_path"]).is_file() and Path(i["source_path"]).is_file())]
    if absent:
        problems.append(f"{len(absent)} feature files absent")
    eval_ids = set()
    for cell in c.CELLS:
        for f in cell["eval_files"]:
            for row in c.read(c.ROOT / f):
                eval_ids |= {str(row[k]).replace("#pad", "") for k in ("id", "group_id", "source_row_id") if k in row}
    overlap = {i["id"] for i in items} & eval_ids
    if overlap:
        problems.append(f"{len(overlap)} training IDs overlap evaluation IDs")
    samples, formats = {}, {}
    for d in c.DOMAINS:
        rows, out = by_domain[d], []
        for index in sorted({round(i * (len(rows) - 1) / 15) for i in range(16)}) if rows else []:
            item = rows[index]
            t = torch.load(item["target_path"], map_location="cpu", mmap=True, weights_only=True)
            s = torch.load(item["source_path"], map_location="cpu", mmap=True, weights_only=True)
            issues = []
            if t["id"] != item["id"] or s["id"] != item["id"]:
                issues.append("feature ID mismatch")
            if t["fingerprint"] != s["fingerprint"] or t["fingerprint"] != contracts[d]:
                issues.append("fingerprint differs from the domain collection contract")
            for side, rec in (("target", t), ("source", s)):
                if rec["positions"] != sorted(set(rec["positions"])) or len(rec["positions"]) != rec["features"].shape[0]:
                    issues.append(f"{side} positions unordered or miscounted")
            if t["features"].shape != (len(t["positions"]), c.TARGET_WIDTH) or s["features"].shape != (len(s["positions"]), c.SOURCE_WIDTH) \
                    or t["positions"] != s["positions"]:
                issues.append("feature shape / T2 position mismatch")
            if t["features"].dtype != torch.bfloat16 or s["features"].dtype != torch.bfloat16:
                issues.append("feature dtype is not BF16")
            if not (torch.isfinite(t["features"]).all() and torch.isfinite(s["features"]).all()):
                issues.append("nonfinite feature")
            formats.setdefault(d, (tuple(sorted(t)), tuple(sorted(s))))
            out.append({"index": index, "id": item["id"], "positions": len(t["positions"]), "problems": issues})
            problems.extend(f"{d}/{item['id']}: {x}" for x in issues)
        samples[d] = out
    if len(set(formats.values())) != 1:
        problems.append(f"payload formats differ across domains: {formats}")
    run = HERE / ("fits" if full else "preflight") / c.RUN_ID
    summary = c.read(run / "summary.json")
    config = c.read(c.PHASE2 / "configs/T2.json")
    recomputed = c.digest(dict(manifest=manifest, config=config,
                               sources={str(p.relative_to(c.ROOT)): c.sha(p) for p in e3b_fit.SOURCES},
                               interface_sha=c.sha(c.PHASE2 / "interfaces.py")))
    if summary.get("contract") != recomputed:
        problems.append("fit contract differs from fit_cross's formula recomputed on the audited inputs")
    steps = 6144 if full else 2
    losses = [h["loss"] for h in summary.get("history", [])]
    if not (summary.get("complete") and summary.get("preflight") == (not full) and summary.get("updates") == steps):
        problems.append(f"fit summary incomplete: complete={summary.get('complete')} updates={summary.get('updates')}")
    if not losses or not all(math.isfinite(x) for x in losses) or summary["history"][-1]["step"] != steps:
        problems.append("loss history missing, nonfinite or truncated")
    interface = torch.load(run / "interface.pt", map_location="cpu", weights_only=True)
    maps, fusion = interface["maps"], interface["fusion"]
    if tuple(maps.shape) != c.MAP_SHAPE or maps.numel() != c.MAP_PARAMETERS or not torch.isfinite(maps).all():
        problems.append(f"trainable maps {tuple(maps.shape)} are not the canonical five 4096x2560 maps")
    base = load_file(str(c.ROOT / config["source_draft"] / "model.safetensors"))["fc.weight"]
    if not torch.equal(fusion, base.to(fusion.dtype)):
        problems.append("frozen fusion differs from the source DFlash fc.weight")
    export = load_file(str(run / "export/overrides.safetensors"))
    fold = {}
    if set(export) != {"fc.weight"} or export["fc.weight"].dtype != torch.bfloat16 or tuple(export["fc.weight"].shape) != c.FOLDED_SHAPE:
        problems.append("export is not a single BF16 4096x12800 fc.weight override")
    else:
        expected = torch.cat([f @ w for f, w in zip(fusion.chunk(5, 1), maps.float())], 1).to(torch.bfloat16)
        got = export["fc.weight"]
        diff = (got.float() - expected.float()).abs()
        fold = {"cpu_refold_exact_fraction": float((got == expected).float().mean()),
                "cpu_refold_max_abs_diff": float(diff.max()), "export_absmax": float(got.float().abs().max())}
        if not torch.isfinite(got).all() or fold["cpu_refold_exact_fraction"] < 0.999:
            problems.append(f"CPU re-fold disagrees with export: {fold}")
    export_json = c.read(run / "export/export.json")
    if export_json.get("expansion_contract") != summary.get("contract") or export_json.get("kind") != "fivew" \
            or export_json.get("pair") != c.PAIR or export_json.get("layers") != config["target_layers"] \
            or export_json.get("base_draft") != config["source_draft"] or export_json.get("embedding_head_model") != config["source_model"]:
        problems.append(f"export.json inconsistent: {export_json}")
    audit = {
        "scope": a.stage, "passed": not problems, "contract": summary.get("contract"), "run": str(run),
        "manifest_sha256": c.sha(manifest_path), "manifest_items": len(items), "composition": composition,
        "id_order_sha256": c.digest([i["id"] for i in items]), "collection_contracts": contracts,
        "trainable_parameters": int(maps.numel()), "updates": summary.get("updates"),
        "loss_first_last": [losses[0], losses[-1]] if losses else None,
        "training_seconds": summary.get("training_seconds"), "training_gpu_hours": summary.get("training_gpu_hours"),
        "export_checks": fold, "export_json": export_json, "export_sha256": c.sha(run / "export/overrides.safetensors"),
        "samples": samples, "problems": problems, "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    out = c.node_report(f"fit_{a.stage}_audit.json", audit)
    print(out, "PASSED" if audit["passed"] else "FAILED", problems[:5], flush=True)
    raise SystemExit(0 if audit["passed"] else 1)


if __name__ == "__main__":
    main()
