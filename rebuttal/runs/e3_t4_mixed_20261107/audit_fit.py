#!/usr/bin/env python3
"""E3 stage B (CPU, 2 cores): machine audit of the bounded or full mixed T4 fit. Never releases.

Adapted from mixed_fit_t1_20260925/audit_fit.py with the T4 shapes of dflash_matched_domain_t2_t4_20260923/
audit_fit_eval_preflight.py and the seed-extension audit_fit_preflights.py:
  * manifest: composition 5,462/5,461/5,461 = the released final selections, fraction/segment, one collection
    contract per domain, every path present, disjoint from every evaluation prompt ID used in stage C;
  * 16 representative feature pairs per domain: ID, per-domain fingerprint, ordered unique positions with equal
    counts, widths 20480/12800, BF16, finiteness, identical payload format across domains;
  * summary: complete, update count (2 or 6,144), every logged loss finite, contract;
  * maps (5, 2560, 4096) finite = 52,428,800 trainable parameters; frozen fusion == Qwen3-4B DFlash fc.weight;
  * export: one BF16 fc.weight (2560, 20480), CPU re-fold of the saved maps, export.json pair/kind/layers/contract.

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
import common_e3 as e3  # noqa: E402

EVAL_ID_FILES = [*(e3.PHASE2 / f"data/workloads/llama/{t}_confirmation.json" for t in ("math", "gsm", "code", "chat")),
                 *(e3.MATCHED_COPY / f"data/frozen/{d}_confirmation.json" for d in ("codealpaca", "chat"))]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["preflight", "full"])
    a = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside the CPU-only Slurm audit job")
    e3.verify_pins()
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    full = a.stage == "full"
    problems: list[str] = []
    manifest_path = HERE / "manifests" / f"{e3.PAIR}_mixed_20261107.json"
    manifest = e3.read(manifest_path)
    items = manifest["items"]
    contracts = manifest["collection_contracts"]
    folders = {d: str(HERE / "pair_collection" / e3.PAIR / d / contracts[d]) + "/" for d in e3.DOMAINS}
    by_domain = {d: [i for i in items if i["target_path"].startswith(folders[d]) and i["source_path"].startswith(folders[d])]
                 for d in e3.DOMAINS}
    composition = {d: len(v) for d, v in by_domain.items()}
    if composition != e3.COUNTS or len(items) != e3.TOTAL or len({i["id"] for i in items}) != e3.TOTAL:
        problems.append(f"manifest composition {composition}")
    for d in e3.DOMAINS:
        if [i["id"] for i in by_domain[d]] != sorted(e3.final_ids(d), key=lambda x: e3.rank(d, x)):
            problems.append(f"{d}: manifest IDs/order differ from the released final selection")
        if contracts[d] != e3.collection_folder(d).name:
            problems.append(f"{d}: collection contract differs from the release")
    if not (manifest["fraction"] == 0.25 and all(i["fraction"] == 0.25 and i["segment"] == "prompt_response" for i in items)):
        problems.append("fraction/segment contract violated")
    absent = [i["id"] for i in items if not (Path(i["target_path"]).is_file() and Path(i["source_path"]).is_file())]
    if absent:
        problems.append(f"{len(absent)} feature files absent")
    eval_ids = set()
    for f in EVAL_ID_FILES:
        data = e3.read(f)
        for row in (data["rows"] if isinstance(data, dict) else data):
            eval_ids |= {str(row[k]) for k in ("id", "group_id", "source_row_id") if k in row}
    overlap = {i["id"] for i in items} & eval_ids
    if overlap:
        problems.append(f"{len(overlap)} training IDs overlap evaluation IDs")

    samples, formats = {}, {}
    for d in e3.DOMAINS:
        rows = by_domain[d]
        out = []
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
            if t["features"].shape != (len(t["positions"]), e3.TARGET_WIDTH) or s["features"].shape != (len(s["positions"]), e3.SOURCE_WIDTH) \
                    or len(t["positions"]) != len(s["positions"]):
                issues.append("feature shape mismatch")
            if t["features"].dtype != torch.bfloat16 or s["features"].dtype != torch.bfloat16:
                issues.append("feature dtype is not BF16")
            if not (torch.isfinite(t["features"]).all() and torch.isfinite(s["features"]).all()):
                issues.append("nonfinite feature")
            formats.setdefault(d, (tuple(sorted(t)), tuple(sorted(s))))
            out.append({"index": index, "id": item["id"], "positions": len(t["positions"]),
                        "target_shape": list(t["features"].shape), "source_shape": list(s["features"].shape),
                        "problems": issues})
            problems.extend(f"{d}/{item['id']}: {x}" for x in issues)
        samples[d] = out
    if len(set(formats.values())) != 1:
        problems.append(f"payload formats differ across domains: {formats}")

    run = HERE / ("fits" if full else "preflight") / e3.RUN_ID
    summary = e3.read(run / "summary.json")
    steps = 6144 if full else 2
    losses = [h["loss"] for h in summary.get("history", [])]
    if not (summary.get("complete") and summary.get("preflight") == (not full) and summary.get("updates") == steps):
        problems.append(f"fit summary incomplete: complete={summary.get('complete')} updates={summary.get('updates')}")
    if not losses or not all(math.isfinite(x) for x in losses) or summary["history"][-1]["step"] != steps:
        problems.append("loss history missing, nonfinite or truncated")
    interface = torch.load(run / "interface.pt", map_location="cpu", weights_only=True)
    maps, fusion = interface["maps"], interface["fusion"]
    if tuple(maps.shape) != e3.MAP_SHAPE or maps.numel() != e3.MAP_PARAMETERS or not torch.isfinite(maps).all():
        problems.append(f"trainable maps {tuple(maps.shape)} are not the canonical five 2560x4096 maps")
    config = e3.read(e3.PHASE2 / "configs/T4.json")
    base = load_file(str(e3.ROOT / config["source_draft"] / "model.safetensors"))["fc.weight"]
    if not torch.equal(fusion, base.to(fusion.dtype)):
        problems.append("frozen fusion differs from the source DFlash fc.weight")
    export = load_file(str(run / "export/overrides.safetensors"))
    fold = {}
    if set(export) != {"fc.weight"} or export["fc.weight"].dtype != torch.bfloat16 or tuple(export["fc.weight"].shape) != e3.FOLDED_SHAPE:
        problems.append("export is not a single BF16 2560x20480 fc.weight override")
    else:
        expected = torch.cat([f @ w for f, w in zip(fusion.chunk(5, 1), maps.float())], 1).to(torch.bfloat16)
        got = export["fc.weight"]
        diff = (got.float() - expected.float()).abs()
        fold = {"cpu_refold_exact_fraction": float((got == expected).float().mean()),
                "cpu_refold_max_abs_diff": float(diff.max()), "export_absmax": float(got.float().abs().max())}
        if not torch.isfinite(got).all() or fold["cpu_refold_exact_fraction"] < 0.999:
            problems.append(f"CPU re-fold disagrees with export: {fold}")
    export_json = e3.read(run / "export/export.json")
    if export_json.get("expansion_contract") != summary.get("contract") or export_json.get("kind") != "fivew" \
            or export_json.get("pair") != e3.PAIR or export_json.get("layers") != config["target_layers"] \
            or export_json.get("base_draft") != config["source_draft"] or export_json.get("embedding_head_model") != config["source_model"]:
        problems.append(f"export.json inconsistent: {export_json}")
    audit = {
        "scope": a.stage, "passed": not problems, "contract": summary.get("contract"), "run": str(run),
        "manifest_sha256": e3.sha(manifest_path), "manifest_items": len(items), "composition": composition,
        "collection_contracts": contracts, "trainable_parameters": int(maps.numel()), "updates": summary.get("updates"),
        "loss_first_last": [losses[0], losses[-1]] if losses else None,
        "training_seconds": summary.get("training_seconds"), "training_gpu_hours": summary.get("training_gpu_hours"),
        "export_checks": fold, "export_json": export_json, "export_sha256": e3.sha(run / "export/overrides.safetensors"),
        "samples": samples, "problems": problems, "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    out = e3.node_report(f"fit_{a.stage}_audit.json", audit)
    print(out, "PASSED" if audit["passed"] else "FAILED", problems[:5], flush=True)
    raise SystemExit(0 if audit["passed"] else 1)


if __name__ == "__main__":
    main()
