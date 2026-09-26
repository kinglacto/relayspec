#!/usr/bin/env python3
"""Stage (b) machine audit of the mixed fit (CPU only, 2 cores; never releases).

  audit_fit.py            # bounded 2-update preflight in preflight/<run>/
  audit_fit.py --full     # full 6,144-update fit in fits/<run>/

Checks: manifest composition per domain (5,462/5,461/5,461), IDs equal to the
frozen selection, every feature path present, one collection contract per
domain; 16 representative pairs per domain (ID, paired positions, widths,
BF16, finiteness, identical payload format across domains, per-domain
fingerprint); fit summary (complete, update count, every logged loss finite,
contract); trainable parameter count (five 2560x4096 maps = 52,428,800);
frozen fusion identical to the Qwen3-4B DFlash fc.weight; export tensor set,
shape, dtype, finiteness and a CPU re-fold of the saved maps (the exact
BF16 equality check runs on GPU in stage (c) with the unchanged audit_exports.py).
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_mixed as mx  # noqa: E402

ROOT = mx.ROOT
LOGS = Path("/home/yashas.kotre/spec_decode/mixed_fit_logs")


def domain_of(item: dict, folders: dict[str, str]) -> str:
    hits = [d for d, f in folders.items() if item["target_path"].startswith(f) and item["source_path"].startswith(f)]
    if len(hits) != 1:
        raise RuntimeError(f"Cannot attribute {item['id']} to one domain collection")
    return hits[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside the CPU-only Slurm audit job")
    mx.verify_pins()
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    problems: list[str] = []
    manifest_path = HERE / "manifests/T1_mixed_20260925.json"
    manifest = mx.read(manifest_path)
    items = manifest["items"]
    contracts = manifest["collection_contracts"]
    folders = {"math": str(HERE / "collection/math" / contracts["math"]),
               **{d: str(mx.MATCHED / "collection" / d / contracts[d]) for d in ("codealpaca", "chat")}}
    # Manifest paths were written with the node's absolute root; compare on resolved strings.
    sys.path.insert(0, str(mx.EXPANSION))
    from common import resolve  # paper_expansion_20260919/common.py
    items_resolved = [{**i, "target_path": str(resolve(i["target_path"])), "source_path": str(resolve(i["source_path"]))}
                      for i in items]
    by_domain: dict[str, list[dict]] = {d: [] for d in mx.DOMAINS}
    for item in items_resolved:
        by_domain[domain_of(item, folders)].append(item)
    composition = {d: len(v) for d, v in by_domain.items()}
    chosen = mx.selection()
    if composition != mx.COUNTS or len(items) != mx.TOTAL or len({i["id"] for i in items}) != mx.TOTAL:
        problems.append(f"manifest composition {composition}")
    for d in mx.DOMAINS:
        if {i["id"] for i in by_domain[d]} != {r["id"] for r in chosen["domains"][d]["rows"]}:
            problems.append(f"{d}: manifest IDs differ from the frozen selection")
    if not (manifest["fraction"] == 0.25 and all(i["fraction"] == 0.25 and i["segment"] == "prompt_response" for i in items)):
        problems.append("fraction/segment contract violated")
    if contracts["codealpaca"] != mx.MATCHED_CONTRACTS["codealpaca"] or contracts["chat"] != mx.MATCHED_CONTRACTS["chat"]:
        problems.append("matched-domain collection contract changed")
    absent = [i["id"] for i in items_resolved
              if not (Path(i["target_path"]).is_file() and Path(i["source_path"]).is_file())]
    if absent:
        problems.append(f"{len(absent)} feature files absent")

    samples, formats = {}, {}
    for d in mx.DOMAINS:
        rows = by_domain[d]
        picks = sorted({round(i * (len(rows) - 1) / 15) for i in range(16)})
        out = []
        for index in picks:
            item = rows[index]
            t = torch.load(item["target_path"], map_location="cpu", mmap=True, weights_only=True)
            s = torch.load(item["source_path"], map_location="cpu", mmap=True, weights_only=True)
            issues = []
            if t["id"] != item["id"] or s["id"] != item["id"]:
                issues.append("feature ID mismatch")
            if t["fingerprint"] != s["fingerprint"] or t["fingerprint"] != contracts[d]:
                issues.append("fingerprint differs from the domain collection contract")
            if t["positions"] != s["positions"] or t["positions"] != sorted(set(t["positions"])):
                issues.append("target/source sampled positions disagree or are unordered")
            if t["features"].shape != (len(t["positions"]), mx.TARGET_WIDTH) or s["features"].shape != (len(s["positions"]), mx.SOURCE_WIDTH):
                issues.append("feature shape mismatch")
            if t["features"].dtype != torch.bfloat16 or s["features"].dtype != torch.bfloat16:
                issues.append("feature dtype is not BF16")
            if not (torch.isfinite(t["features"]).all() and torch.isfinite(s["features"]).all()):
                issues.append("nonfinite feature")
            formats.setdefault(d, (tuple(sorted(t)), tuple(sorted(s))))
            out.append({"index": index, "id": item["id"], "positions": len(t["positions"]),
                        "target_shape": list(t["features"].shape), "source_shape": list(s["features"].shape),
                        "target_absmax": float(t["features"].abs().max()), "source_absmax": float(s["features"].abs().max()),
                        "problems": issues})
            problems.extend(f"{d}/{item['id']}: {x}" for x in issues)
        samples[d] = out
    if len({v for v in formats.values()}) != 1:
        problems.append(f"payload formats differ across domains: {formats}")

    run = HERE / ("fits" if args.full else "preflight") / mx.RUN_ID
    summary = mx.read(run / "summary.json")
    steps = 6144 if args.full else 2
    losses = [h["loss"] for h in summary.get("history", [])]
    if not (summary.get("complete") and summary.get("preflight") == (not args.full) and summary.get("updates") == steps):
        problems.append(f"fit summary incomplete: complete={summary.get('complete')} updates={summary.get('updates')}")
    if not losses or not all(math.isfinite(x) for x in losses) or summary["history"][-1]["step"] != steps:
        problems.append("loss history missing, nonfinite or truncated")
    interface = torch.load(run / "interface.pt", map_location="cpu", weights_only=True)
    maps, fusion = interface["maps"], interface["fusion"]
    trainable = maps.numel()
    if tuple(maps.shape) != (5, 2560, 4096) or trainable != mx.MAP_PARAMETERS or not torch.isfinite(maps).all():
        problems.append(f"trainable maps {tuple(maps.shape)} ({trainable}) not the canonical five 2560x4096 maps")
    config = mx.read(ROOT / "experiments/dflash_phase2_20260913/configs/T1.json")
    base = load_file(str(ROOT / config["source_draft"] / "model.safetensors"))["fc.weight"]
    if not torch.equal(fusion, base.to(fusion.dtype)):
        problems.append("frozen fusion differs from the source DFlash fc.weight")
    export = load_file(str(run / "export/overrides.safetensors"))
    fold = {}
    if set(export) != {"fc.weight"} or export["fc.weight"].dtype != torch.bfloat16 or tuple(export["fc.weight"].shape) != (2560, 20480):
        problems.append("export is not a single BF16 2560x20480 fc.weight override")
    else:
        expected = torch.cat([f @ w for f, w in zip(fusion.chunk(5, 1), maps.float())], 1).to(torch.bfloat16)
        got = export["fc.weight"]
        diff = (got.float() - expected.float()).abs()
        fold = {"cpu_refold_exact_fraction": float((got == expected).float().mean()),
                "cpu_refold_max_abs_diff": float(diff.max()),
                "export_absmax": float(got.float().abs().max())}
        if not torch.isfinite(got).all() or fold["cpu_refold_exact_fraction"] < 0.999:
            problems.append(f"CPU re-fold disagrees with export: {fold}")
    export_json = mx.read(run / "export/export.json")
    if export_json.get("expansion_contract") != summary.get("contract") or export_json.get("kind") != "fivew" \
            or export_json.get("pair") != "T1" or export_json.get("layers") != config["target_layers"]:
        problems.append(f"export.json inconsistent: {export_json}")

    audit = {
        "scope": "full" if args.full else "preflight",
        "passed": not problems,
        "contract": summary.get("contract"),
        "run": str(run),
        "manifest_sha256": mx.sha(manifest_path),
        "manifest_items": len(items),
        "composition": composition,
        "collection_contracts": contracts,
        "trainable_parameters": trainable,
        "updates": summary.get("updates"),
        "loss_first_last": [losses[0], losses[-1]] if losses else None,
        "training_seconds": summary.get("training_seconds"),
        "training_gpu_hours": summary.get("training_gpu_hours"),
        "export_checks": fold,
        "export_json": export_json,
        "export_sha256": mx.sha(run / "export/overrides.safetensors"),
        "samples": samples,
        "problems": problems,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    out = HERE / "audits" / f"fit_{audit['scope']}_audit.json"
    mx.write(out, audit)
    LOGS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, LOGS / f"fit_{audit['scope']}_audit_{os.environ.get('SLURM_JOB_ID')}.json")
    print(out, "PASSED" if audit["passed"] else "FAILED", problems[:5], flush=True)
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
