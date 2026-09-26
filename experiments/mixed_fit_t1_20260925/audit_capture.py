#!/usr/bin/env python3
"""Stage (a) machine audit of the math feature capture (CPU only, 2 cores; never releases).

Checks mirror the matched-domain collection audits
(validation/preflight_audit.json, full_capture_fit_preflight_audit.json,
audit_seed_extension_preflight.py), plus three math-specific checks:

  * paired alignment: target/source positions identical, sorted, unique and
    equal to the canonical dflash_mse25_20260914 selection recomputed from the
    historical token hash (i.e. the exact positions of the original T1 fit);
  * format identity: payload keys, dtypes, ndim and widths equal to a released
    matched-domain CodeAlpaca feature pair consumed by the same trainer;
  * cross-check against the still-present historical T1 half cache
    (dflash_mse50_20260914/cache/prompt_response/T1): its quarter subsample
    must have the same positions; feature relative error is reported for
    manual review (different historical capture path, so not a hard gate).

  audit_capture.py            # bounded preflight folder (all records, decoded text for review)
  audit_capture.py --full     # full folder: every record's metadata/positions/shape; 64 stratified finiteness/cross-checks
Writes audits/capture_<preflight|full>_audit.json and a copy under
/home/yashas.kotre/spec_decode/mixed_fit_logs/ for manual review.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_mixed as mx  # noqa: E402

ROOT = mx.ROOT
LOGS = Path("/home/yashas.kotre/spec_decode/mixed_fit_logs")
HALF = ROOT / "experiments/dflash_mse50_20260914/cache/prompt_response/T1"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def one_folder(kind: str) -> Path:
    folders = [p for p in (HERE / kind / "math").glob("*") if p.is_dir()]
    if len(folders) != 1:
        raise RuntimeError(f"Expected one {kind}/math contract folder; found {len(folders)}")
    return folders[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside the CPU-only Slurm audit job")
    mx.verify_pins()
    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(2)
    sampling = load_module("quarter_sampling", ROOT / "experiments/dflash_mse25_20260914/sampling.py")
    historical = load_module("historical_feature_contract", ROOT / "experiments/dflash_phase2_20260913/common.py")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "model_staging/dflash_qwen3_8b/target", local_files_only=True)

    folder = one_folder("collection" if args.full else "preflight_collection")
    contract = mx.read(folder / "contract.json")
    sys.path.insert(0, str(mx.EXPANSION))
    from common import digest  # paper_expansion_20260919/common.py

    key = digest(contract)
    problems: list[str] = []
    if folder.name != key:
        problems.append("folder name does not match its immutable contract")
    summary = mx.read(folder / "capture_summary.json")
    rows = {r["id"]: r for r in mx.selection()["domains"]["math"]["rows"]}
    expected = len(rows) if args.full else 6
    if not (summary.get("complete") and summary.get("contract") == key and summary.get("records") == expected
            and not summary.get("skipped")):
        problems.append(f"capture summary incomplete/inconsistent: {summary}")
    imported = mx.read(folder / "import_summary.json")
    if imported["anomalous_unterminated_below_cap"]:
        problems.append(f"{len(imported['anomalous_unterminated_below_cap'])} unterminated trajectories below the cap")

    # Reference matched-domain pair (released CodeAlpaca collection, same capture code).
    ca = mx.selection()["domains"]["codealpaca"]["rows"][0]["feature_stem"]
    ref_dir = mx.MATCHED / "collection/codealpaca" / mx.MATCHED_CONTRACTS["codealpaca"] / "features"
    ref = {side: torch.load(ref_dir / f"{ca}_{side}.pt", map_location="cpu", mmap=True, weights_only=True)
           for side in ("target", "source")}
    ref_format = {side: {"keys": sorted(v), "dtype": str(v["features"].dtype), "ndim": v["features"].ndim,
                         "width": v["features"].shape[1]} for side, v in ref.items()}

    paths = sorted((folder / "rollouts").glob("*.json"))
    if len(paths) != expected:
        problems.append(f"expected {expected} rollouts, found {len(paths)}")
    ranked = sorted(paths, key=lambda p: len(mx.read(p)["full_ids"])) if args.full else paths
    deep = set(p.name for p in (ranked if not args.full else
                                [ranked[round(i * (len(ranked) - 1) / 63)] for i in range(64)]))
    records, cross = [], []
    for path in paths:
        row = mx.read(path)
        issues = []
        pinned = rows.get(row["id"])
        if pinned is None:
            issues.append("rollout not in the frozen selection")
            records.append({"id": row["id"], "problems": issues}); continue
        full, prompt = row["full_ids"], row["prompt_token_ids"]
        if row["contract"] != key:
            issues.append("rollout contract mismatch")
        if full != prompt + row["output_ids"]:
            issues.append("full token sequence mismatch")
        if historical.digest(full) != pinned["token_hash"] or prompt != pinned["prompt_token_ids"]:
            issues.append("trajectory differs from pinned historical record")
        if mx.stem(row["id"]) != path.stem:
            issues.append("rollout file stem mismatch")
        positions = sampling.select_positions(pinned["token_hash"], len(prompt), len(full), "prompt_response")
        shapes = {}
        values = {}
        for side, width in (("target", mx.TARGET_WIDTH), ("source", mx.SOURCE_WIDTH)):
            fp = folder / "features" / f"{path.stem}_{side}.pt"
            if not (fp.is_file() and fp.stat().st_size > 0):
                issues.append(f"missing {side} feature"); continue
            value = torch.load(fp, map_location="cpu", mmap=True, weights_only=True)
            tensor = value["features"]
            values[side] = value
            fmt = {"keys": sorted(value), "dtype": str(tensor.dtype), "ndim": tensor.ndim, "width": tensor.shape[1]}
            if fmt != ref_format[side]:
                issues.append(f"{side} payload format differs from matched-domain record: {fmt} vs {ref_format[side]}")
            if value["id"] != row["id"] or value["fingerprint"] != key:
                issues.append(f"{side} identity/fingerprint mismatch")
            if tensor.shape != (len(positions), width) or value["positions"] != positions:
                issues.append(f"{side} positions/shape differ from canonical selection")
            if path.name in deep and not torch.isfinite(tensor).all():
                issues.append(f"nonfinite {side} feature")
            shapes[side] = list(tensor.shape)
        if len(values) == 2 and values["target"]["positions"] != values["source"]["positions"]:
            issues.append("target/source positions disagree")
        if path.name in deep and len(values) == 2:
            hp = HALF / f"{mx.stem(row['id'])}.pt"
            if hp.is_file():
                old = torch.load(hp, map_location="cpu", mmap=True, weights_only=True)
                lookup = {p: i for i, p in enumerate(old["positions"])}
                same = all(p in lookup for p in positions) and old["token_hash"] == pinned["token_hash"]
                entry = {"id": row["id"], "positions_subset_of_half_cache": same}
                if same:
                    idx = [lookup[p] for p in positions]
                    for side, name in (("target", "paired_target"), ("source", "paired_source")):
                        a, b = values[side]["features"].float(), old[name][idx].float()
                        entry[f"{side}_relative_error"] = float((a - b).norm() / b.norm().clamp_min(1e-9)) if a.shape == b.shape else None
                        entry[f"{side}_shape_match"] = a.shape == b.shape
                else:
                    issues.append("canonical positions are not contained in the historical half cache")
                cross.append(entry)
        item = {"id": row["id"], "source_row_id": row["source_row_id"], "tokens": len(full),
                "prompt_tokens": len(prompt), "output_tokens": len(row["output_ids"]),
                "finish_reason": row["finish_reason"], "positions": len(positions), "feature_shapes": shapes,
                "problems": issues}
        if not args.full:
            item["prompt"] = row["messages"][0]["content"][:800]
            item["decoded_output_head"] = tokenizer.decode(row["output_ids"][:200], skip_special_tokens=False)
            item["decoded_output_tail"] = tokenizer.decode(row["output_ids"][-120:], skip_special_tokens=False)
        records.append(item)
        if issues:
            problems.extend(f"{row['id']}: {x}" for x in issues)

    flagged = [c for c in cross if any((c.get(f"{s}_relative_error") or 0) > 0.05 for s in ("target", "source"))]
    audit = {
        "scope": "full" if args.full else "preflight",
        "passed": not problems,
        "contract": key,
        "folder": str(folder),
        "records": len(records),
        "deep_checked_records": len(deep),
        "import_summary": imported,
        "reference_matched_format": ref_format,
        "historical_half_cache_crosscheck": cross,
        "historical_crosscheck_flagged_for_manual_review": [c["id"] for c in flagged],
        "total_tokens": sum(r.get("tokens", 0) for r in records),
        "problems": problems,
        "rows": records if not args.full else [r for r in records if r["problems"]][:200],
        "manual_review_required": "Inspect decoded rows (preflight) and every flagged cross-check before writing a release.",
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    out = HERE / "audits" / f"capture_{audit['scope']}_audit.json"
    mx.write(out, audit)
    LOGS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, LOGS / f"capture_{audit['scope']}_audit_{os.environ.get('SLURM_JOB_ID')}.json")
    print(out, "PASSED" if audit["passed"] else "FAILED", len(problems), "problems", flush=True)
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
