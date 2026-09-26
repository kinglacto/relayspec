#!/usr/bin/env python3
"""Machine-check bounded closed-form solver and mapped-evaluation outputs."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from common import HERE, ROOT, read, resolve, run_id, sha, write
from regression import pair_record


def audit_solver(pair, domain):
    root = HERE / "preflight" / run_id(pair, domain)
    summary = read(root / "summary.json")
    manifest = read(HERE / f"manifests/{pair}_{domain}_preflight.json")
    config = read(ROOT / f"experiments/dflash_phase2_20260913/configs/{pair}.json")
    ds, dt = config["source_width_expected"], config["target_width_expected"]
    issues = []
    if not (summary.get("complete") and summary.get("preflight")):
        issues.append("incomplete_summary")
    if summary.get("records") != len(manifest["items"]):
        issues.append("record_count")
    if summary.get("map_shape") != [5, ds, dt]:
        issues.append("map_shape")
    if summary.get("folded_shape") != [ds, 5 * dt]:
        issues.append("folded_shape")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    interface = torch.load(root / "interface.pt", weights_only=True, mmap=True, map_location="cpu")
    maps = interface["maps"].to(device=device, dtype=torch.float64)
    fusion = interface["fusion"].to(device=device, dtype=torch.float64)
    exported = load_file(str(root / "export/overrides.safetensors"))["fc.weight"].to(device)
    expected = torch.cat([part @ weight for part, weight in zip(fusion.chunk(5, 1), maps)], dim=1)
    if tuple(exported.shape) != (ds, 5 * dt) or not torch.isfinite(exported).all():
        issues.append("export")
    export_relative_error = float(torch.linalg.vector_norm(exported.float() - expected.float()) / torch.linalg.vector_norm(expected.float()).clamp_min(1e-30))
    if export_relative_error > 0.01:
        issues.append("bf16_export_error")

    actual_total = 0.0
    fold_errors = []
    token_count = 0
    for row in manifest["items"]:
        x, y = pair_record(row)
        x = x.to(device=device, dtype=torch.float64)
        y = y.to(device=device, dtype=torch.float64)
        token_count += len(x)
        z = torch.einsum("nid,iod->nio", x.reshape(len(x), 5, dt), maps)
        yy = y.reshape(len(y), 5, ds)
        actual_total += float((((z - yy).square().sum(-1) / (yy.square().sum(-1) + 1e-6)).mean(-1)).mean())
        probe = min(8, len(x))
        explicit = (z[:probe].reshape(probe, 5 * ds) @ fusion.T)
        folded = x[:probe] @ expected.T
        fold_errors.append(float(torch.linalg.vector_norm(explicit - folded) / torch.linalg.vector_norm(explicit).clamp_min(1e-30)))
    actual_loss = actual_total / len(manifest["items"])
    reported_loss = summary.get("mean_feature_loss")
    loss_absolute_error = abs(actual_loss - reported_loss)
    loss_error = loss_absolute_error / max(abs(actual_loss), 1e-12)
    # The bounded systems are heavily underdetermined and can interpolate the
    # few rows almost exactly.  The quadratic sufficient-statistic expression
    # then subtracts three nearly equal FP64 terms, so judge it with both an
    # absolute and relative tolerance.  Full systems retain the same check.
    if loss_absolute_error > 1e-9 and loss_error > 2e-5:
        issues.append("objective_reconstruction")
    if max(fold_errors) > 1e-10:
        issues.append("fold_equivalence")
    if not all(math.isfinite(row["normal_equation_relative_residual"]) for row in summary["diagnostics"]):
        issues.append("normal_equation_residual")
    if issues:
        raise RuntimeError(f"Solver preflight issues: {issues}")
    return {
        "passed": True,
        "stage": "solver",
        "pair": pair,
        "domain": domain,
        "records": len(manifest["items"]),
        "selected_positions": token_count,
        "map_shape": [5, ds, dt],
        "folded_shape": [ds, 5 * dt],
        "actual_feature_loss": actual_loss,
        "reported_feature_loss": reported_loss,
        "relative_loss_reconstruction_error": loss_error,
        "absolute_loss_reconstruction_error": loss_absolute_error,
        "max_fp64_fold_relative_error": max(fold_errors),
        "bf16_export_relative_error": export_relative_error,
        "diagnostics": summary["diagnostics"],
        "input_samples": [
            {key: row.get(key) for key in ["id", "prompt_length", "response_length", "preflight_cap"]}
            for row in manifest["items"]
        ],
        "unresolved_disagreements": 0,
        "manual_audit": False,
    }


def audit_eval(pair, domain):
    candidates = []
    for path in (HERE / "preflight_evaluations").glob("*/pass0.json"):
        value = read(path)
        contract = value.get("contract", {})
        if (contract.get("pair") == pair and contract.get("domain") == domain
                and contract.get("code_sha256") == sha(HERE / "evaluate.py")):
            candidates.append((path, value))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one evaluation preflight; found {len(candidates)}")
    path, value = candidates[0]
    issues = []
    if not (value.get("complete") and value.get("preflight") and len(value.get("rows", [])) == 8):
        issues.append("incomplete")
    expected_caps = [1, 16, 64, 64, 64, 64, 64, 2048]
    if [row["cap"] for row in value.get("rows", [])] != expected_caps:
        issues.append("caps")
    for row in value.get("rows", []):
        if not (0 < len(row["output_ids"]) <= row["cap"]):
            issues.append([row["id"], "output_length"])
        if not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
            issues.append([row["id"], "timer"])
        acceptance = row["acceptance_lengths"]
        if row["cap"] == 1:
            if acceptance:
                issues.append([row["id"], "cap1_acceptance"])
        elif not acceptance or not all(1 <= number <= 16 for number in acceptance):
            issues.append([row["id"], "acceptance"])
    if issues:
        raise RuntimeError(f"Evaluation preflight issues: {issues}")
    return {
        "passed": True,
        "stage": "evaluation",
        "pair": pair,
        "domain": domain,
        "records": 8,
        "caps": expected_caps,
        "output_path": str(path),
        "samples": [
            {
                "id": row["id"], "source_row_id": row["source_row_id"],
                "cap": row["cap"], "output_tokens": len(row["output_ids"]),
                "finish_reason": row["finish_reason"], "text": row["text"],
            }
            for row in value["rows"]
        ],
        "unresolved_disagreements": 0,
        "manual_audit": False,
    }


def audit_diagnostic(pair, domain):
    path = HERE / "preflight" / run_id(pair, domain) / "objective_diagnostics.json"
    value = read(path)
    issues = []
    if not (value.get("complete") and value.get("preflight")):
        issues.append("incomplete")
    for field in ["feature_loss", "fused_context_loss", "combined_iterative_objective_at_closed_form_maps"]:
        if not math.isfinite(value.get(field, math.nan)) or value[field] < 0:
            issues.append(field)
    if abs(value["feature_loss"] + value["fused_context_loss"] - value["combined_iterative_objective_at_closed_form_maps"]) > 1e-7:
        issues.append("combined_objective")
    if issues:
        raise RuntimeError(f"Objective diagnostic issues: {issues}")
    return {
        "passed": True,
        "stage": "diagnostic",
        "pair": pair,
        "domain": domain,
        "records": value["records"],
        "selected_positions": value["selected_positions"],
        "feature_loss": value["feature_loss"],
        "fused_context_loss": value["fused_context_loss"],
        "combined_objective": value["combined_iterative_objective_at_closed_form_maps"],
        "unresolved_disagreements": 0,
        "manual_audit": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["solver", "diagnostic", "evaluation"])
    parser.add_argument("--pair", required=True, choices=["T1", "T2", "T4"])
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    args = parser.parse_args()
    value = (audit_solver(args.pair, args.domain) if args.stage == "solver" else
             audit_diagnostic(args.pair, args.domain) if args.stage == "diagnostic" else
             audit_eval(args.pair, args.domain))
    destination = HERE / f"validation/{args.pair}_{args.domain}_{args.stage}_machine_audit.json"
    write(destination, value)
    print(destination)


if __name__ == "__main__":
    main()
