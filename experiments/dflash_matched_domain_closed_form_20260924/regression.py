#!/usr/bin/env python3
"""Deterministic record-balanced weighted feature-only least squares."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from common import HERE, ROOT, digest, guard, read, resolve, run_id, sha, write


CONFIGS = ROOT / "experiments/dflash_phase2_20260913/configs"


def pair_record(row):
    target = torch.load(resolve(row["target_path"]), weights_only=True, mmap=True, map_location="cpu")
    source = torch.load(resolve(row["source_path"]), weights_only=True, mmap=True, map_location="cpu")
    if target["id"] != source["id"] or target["id"] != row["id"]:
        raise RuntimeError("Paired-feature identity mismatch")
    if target["fingerprint"] != source["fingerprint"]:
        raise RuntimeError("Paired-feature provenance mismatch")
    x, y = target["features"], source["features"]
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not len(x):
        raise RuntimeError("Invalid paired feature tensors")
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise RuntimeError("Nonfinite paired feature tensor")
    return x, y


def solve_stats(gram, cross, rtol):
    gram = (gram + gram.T) * 0.5
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    maximum = eigenvalues[-1].clamp_min(0)
    cutoff = rtol * maximum
    keep = eigenvalues > cutoff
    inverse = torch.where(keep, eigenvalues.reciprocal(), torch.zeros_like(eigenvalues))
    weights = ((cross @ eigenvectors) * inverse) @ eigenvectors.T
    residual = torch.linalg.vector_norm(weights @ gram - cross) / torch.linalg.vector_norm(cross).clamp_min(1e-30)
    positive = eigenvalues[keep]
    condition = float(maximum / positive[0]) if len(positive) else math.inf
    return weights, {
        "rank": int(keep.sum()),
        "dimension": len(eigenvalues),
        "cutoff": float(cutoff),
        "max_eigenvalue": float(eigenvalues[-1]),
        "min_eigenvalue": float(eigenvalues[0]),
        "smallest_retained_eigenvalue": float(positive[0]) if len(positive) else None,
        "condition_retained": condition,
        "normal_equation_relative_residual": float(residual),
    }


def objective_from_stats(weights, gram, cross, target_energy):
    value = torch.sum((weights @ gram) * weights) - 2 * torch.sum(weights * cross) + target_energy
    return float(value.clamp_min(0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--rtol", type=float, default=1e-10)
    args = parser.parse_args()
    guard("solve", args.preflight)
    manifest_path = resolve(args.manifest)
    manifest = read(manifest_path)
    if bool(manifest.get("preflight_only")) != args.preflight:
        raise RuntimeError("Manifest/preflight mode mismatch")
    if manifest.get("fraction") != 0.25 or manifest.get("segment", "prompt_response") != "prompt_response":
        raise RuntimeError("This baseline requires canonical 25% prompt+response features")
    pair = manifest["pair"]
    domain = manifest["domain"]
    config = read(CONFIGS / f"{pair}.json")
    dt = config["target_width_expected"]
    ds = config["source_width_expected"]
    contract = {
        "scope": "same_domain_closed_form_feature_only",
        "pair": pair,
        "domain": domain,
        "manifest_sha256": digest(manifest),
        "records": len(manifest["items"]),
        "fraction": 0.25,
        "segment": "prompt_response",
        "target_width": dt,
        "source_width": ds,
        "streams": 5,
        "weight": "1 / (tokens_in_record * (squared_reference_norm + 1e-6))",
        "solver": "FP64 symmetric eigendecomposition pseudoinverse",
        "rtol": args.rtol,
        "tf32": False,
        "code": {
            "regression.py": sha(__file__),
            "common.py": sha(HERE / "common.py"),
            "build_manifest.py": sha(HERE / "build_manifest.py"),
        },
    }
    key = digest(contract)
    destination = HERE / ("preflight" if args.preflight else "fits") / run_id(pair, domain)
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / "contract.json", contract)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    grams = [torch.zeros(dt, dt, dtype=torch.float64, device=device) for _ in range(5)]
    crosses = [torch.zeros(ds, dt, dtype=torch.float64, device=device) for _ in range(5)]
    target_energy = [torch.zeros((), dtype=torch.float64, device=device) for _ in range(5)]
    selected_positions = 0
    read_seconds = 0.0
    statistics_seconds = 0.0
    torch.cuda.synchronize()
    total_start = time.perf_counter()
    for index, record in enumerate(manifest["items"]):
        start = time.perf_counter()
        x_flat, y_flat = pair_record(record)
        read_seconds += time.perf_counter() - start
        if x_flat.shape[1] != 5 * dt or y_flat.shape[1] != 5 * ds:
            raise RuntimeError(f"Feature width mismatch for {record['id']}")
        count = len(x_flat)
        selected_positions += count
        start = time.perf_counter()
        for stream in range(5):
            x = x_flat[:, stream * dt:(stream + 1) * dt].to(device=device, dtype=torch.float64)
            y = y_flat[:, stream * ds:(stream + 1) * ds].to(device=device, dtype=torch.float64)
            weight = 1.0 / (count * (y.square().sum(-1) + 1e-6))
            grams[stream].addmm_(x.T, x * weight[:, None])
            crosses[stream].addmm_(y.T, x * weight[:, None])
            target_energy[stream].add_((weight * y.square().sum(-1)).sum())
        torch.cuda.synchronize()
        statistics_seconds += time.perf_counter() - start
        if (index + 1) % 128 == 0 or index + 1 == len(manifest["items"]):
            print("STATISTICS", index + 1, "/", len(manifest["items"]), flush=True)

    maps = []
    diagnostics = []
    solve_start = time.perf_counter()
    for stream in range(5):
        weights, diag = solve_stats(grams[stream], crosses[stream], args.rtol)
        if not torch.isfinite(weights).all():
            raise RuntimeError("Nonfinite closed-form map")
        raw = objective_from_stats(weights, grams[stream], crosses[stream], target_energy[stream])
        diag["record_mean_feature_loss"] = raw / len(manifest["items"])
        maps.append(weights.cpu())
        diagnostics.append(diag)
        torch.save({"W": weights.cpu(), "diagnostics": diag}, destination / f"stream_{stream}.pt")
    torch.cuda.synchronize()
    solve_seconds = time.perf_counter() - solve_start
    stacked = torch.stack(maps)
    fusion_path = resolve(config["source_draft"]) / "model.safetensors"
    fusion = load_file(str(fusion_path))["fc.weight"].double()
    if tuple(fusion.shape) != (ds, 5 * ds):
        raise RuntimeError("Frozen fusion shape mismatch")
    folded_fp64 = torch.cat([part @ weights for part, weights in zip(fusion.chunk(5, 1), stacked)], dim=1)
    folded = folded_fp64.bfloat16().contiguous()
    export = destination / "export"
    export.mkdir(exist_ok=True)
    save_file({"fc.weight": folded}, str(export / "overrides.safetensors"))
    torch.save({"maps": stacked, "fusion": fusion}, destination / "interface.pt")
    write(export / "export.json", {
        "pair": pair,
        "domain": domain,
        "kind": "fivew_closed_form_feature_only",
        "base_draft": config["source_draft"],
        "embedding_head_model": config["source_model"],
        "layers": config["target_layers"],
        "contract": key,
    })
    total_seconds = time.perf_counter() - total_start
    write(destination / "summary.json", {
        "complete": True,
        "preflight": args.preflight,
        "contract": key,
        "pair": pair,
        "domain": domain,
        "records": len(manifest["items"]),
        "selected_positions": selected_positions,
        "map_shape": list(stacked.shape),
        "folded_shape": list(folded.shape),
        "objective": "record-balanced normalized feature term only; no fused-context term",
        "dtype_statistics": "float64",
        "dtype_export": "bfloat16",
        "rtol": args.rtol,
        "diagnostics": diagnostics,
        "mean_feature_loss": sum(row["record_mean_feature_loss"] for row in diagnostics) / 5,
        "timing": {
            "cache_read_seconds": read_seconds,
            "statistic_formation_seconds": statistics_seconds,
            "solve_seconds": solve_seconds,
            "total_seconds": total_seconds,
        },
        "gpu_hours": total_seconds / 3600,
        "job_id": __import__("os").environ["SLURM_JOB_ID"],
        "gpu_name": torch.cuda.get_device_name(),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    })


if __name__ == "__main__":
    main()
