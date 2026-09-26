#!/usr/bin/env python3
"""Measure feature and frozen-fusion context loss for a solved interface."""

from __future__ import annotations

import argparse
import time

import torch
from safetensors.torch import load_file

from common import HERE, ROOT, guard, read, resolve, run_id, write
from regression import pair_record


def relative_mse(left, right):
    return (left - right).square().sum(-1) / (right.square().sum(-1) + 1e-6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    guard("solve", args.preflight)
    manifest = read(resolve(args.manifest))
    if bool(manifest.get("preflight_only")) != args.preflight:
        raise RuntimeError("Manifest/preflight mode mismatch")
    pair, domain = manifest["pair"], manifest["domain"]
    config = read(ROOT / f"experiments/dflash_phase2_20260913/configs/{pair}.json")
    dt, ds = config["target_width_expected"], config["source_width_expected"]
    folder = HERE / ("preflight" if args.preflight else "fits") / run_id(pair, domain)
    interface = torch.load(folder / "interface.pt", weights_only=True, mmap=True, map_location="cpu")
    maps = interface["maps"].cuda().float()
    fusion = interface["fusion"].cuda().float()
    draft_weights = load_file(str(resolve(config["source_draft"]) / "model.safetensors"))
    gain = draft_weights["hidden_norm.weight"].cuda().float()
    epsilon = read(resolve(config["source_draft"]) / "config.json")["rms_norm_eps"]

    def norm(value):
        return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + epsilon) * gain

    feature_sum = 0.0
    context_sum = 0.0
    positions = 0
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        for index, row in enumerate(manifest["items"]):
            x, y = pair_record(row)
            x = x.cuda().float().reshape(len(x), 5, dt)
            y = y.cuda().float().reshape(len(y), 5, ds)
            mapped = torch.einsum("nid,iod->nio", x, maps)
            feature_sum += float(relative_mse(mapped, y).mean(-1).mean())
            mapped_context = norm(mapped.reshape(len(x), 5 * ds) @ fusion.T)
            reference_context = norm(y.reshape(len(y), 5 * ds) @ fusion.T)
            context_sum += float(relative_mse(mapped_context, reference_context).mean())
            positions += len(x)
            if (index + 1) % 128 == 0 or index + 1 == len(manifest["items"]):
                print("DIAGNOSTIC", index + 1, "/", len(manifest["items"]), flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    result = {
        "complete": True,
        "preflight": args.preflight,
        "pair": pair,
        "domain": domain,
        "solver_contract": read(folder / "summary.json")["contract"],
        "records": len(manifest["items"]),
        "selected_positions": positions,
        "feature_loss": feature_sum / len(manifest["items"]),
        "fused_context_loss": context_sum / len(manifest["items"]),
        "combined_iterative_objective_at_closed_form_maps": (feature_sum + context_sum) / len(manifest["items"]),
        "calculation_dtype": "float32, matching iterative Reconstruction.forward",
        "seconds": seconds,
        "gpu_hours": seconds / 3600,
        "job_id": __import__("os").environ["SLURM_JOB_ID"],
        "gpu_name": torch.cuda.get_device_name(),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }
    write(folder / "objective_diagnostics.json", result)


if __name__ == "__main__":
    main()
