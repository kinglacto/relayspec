#!/usr/bin/env python3
"""Reconstruct the one missing T4 Chat feature pair under an explicit contract.

The released T4 target rollout contains one content token (``...``) followed by
the end-of-turn token. This bounded reconstruction preserves the frozen
16,384-row training cohorts and records its own provenance instead of silently
dismissing the missing cached pair.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "experiments/dflash_matched_domain_t2_t4_20260923"
EXPANSION = ROOT / "experiments/paper_expansion_20260919"
BAD_ID = "b38f49d865f14c2d6fb0aa2864490b3af12f3da576c1e0e845b3c625116d0477"

sys.path.insert(0, str(EXPANSION))
from common import digest, read, resolve, sha, write  # noqa: E402
from evaluate import resolve_case  # noqa: E402


def main() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("A recorded Slurm allocation is required")
    policy = read(HERE / "execution_policy.json")
    if not policy.get("fit_preflight_authorized"):
        raise RuntimeError("fit_preflight_authorized is false")

    release_paths = list((BASE / "validation").glob("pair_collection_T4_chat_*_release.json"))
    if len(release_paths) != 1:
        raise RuntimeError("Expected exactly one released T4 Chat base collection")
    release = read(release_paths[0])
    if not (release.get("passed") and release.get("manual_audit")):
        raise RuntimeError("T4 Chat base collection is not released")
    base = BASE / "pair_collection/T4/chat" / release["contract"]
    rollout_path = base / "rollouts" / f"{digest(BAD_ID)}.json"
    row = read(rollout_path)
    if row["id"] != BAD_ID or row["full_ids"] != row["prompt_token_ids"] + row["output_ids"]:
        raise RuntimeError("Short-response rollout identity or concatenation mismatch")
    if len(row["output_ids"]) != 2 or row["finish_reason"] != "stop":
        raise RuntimeError(
            f"Expected the audited one-token stopped response; got "
            f"tokens={len(row['output_ids'])}, finish_reason={row['finish_reason']!r}, "
            f"output_ids={row['output_ids'][:8]!r}"
        )

    case = resolve_case(SimpleNamespace(pair="T4", size="4b", domain=None, task="chat", method="mapped"))
    target_tok = AutoTokenizer.from_pretrained(resolve(case["tokenizer"]), local_files_only=True)
    source_tok = AutoTokenizer.from_pretrained(resolve(case["source_model"]), local_files_only=True)
    sys.path.insert(0, str(ROOT / "experiments/dflash_phase2_20260913/t4/upstream"))
    from experiments.handoff_transfer.cross.alignment import aligned_blocks

    full = row["full_ids"]
    prompt_length = len(row["prompt_token_ids"])
    aligned = aligned_blocks(full, 1, source_tok, target_tok, candidate_positions=range(1, len(full) - 1))
    population = sorted(aligned["blocks"], key=lambda block: block["target_anchor"])
    n_prompt = sum(block["target_anchor"] < prompt_length for block in population)
    if not (0 < n_prompt <= len(population)):
        raise RuntimeError("Expected a nonempty aligned prompt population")

    spec = importlib.util.spec_from_file_location(
        "quarter_sampling", ROOT / "experiments/dflash_mse25_20260914/sampling.py"
    )
    sampling = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sampling)
    hist_spec = importlib.util.spec_from_file_location(
        "historical_feature_contract", ROOT / "experiments/dflash_phase2_20260913/common.py"
    )
    historical = importlib.util.module_from_spec(hist_spec)
    hist_spec.loader.exec_module(historical)
    token_hash = historical.digest(full)
    if n_prompt == len(population):
        # This is exactly the prompt branch of the canonical nested MSE25
        # sampler. The public helper rejects an empty response span before it
        # reaches this otherwise unchanged branch.
        half_seed = int(hashlib.sha256(f"42:{token_hash}:mse50:prompt".encode()).hexdigest()[:16], 16)
        half = random.Random(half_seed).sample(list(range(n_prompt)), (n_prompt + 1) // 2)
        quarter_seed = int(hashlib.sha256(f"42:{token_hash}:mse25:prompt".encode()).hexdigest()[:16], 16)
        selected = sorted(random.Random(quarter_seed).sample(half, (n_prompt + 3) // 4))
    else:
        selected = sampling.select_positions(token_hash, n_prompt, len(population), "prompt_response")
    target_positions = [population[index]["target_anchor"] for index in selected]
    source_positions = [population[index]["source_anchor"] for index in selected]
    if not selected or len(target_positions) != len(source_positions):
        raise RuntimeError("Prompt-position selection failed")

    contract = {
        "scope": "T4_chat_missing_pair_MSE_supplement",
        "row_id": BAD_ID,
        "base_collection_contract": release["contract"],
        "base_rollout": str(rollout_path),
        "base_rollout_sha256": sha(rollout_path),
        "sampling": (
            "canonical deterministic MSE25 over all available aligned positions; "
            "this single-content-token response has no cross-tokenizer-aligned response endpoint"
        ),
        "target_positions": target_positions,
        "source_positions": source_positions,
        "source_sha256": sha(__file__),
    }
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    folder = HERE / "supplemental" / "T4" / "chat" / key
    write(folder / "contract.json", contract)
    cfg = read(ROOT / "experiments/dflash_phase2_20260913/configs/T4.json")

    for side in ["target", "source"]:
        model_path = case["target"] if side == "target" else case["source_model"]
        ids = full if side == "target" else aligned["source_ids"]
        positions = target_positions if side == "target" else source_positions
        model = AutoModelForCausalLM.from_pretrained(
            resolve(model_path), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).cuda().eval()
        with torch.inference_mode():
            output = model.model(
                input_ids=torch.tensor([ids], device="cuda"), use_cache=False,
                output_hidden_states=True, return_dict=True,
            )
            features = torch.cat(
                [output.hidden_states[index + 1][0, positions] for index in cfg[f"{side}_layers"]], -1
            ).cpu().contiguous()
        if not torch.isfinite(features).all():
            raise RuntimeError(f"Nonfinite {side} features")
        destination = folder / "features" / f"{digest(BAD_ID)}_{side}.pt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"id": BAD_ID, "features": features, "positions": positions, "fingerprint": key}, destination
        )
        del model, output, features
        torch.cuda.empty_cache()

    decoded = target_tok.decode(row["output_ids"], skip_special_tokens=True)
    audit = {
        "passed": True,
        "manual_audit": False,
        "contract": key,
        "id": BAD_ID,
        "messages": row.get("messages"),
        "decoded_output": decoded,
        "output_tokens": len(row["output_ids"]),
        "finish_reason": row["finish_reason"],
        "aligned_prompt_population": len(population),
        "sampled_prompt_positions": len(selected),
        "target_shape": list(torch.load(folder / "features" / f"{digest(BAD_ID)}_target.pt", weights_only=True)["features"].shape),
        "source_shape": list(torch.load(folder / "features" / f"{digest(BAD_ID)}_source.pt", weights_only=True)["features"].shape),
        "unresolved_disagreements": [],
    }
    write(folder / "audit.json", audit)
    write(Path("/home/yashas.kotre/spec_decode/t4_chat_short_capture_audit.json"), audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
