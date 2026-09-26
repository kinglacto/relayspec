#!/usr/bin/env python3
"""Stage (a): paired T1 feature capture for the selected 5,462 NuminaMath rollouts.

Thin wrapper. The feature capture itself is the UNCHANGED audited cross-transfer
path `capture()` in experiments/paper_expansion_20260919/collect_missing.py,
called exactly as dflash_matched_domain_20260922/run_collection.py calls it
(scope "T1", Transformers BF16 SDPA, target Qwen3-8B then source Qwen3-4B,
canonical dflash_mse25_20260914 25% prompt+response positions from the
historical token hash, five layer slices [1,9,17,25,33] concatenated). Records
are therefore byte-format identical to the matched-domain CodeAlpaca/Chat
records: {id, features[BF16 N x 20480|12800], positions, fingerprint}.

The only differences from run_collection.py are input/output locations:
  * no rollout generation exists here. The saved historical T1 trajectories
    (phase2_shared_audit/T1/tokens/<id>.json: full_ids + prompt_length) are
    IMPORTED into rollouts/<stem>.json with the fields capture() reads, after
    verifying the pinned file sha256, the historical token hash, the pinned
    prompt IDs and the runtime non-thinking chat template;
  * outputs go to this package: preflight_collection/math/<key>/ (bounded) or
    collection/math/<key>/ (full, requires validation/capture_math_<key>_release.json).

Usage (inside a Slurm allocation only):
  capture_math.py --preflight      # six length-stratified records
  capture_math.py                  # all 5,462 selected records (resumable: skips finished tensors)
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_mixed as mx  # noqa: E402

mx.verify_pins()
sys.path.insert(0, str(mx.EXPANSION))
from common import digest, read, resolve, sha, write  # noqa: E402  (paper_expansion_20260919/common.py)
from evaluate import resolve_case  # noqa: E402
from collect_missing import capture  # noqa: E402

ROOT = mx.ROOT


def historical_digest():
    path = ROOT / "experiments/dflash_phase2_20260913/common.py"
    spec = importlib.util.spec_from_file_location("historical_feature_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.digest


def preflight_rows(rows: list[dict]) -> list[dict]:
    """Shortest, quartiles, longest and one 4,096-cap trajectory."""
    ranked = sorted(rows, key=lambda r: (r["length"], r["id"]))
    n = len(ranked)
    picks = [ranked[i] for i in (0, n // 4, n // 2, 3 * n // 4, n - 1)]
    cap = next(r for r in ranked if r["response_length"] == 4096 and r not in picks)
    return picks + [cap]


def build_contract(case: dict, rows: list[dict]) -> dict:
    # Same artifact set and fields as dflash_matched_domain_20260922/run_collection.build_contract.
    artifacts = [
        resolve(case["target"]) / "config.json",
        resolve(case["tokenizer"]) / "tokenizer_config.json",
        resolve(case["draft"]) / "config.json",
        ROOT / "experiments/dflash_phase2_20260913/configs/T1.json",
        ROOT / "experiments/dflash_transformers_20260912/upstream/dflash/model.py",
        ROOT / "experiments/dflash_mse25_20260914/sampling.py",
        ROOT / "experiments/dflash_phase2_20260913/common.py",
        mx.EXPANSION / "collect_missing.py",
    ]
    for name in ["tokenizer.json", "vocab.json", "merges.txt", "special_tokens_map.json"]:
        path = resolve(case["tokenizer"]) / name
        if path.is_file():
            artifacts.append(path)
    for field in ["target", "source_model"]:
        directory = resolve(case[field])
        artifacts.extend(directory.glob("*.safetensors"))
        for name in ["config.json", "model.safetensors.index.json"]:
            path = directory / name
            if path.is_file():
                artifacts.append(path)
    return {
        "scope": "T1_mixed_math_20260925",
        "pair": "T1",
        "domain": "math",
        "case": case,
        "selection_sha256": sha(HERE / "data/selection.json"),
        "math_cohort": str(mx.MATH_COHORT),
        "math_cohort_sha256": mx.MATH_COHORT_SHA256,
        "artifacts": {str(path): sha(path) for path in artifacts},
        "selected_ids_sha256": digest([row["id"] for row in rows]),
        "selected_count": len(rows),
        "response_cap": 4096,
        "seed": 42,
        "code_sha256": sha(__file__),
        "upstream_collector_sha256": sha(mx.EXPANSION / "collect_missing.py"),
        "versions": {name: importlib.metadata.version(name) for name in ["torch", "transformers", "vllm", "peft"]},
        "generator": "Imported historical T1 Phase 2 NuminaMath rollouts (Qwen3-8B target, greedy, non-thinking, cap 4096); no new generation",
        "capture_backend": "Transformers BF16 SDPA; paired target/source teacher-forced passes",
        "position_sampling": "Canonical dflash_mse25_20260914 prompt_response 25% selection",
    }


def import_rollouts(rows, tokenizer, stops, folder: Path, key: str) -> dict:
    token_hash = historical_digest()
    stats = {"imported": 0, "already_present": 0, "stop": 0, "length": 0, "anomalous_unterminated_below_cap": []}
    for row in rows:
        dest = folder / "rollouts" / f"{digest(row['id'])}.json"
        source = Path(row["tokens_file"])  # shared home path, deliberately not remapped by resolve()
        if sha(source) != row["tokens_file_sha256"]:
            raise RuntimeError(f"Saved trajectory changed: {source}")
        saved = read(source)
        full, prompt_length = saved["full_ids"], saved["prompt_length"]
        if token_hash(full) != row["token_hash"] or len(full) != row["length"]:
            raise RuntimeError(f"Historical token hash/length mismatch for {row['id']}")
        if prompt_length != row["prompt_length"] or full[:prompt_length] != row["prompt_token_ids"]:
            raise RuntimeError(f"Prompt IDs disagree with the pinned prompt manifest for {row['id']}")
        rendered = tokenizer.apply_chat_template(row["messages"], tokenize=True, return_dict=False,
                                                 add_generation_prompt=True, enable_thinking=False)
        if rendered != row["prompt_token_ids"]:
            raise RuntimeError(f"Runtime non-thinking template disagrees for {row['id']}")
        output = full[prompt_length:]
        if len(output) < 2 or len(output) > 4096 or len(full) > 8192:
            raise RuntimeError(f"Trajectory violates the 4,096-token response contract: {row['id']}")
        finish = "stop" if output[-1] in stops else "length"
        stats[finish] += 1
        if finish == "length" and len(output) != 4096:
            stats["anomalous_unterminated_below_cap"].append(row["id"])
        record = {
            "id": row["id"], "source_row_id": row["source_row_id"], "messages": row["messages"],
            "prompt_token_ids": row["prompt_token_ids"], "output_ids": output, "full_ids": full,
            "finish_reason": finish, "finish_reason_source": "derived: final token vs target generation_config eos ids",
            "stop_reason": None, "contract": key, "token_hash": row["token_hash"],
            "imported_from": str(source), "imported_sha256": row["tokens_file_sha256"],
        }
        if dest.exists():
            old = read(dest)
            if old["contract"] != key or old["full_ids"] != full or old["prompt_token_ids"] != row["prompt_token_ids"]:
                raise RuntimeError(f"Stale imported rollout {dest}")
            stats["already_present"] += 1
            continue
        write(dest, record)
        stats["imported"] += 1
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    mx.guard("capture_preflight_authorized" if args.preflight else "capture_authorized")
    if sha(mx.MATH_COHORT) != mx.MATH_COHORT_SHA256:
        raise RuntimeError("Canonical T1 cohort manifest changed")
    rows = mx.selection()["domains"]["math"]["rows"]
    if any("tokens_file_sha256" not in r for r in rows):
        raise RuntimeError("Selected math trajectories are not sha256-pinned")
    case = resolve_case(SimpleNamespace(pair="T1", size="4b", domain=None, task="chat", method="mapped"))
    from transformers import AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(resolve(case["tokenizer"]), local_files_only=True)
    stops = GenerationConfig.from_pretrained(resolve(case["target"]), local_files_only=True).eos_token_id
    stops = set(stops if isinstance(stops, list) else [stops])
    contract = build_contract(case, rows)
    key = digest(contract)
    folder = HERE / ("preflight_collection" if args.preflight else "collection") / "math" / key
    if not args.preflight:
        mx.require_release(f"capture_math_{key}_release.json", key)
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "contract.json", contract)
    chosen = preflight_rows(rows) if args.preflight else rows
    stats = import_rollouts(chosen, tokenizer, stops, folder, key)
    write(folder / "import_summary.json", {**stats, "records": len(chosen), "contract": key,
                                           "preflight": args.preflight, "gpu_job_id": os.environ.get("SLURM_JOB_ID")})
    print("IMPORTED", {k: (v if not isinstance(v, list) else len(v)) for k, v in stats.items()}, flush=True)
    prepared = [{"id": r["id"], "source_row_id": r["source_row_id"], "messages": r["messages"],
                 "prompt_token_ids": r["prompt_token_ids"]} for r in chosen]
    capture(SimpleNamespace(scope="T1", preflight=args.preflight), case, tokenizer, prepared, folder, key)
    print("CAPTURE_COMPLETE", key, len(prepared), flush=True)


if __name__ == "__main__":
    main()
