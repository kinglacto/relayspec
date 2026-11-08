#!/usr/bin/env python3
"""E3 stage A: T4 rollout generation and paired feature capture through the UNCHANGED canonical T4 collector.

Thin wrapper around experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py (imported from its
original path, so its recorded code_sha256 is the paper's), which itself calls the unchanged
experiments/paper_expansion_20260919/collect_missing.py:capture(). Generation settings, capture code, layers,
positions and alignment are therefore the paper's T4 recipe: vLLM BF16 greedy, seed 42, TP1, 128 sequences,
8,192 batch tokens, 8,192 context, prefix cache off, 4,096-token response cap; Transformers BF16 SDPA teacher
forcing of Llama-3.1-8B (target) and Qwen3-4B (source); canonical shared-text-prefix alignment and the canonical
25% prompt+response sampler over eligible aligned endpoints.

Module-level names rebound (nothing else):
  rpc.HERE / rpc.BASE  -> this package (outputs: preflight_pair_collection/, pair_collection/, runtime_cache/;
                          releases: validation/; build_contract hashes data/frozen/release_receipt.json and
                          data/frozen/<domain>_train.json of THIS package)
  rpc.released_rows    -> common_e3.frozen_rows (the E3 rows of one domain, N selected + 16 reserve, rank order)
  rpc.LLAMA_DATE       -> per-domain date that reproduces each paper single-domain fit's prompt rendering
                          (math "26 Jul 2024" = template default used by the NuminaMath fits; code/chat "22 Sep 2026")
  rpc.artifact_paths   -> the paper's list, with the collector's own path kept at its original location
                          (rpc pins HERE/run_pair_collection.py; HERE now points here)
Full capture only (the paper's final working T4 path, capture_t4_cached.py):
  alignment.aligned_blocks -> exact memo reader (t4_alignment_cache.read_cache) after the audited cache release
  rpc.prepare              -> the paper prepare() filtered to the released final selection (first N eligible rows)

  e3_collect.py --domain {math,codealpaca,chat} --stage {generate,capture} [--preflight]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

sys.path.insert(0, str(e3.T2T4))
import run_pair_collection as rpc  # noqa: E402  (original file; imports paper_expansion common/collect_missing/evaluate)
import t4_alignment_cache as t4c  # noqa: E402

ORIGINAL_COLLECTOR = e3.T2T4 / "run_pair_collection.py"
_paper_artifact_paths = rpc.artifact_paths
_paper_prepare = rpc.prepare


def artifact_paths(case: dict, pair: str) -> list[Path]:
    return [ORIGINAL_COLLECTOR if p == e3.HERE / "run_pair_collection.py" else p
            for p in _paper_artifact_paths(case, pair)]


def bind(domain: str) -> None:
    rpc.HERE = e3.HERE
    rpc.BASE = e3.HERE
    rpc.released_rows = e3.frozen_rows
    rpc.LLAMA_DATE = e3.LLAMA_DATE[domain]
    rpc.artifact_paths = artifact_paths
    t4c.HERE = e3.HERE


def bind_cached_capture(domain: str) -> dict:
    """capture_t4_cached.py semantics: exact cached alignment + released selection filter."""
    release = e3.alignment_full_release(domain)
    pin = t4c.digest(t4c.descriptor(domain))
    folder = t4c.folder(domain)
    if release.get("pin") != pin or release.get("collection_contract") != folder.name:
        raise RuntimeError("Alignment release does not match the current cache pin / collection contract")
    keep = e3.final_ids(domain)
    sys.path.insert(0, str(e3.PHASE2 / "t4/upstream"))
    from experiments.handoff_transfer.cross import alignment

    def cached(ids, prompt_length, source_tokenizer, target_tokenizer, block_size=16, candidate_positions=None):
        assert prompt_length == 1 and list(candidate_positions) == list(range(1, len(ids) - 1))
        return t4c.read_cache(domain, ids, pin)

    alignment.aligned_blocks = cached

    def selected_prepare(pair, dom, preflight):
        case, tokenizer, prepared, contract, key, output = _paper_prepare(pair, dom, preflight)
        wanted = set(keep)
        kept = [row for row in prepared if row["id"] in wanted]
        if preflight or len(prepared) != e3.COUNTS[dom] + e3.RESERVE or [r["id"] for r in kept] != keep:
            raise RuntimeError("Final selection is not an in-order subset of the generated cohort")
        return case, tokenizer, kept, contract, key, output

    rpc.prepare = selected_prepare
    return {"pin": pin, "collection_contract": folder.name, "final_selection_sha256": e3.digest(keep),
            "excluded_ids": [r["id"] for r in e3.frozen_rows(domain) if r["id"] not in set(keep)]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=e3.DOMAINS)
    parser.add_argument("--stage", required=True, choices=["generate", "capture"])
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    e3.verify_pins()
    if args.preflight:
        e3.guard("collection_preflight_authorized")
    else:
        e3.guard("generation_authorized" if args.stage == "generate" else "capture_authorized")
    bind(args.domain)
    if args.stage == "generate":
        rpc.generate(e3.PAIR, args.domain, args.preflight)  # full run checks rpc's own collection release
        return
    info = None if args.preflight else bind_cached_capture(args.domain)
    rpc.run_capture(e3.PAIR, args.domain, args.preflight)
    if info is not None:
        folder = e3.collection_folder(args.domain)
        summary = e3.read(folder / "capture_summary.json")
        if not (summary.get("complete") and summary.get("records") == e3.COUNTS[args.domain]
                and summary.get("contract") == folder.name and not summary.get("skipped")):
            raise RuntimeError(f"Capture summary inconsistent with the final selection: {summary}")
        e3.node_report(f"capture/T4_{args.domain}_capture_full.json", {**info, "capture_summary": summary})
    print("E3_COLLECT_DONE", args.domain, args.stage, "preflight" if args.preflight else "full", flush=True)


if __name__ == "__main__":
    main()
