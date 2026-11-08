#!/usr/bin/env python3
"""E3b stage A: T2 rollout generation and paired feature capture through the UNCHANGED paper T2 collector.

Thin wrapper around experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py (imported from its original
path, so its recorded code_sha256 is the paper's 597ef943...), which calls the unchanged
experiments/paper_expansion_20260919/collect_missing.py:capture(). This is exactly the pipeline that produced the paper's
T2 CodeAlpaca/Chat fits (E2b reproduced its collection contract 61575f88... field by field): vLLM BF16 greedy, seed 42,
TP1, 128 sequences, 8,192 batch tokens, 8,192 context, prefix cache off, 4,096-token response cap, target EOS ids;
Transformers BF16 SDPA teacher forcing of Qwen3-4B (target) and Qwen3-8B (source) over the saved target sequence at
layers [1, 9, 17, 25, 33]; T2 has identical token IDs on both sides (configs/T2.json tokenizer_contract identical_ids),
so there is NO alignment stage: the canonical 25% prompt + 25% response positions (dflash_mse25_20260914/sampling.py)
are taken directly, identical for target and source.

Module-level names rebound (nothing else):
  rpc.HERE / rpc.BASE  -> this package (outputs preflight_pair_collection/, pair_collection/, runtime_cache/; releases
                          validation/; build_contract hashes data/frozen/release_receipt.json + data/frozen/<d>_train.json)
  rpc.released_rows    -> common_e3b.frozen_rows (the 16,432 E3/T1-mixed rows: N selected + 16 reserve per domain)
  rpc.artifact_paths   -> the paper's list with the collector's own path kept at its original location
Full capture only:
  rpc.prepare          -> the paper prepare() filtered to the released final selection (first N eligible rows; README 2.3)
The paper collector's own main() restricts --domain to codealpaca/chat; the wrapper calls its generate()/run_capture()
directly (as E3 did) so that the NuminaMath share goes through the same code.

  e3b_collect.py --domain {math,codealpaca,chat} --stage {generate,capture} [--preflight]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402

sys.path.insert(0, str(c.T2T4))
import run_pair_collection as rpc  # noqa: E402  (original file; imports paper_expansion common/collect_missing/evaluate)

ORIGINAL_COLLECTOR = c.T2T4 / "run_pair_collection.py"
_paper_artifact_paths = rpc.artifact_paths
_paper_prepare = rpc.prepare


def artifact_paths(case: dict, pair: str) -> list[Path]:
    return [ORIGINAL_COLLECTOR if p == c.HERE / "run_pair_collection.py" else p
            for p in _paper_artifact_paths(case, pair)]


def bind() -> None:
    rpc.HERE = c.HERE
    rpc.BASE = c.HERE
    rpc.released_rows = c.frozen_rows
    rpc.artifact_paths = artifact_paths


def bind_final_selection(domain: str) -> dict:
    keep = c.final_ids(domain)

    def selected_prepare(pair, dom, preflight):
        case, tokenizer, prepared, contract, key, output = _paper_prepare(pair, dom, preflight)
        wanted = set(keep)
        kept = [row for row in prepared if row["id"] in wanted]
        if preflight or dom != domain or len(prepared) != c.COUNTS[dom] + c.RESERVE or [r["id"] for r in kept] != keep:
            raise RuntimeError("Final selection is not an in-order subset of the generated cohort")
        return case, tokenizer, kept, contract, key, output

    rpc.prepare = selected_prepare
    return {"final_selection_sha256": c.digest(keep),
            "excluded_ids": [r["id"] for r in c.frozen_rows(domain) if r["id"] not in set(keep)]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=c.DOMAINS)
    parser.add_argument("--stage", required=True, choices=["generate", "capture"])
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        c.guard("collection_preflight_authorized")
    else:
        c.guard("generation_authorized" if args.stage == "generate" else "capture_authorized")
    c.verify_pins()
    bind()
    if args.stage == "generate":
        rpc.generate(c.PAIR, args.domain, args.preflight)       # the full run checks rpc's own collection release
        print("E3B_COLLECT_DONE", args.domain, "generate", "preflight" if args.preflight else "full", flush=True)
        return
    info = None if args.preflight else bind_final_selection(args.domain)
    rpc.run_capture(c.PAIR, args.domain, args.preflight)
    if info is not None:
        folder = c.collection_folder(args.domain)
        summary = c.read(folder / "capture_summary.json")
        if not (summary.get("complete") and summary.get("records") == c.COUNTS[args.domain]
                and summary.get("contract") == folder.name and not summary.get("skipped")):
            raise RuntimeError(f"Capture summary inconsistent with the final selection: {summary}")
        c.node_report(f"capture/T2_{args.domain}_capture_full.json", {**info, "capture_summary": summary})
    print("E3B_COLLECT_DONE", args.domain, "capture", "preflight" if args.preflight else "full", flush=True)


if __name__ == "__main__":
    main()
