#!/usr/bin/env python3
"""W2D stage A: T2 rollout generation and paired feature capture of the missing rows through the UNCHANGED paper T2
collector (experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py, imported from its original path) and
the unchanged experiments/paper_expansion_20260919/collect_missing.capture -- exactly E3b's path (e3b_collect.py).

Module-level names rebound (E3b pattern, nothing else):
  rpc.HERE / rpc.BASE  -> this package (preflight_pair_collection/, pair_collection/, runtime_cache/, validation/;
                          build_contract hashes data/frozen/release_receipt.json + data/frozen/<d>_train.json)
  rpc.released_rows    -> common_w2d.frozen_rows (the pool rows E3b did not capture, pool order)
  rpc.artifact_paths   -> the paper's list with the collector kept at its original path (as E3b)
  rpc.prepare          -> (only with --shards K > 1) the paper prepare() whose returned row list is restricted to rows
                          i % K == shard. The contract, key and folder are computed by the unchanged prepare() over ALL
                          rows first, so every shard writes into the same contract folder; rollouts and feature files are
                          per-row and resumable, so shards are disjoint and a later unsharded pass would skip them all.

  w2d_collect.py --domain {math,chat} --stage {generate,capture} [--preflight] [--shard k --shards K]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_w2d as c  # noqa: E402

sys.path.insert(0, str(c.T2T4))
import run_pair_collection as rpc  # noqa: E402

ORIGINAL_COLLECTOR = c.T2T4 / "run_pair_collection.py"
_paper_artifact_paths = rpc.artifact_paths
_paper_prepare = rpc.prepare


def artifact_paths(case: dict, pair: str) -> list[Path]:
    return [ORIGINAL_COLLECTOR if p == c.HERE / "run_pair_collection.py" else p for p in _paper_artifact_paths(case, pair)]


def bind(shard: int, shards: int) -> None:
    rpc.HERE = c.HERE
    rpc.BASE = c.HERE
    rpc.released_rows = c.frozen_rows
    rpc.artifact_paths = artifact_paths
    if shards > 1:
        def sharded_prepare(pair, dom, preflight):
            case, tokenizer, prepared, contract, key, folder = _paper_prepare(pair, dom, preflight)
            if preflight or len(prepared) != c.NEW_COUNTS[dom]:
                raise RuntimeError("sharding applies to the full cohort only")
            return case, tokenizer, prepared[shard::shards], contract, key, folder
        rpc.prepare = sharded_prepare


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=c.DOMAINS)
    parser.add_argument("--stage", required=True, choices=["generate", "capture"])
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not (0 <= args.shard < args.shards) or (args.preflight and args.shards != 1):
        raise SystemExit("bad shard arguments")
    c.guard("collection_preflight_authorized" if args.preflight else
            ("generation_authorized" if args.stage == "generate" else "capture_authorized"))
    c.verify_pins()
    bind(args.shard, args.shards)
    if args.stage == "generate":
        rpc.generate(c.PAIR, args.domain, args.preflight)       # the full run checks rpc's own collection release
    else:
        rpc.run_capture(c.PAIR, args.domain, args.preflight)    # the full run checks the same release
    tag = "preflight" if args.preflight else f"shard{args.shard}of{args.shards}"
    import os
    c.node_report(f"collect/{args.domain}_{args.stage}_{tag}.json",
                  {"domain": args.domain, "stage": args.stage, "preflight": args.preflight, "shard": args.shard,
                   "shards": args.shards, "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "done": True})
    print("W2D_COLLECT_DONE", args.domain, args.stage, tag, flush=True)


if __name__ == "__main__":
    main()
