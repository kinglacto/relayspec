#!/usr/bin/env python3
"""E3 stage A (CPU): exact memo of the canonical T4 shared-text-prefix alignment for one domain.

This is the paper's final working T4 path (dflash_matched_domain_t2_t4_20260923: build_t4_alignment_cache.py ->
audit -> capture_t4_cached.py), introduced there because serial alignment inside the GPU capture was impractical.
The computation is the UNCHANGED build_t4_alignment_cache.init()/work() (upstream aligned_blocks with
prompt_length=1 and candidate_positions=range(1, len(ids)-1)) writing through the UNCHANGED t4_alignment_cache.py
memo (gzip JSON keyed by sha256(ids, pin); write-then-readback equality). Only the orchestration around it is
package-local, because the original main() hard-codes the 16,384-record CodeAlpaca/Chat cohorts:
  * t4_alignment_cache.HERE -> this package (collection release, cache folder) -- rebound in the parent AND in
    every spawned worker (this file is re-imported as __mp_main__ there, and init_worker rebinds again);
  * preflight = 4 length-stratified rollouts (shortest, 1/3, 2/3, longest; the original used 0/5461/10922/16383);
  * full = shards by int(stem, 16) % shard_count, exactly as the original;
  * a ValueError raised by the canonical aligned_blocks for one record (e.g. lossy Unicode) is recorded instead of
    aborting the shard; such a record is ineligible under the pre-registered rule (README). Any other error aborts.
Reports go to node_reports/alignment/ (+ copy in the shared log directory). CPU only: 2 cores, no GPU.

  e3_align.py --domain D --stage preflight [--workers 2]
  e3_align.py --domain D --stage full --shard-index K --shard-count 8 [--workers 2]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

sys.path.insert(0, str(e3.T2T4))
import t4_alignment_cache as t4c  # noqa: E402
import build_t4_alignment_cache as builder  # noqa: E402  (init/work reused unchanged)

t4c.HERE = e3.HERE
builder.HERE = e3.HERE


def init_worker(pin: str, domain: str) -> None:
    t4c.HERE = e3.HERE
    builder.HERE = e3.HERE
    builder.init(pin, domain)


def run_one(name: str) -> dict:
    row = json.loads(Path(name).read_text())
    if row["full_ids"] != row["prompt_token_ids"] + row["output_ids"]:
        raise RuntimeError(f"Rollout concatenation broken: {name}")
    try:
        return builder.work(name)
    except ValueError as error:  # raised by the canonical aligned_blocks only
        return {"id": row["id"], "cached": False, "tokens": len(row["full_ids"]),
                "alignment_error": f"{type(error).__name__}: {error}"}


def length_stratified(files: list[Path], count: int = 4) -> list[Path]:
    ranked = sorted(files, key=lambda f: (len(json.loads(f.read_text())["full_ids"]), f.name))
    return [ranked[round(i * (len(ranked) - 1) / (count - 1))] for i in range(count)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True, choices=e3.DOMAINS)
    p.add_argument("--stage", required=True, choices=["preflight", "full"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    a = p.parse_args()
    e3.verify_pins()
    e3.guard("alignment_preflight_authorized" if a.stage == "preflight" else "alignment_authorized")
    if not (1 <= a.workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", "2")) and 0 <= a.shard_index < a.shard_count):
        raise RuntimeError("Invalid worker/shard request")
    if a.stage == "preflight" and a.shard_count != 1:
        raise RuntimeError("The alignment preflight is not sharded")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    folder = t4c.folder(a.domain)
    expected = e3.COUNTS[a.domain] + e3.RESERVE
    generation = e3.read(folder / "generation_summary.json")
    if not (generation.get("complete") and not generation.get("preflight") and generation.get("records") == expected
            and generation.get("contract") == folder.name):
        raise RuntimeError(f"Generation incomplete: {generation}")
    pin = t4c.digest(t4c.descriptor(a.domain))
    files = sorted(folder.glob("rollouts/*.json"))
    if len(files) != expected:
        raise RuntimeError(f"Expected {expected} rollouts, found {len(files)}")
    if a.stage == "preflight":
        files = length_stratified(files)
    else:
        e3.require_release(HERE / f"validation/{e3.PAIR}_{a.domain}_alignment_preflight_release.json", pin=pin)
        files = [f for f in files if int(f.stem, 16) % a.shard_count == a.shard_index]
    start = time.perf_counter()
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"),
                                                initializer=init_worker, initargs=(pin, a.domain)) as pool:
        for row in pool.map(run_one, map(str, files), chunksize=1):
            rows.append(row)
            if len(rows) % 128 == 0:
                print("aligned", len(rows), "/", len(files), flush=True)
    errors = [r for r in rows if "alignment_error" in r]
    report = dict(complete=True, preflight=a.stage == "preflight", domain=a.domain, pin=pin, descriptor=t4c.descriptor(a.domain),
                  collection_contract=folder.name, job_id=os.environ["SLURM_JOB_ID"], snapshot_records=len(files),
                  seconds=time.perf_counter() - start, workers=a.workers, shard_index=a.shard_index, shard_count=a.shard_count,
                  newly_computed=sum(bool(not r["cached"] and "alignment_error" not in r) for r in rows),
                  reused=sum(bool(r["cached"]) for r in rows), alignment_errors=errors,
                  builder_sha256=e3.sha(e3.T2T4 / "build_t4_alignment_cache.py"),
                  helper_sha256=e3.sha(e3.T2T4 / "t4_alignment_cache.py"), wrapper_sha256=e3.sha(__file__),
                  rows=rows if a.stage == "preflight" else None,
                  record_ids=[r["id"] for r in rows])
    tag = "preflight" if a.stage == "preflight" else f"shard{a.shard_index}of{a.shard_count}"
    out = e3.node_report(f"alignment/T4_{a.domain}_alignment_{tag}.json", report)
    print(out, "records", len(rows), "errors", len(errors), flush=True)


if __name__ == "__main__":
    main()
