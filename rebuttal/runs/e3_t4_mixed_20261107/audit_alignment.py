#!/usr/bin/env python3
"""E3 stage A (CPU): machine audit of the T4 alignment memo, eligibility and the pre-registered final selection.

Adapted from dflash_matched_domain_t2_t4_20260923/audit_t4_alignment_cache.py (cache coverage + exact
recomputation of four length-stratified records) and diagnose_t4_eligibility.py (aligned prompt/response
endpoint populations), which hard-code the 16,384-record cohorts. Never releases anything.

Eligibility (the canonical capture's own requirements in collect_missing.capture()): a rollout is usable iff
  len(output_ids) >= 2, the canonical alignment did not raise, and 0 < #aligned prompt endpoints < #aligned endpoints
  (i.e. at least one eligible prompt AND one eligible response endpoint).
Final selection (pre-registered, README): the first COUNTS[domain] eligible rows in rank order among the
COUNTS[domain] selected + 16 reserve rows. If every selected row is eligible, the final selection equals the
frozen selection (identical to the T1 mixed fit's prompt IDs).

  audit_alignment.py --domain D --stage preflight
  audit_alignment.py --domain D --stage full
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

sys.path.insert(0, str(e3.T2T4))
import t4_alignment_cache as t4c  # noqa: E402

t4c.HERE = e3.HERE


def reports(domain: str, pin: str) -> list[dict]:
    out = []
    for f in sorted((HERE / "node_reports/alignment").glob(f"T4_{domain}_alignment_*.json")):
        value = e3.read(f)
        if value.get("pin") == pin and value.get("complete"):
            out.append(value)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True, choices=e3.DOMAINS)
    p.add_argument("--stage", required=True, choices=["preflight", "full"])
    a = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside the CPU-only Slurm audit job")
    e3.verify_pins()
    domain = a.domain
    folder = t4c.folder(domain)
    pin = t4c.digest(t4c.descriptor(domain))
    expected = e3.COUNTS[domain] + e3.RESERVE
    files = sorted(folder.glob("rollouts/*.json"))
    problems = []
    if len(files) != expected:
        problems.append(f"rollouts={len(files)} expected {expected}")
    found = reports(domain, pin)

    if a.stage == "preflight":
        pre = [r for r in found if r.get("preflight")]
        if len(pre) != 1 or pre[0]["snapshot_records"] != 4:
            problems.append(f"expected one 4-record preflight report for this pin, found {len(pre)}")
        rows = pre[0]["rows"] if pre else []
        for row in rows:
            if "alignment_error" in row:
                problems.append(f"preflight record {row['id']} raised {row['alignment_error']}")
                continue
            if not math.isfinite(row.get("seconds", 0.0)) or not Path(row.get("cache", "")).is_file():
                problems.append(f"preflight record {row['id']} has no readable cache entry")
                continue
            r = e3.read(folder / "rollouts" / f"{e3.stem(row['id'])}.json")
            aligned = t4c.read_cache(domain, r["full_ids"], pin)  # exact readback (payload sha re-verified)
            row["aligned_blocks"] = len(aligned["blocks"])
        result = dict(passed=not problems, stage="preflight", domain=domain, pin=pin, collection_contract=folder.name,
                      records=4, rows=rows, problems=problems, manual_audit=False)
        out = e3.node_report(f"T4_{domain}_alignment_preflight_audit.json", result)
        print(out, "PASSED" if result["passed"] else "FAILED", problems[:5], flush=True)
        raise SystemExit(0 if result["passed"] else 1)

    shards = [r for r in found if not r.get("preflight")]
    counts = {r["shard_count"] for r in shards}
    if len(counts) != 1 or sorted(r["shard_index"] for r in shards) != list(range(next(iter(counts), 0))):
        problems.append(f"shard reports incomplete or inconsistent: {[(r['shard_index'], r['shard_count']) for r in shards]}")
    errors = {e["id"]: e["alignment_error"] for r in shards for e in r.get("alignment_errors", [])}
    diagnostics, eligible = {}, {}
    finish, response_tokens, cap_hits = {}, 0, 0
    for index, f in enumerate(files):
        r = e3.read(f)
        if r.get("contract") != folder.name or r["full_ids"] != r["prompt_token_ids"] + r["output_ids"]:
            problems.append(f"rollout {f.name} contract/concatenation")
        finish[r["finish_reason"]] = finish.get(r["finish_reason"], 0) + 1
        response_tokens += len(r["output_ids"])
        cap_hits += r["finish_reason"] == "length"
        d = {"id": r["id"], "source_row_id": r["source_row_id"], "prompt_tokens": len(r["prompt_token_ids"]),
             "response_tokens": len(r["output_ids"]), "finish_reason": r["finish_reason"]}
        if r["id"] in errors:
            d["alignment_error"] = errors[r["id"]]
            ok = False
        elif not t4c.path_for(domain, r["full_ids"], pin).is_file():
            problems.append(f"missing cache for {r['id']}")
            ok = False
        else:
            aligned = t4c.read_cache(domain, r["full_ids"], pin)
            population = sorted(aligned["blocks"], key=lambda b: b["target_anchor"])
            npre = sum(b["target_anchor"] < len(r["prompt_token_ids"]) for b in population)
            d.update(aligned_blocks=len(population), aligned_prompt_blocks=npre, aligned_response_blocks=len(population) - npre)
            ok = len(r["output_ids"]) >= 2 and 0 < npre < len(population)
        eligible[r["id"]] = ok
        diagnostics[r["id"]] = d
        if index % 1024 == 0:
            print(index, "audited", flush=True)

    # Exact recomputation of four length-stratified cached records (as audit_t4_alignment_cache.py --stage full).
    from transformers import AutoTokenizer
    sys.path.insert(0, str(e3.PHASE2 / "t4/upstream"))
    from experiments.handoff_transfer.cross.alignment import aligned_blocks
    cfg = e3.read(e3.PHASE2 / "configs/T4.json")
    source = AutoTokenizer.from_pretrained(e3.ROOT / cfg["source_model"], local_files_only=True)
    target = AutoTokenizer.from_pretrained(e3.ROOT / cfg["target_model"], local_files_only=True)
    cached_files = [f for f in files if e3.read(f)["id"] not in errors]
    ranked = sorted(cached_files, key=lambda f: (len(e3.read(f)["full_ids"]), f.name))
    checks = []
    for f in [ranked[round(i * (len(ranked) - 1) / 3)] for i in range(4)] if ranked else []:
        r = e3.read(f)
        ids = r["full_ids"]
        fresh = aligned_blocks(ids, 1, source, target, candidate_positions=range(1, len(ids) - 1))
        same = fresh == t4c.read_cache(domain, ids, pin)
        checks.append({"id": r["id"], "tokens": len(ids), "alignment_sha": t4c.digest(fresh), "exact": same})
        if not same:
            problems.append(f"cached alignment differs from recomputation for {r['id']}")

    order = [row for row in e3.frozen_rows(domain)]
    final = [row["id"] for row in order if eligible.get(row["id"])][:e3.COUNTS[domain]]
    if len(final) != e3.COUNTS[domain]:
        problems.append(f"only {len(final)} eligible rows; reserve exhausted")
    selected = [row["id"] for row in order if row["role"] == "selected"]
    ineligible = [diagnostics[i] for i in diagnostics if not eligible[i]]
    tokenizer = target
    for d in ineligible:  # decoded output for the manual review
        r = e3.read(folder / "rollouts" / f"{e3.stem(d['id'])}.json")
        d["decoded_output"] = tokenizer.decode(r["output_ids"], skip_special_tokens=False)[:2000]
    result = dict(
        passed=not problems, stage="full", domain=domain, pin=pin, collection_contract=folder.name,
        records=len(files), shard_reports=len(shards), cache_missing=sum("missing cache" in x for x in problems),
        alignment_errors=errors, exact_recomputations=checks,
        eligible=sum(eligible.values()), ineligible=ineligible,
        replaced_selected_ids=[i for i in selected if not eligible.get(i)],
        reserve_ids_used=[i for i in final if i not in set(selected)],
        final_selection_ids=final, final_selection_sha256=e3.digest(final),
        final_equals_frozen_selection=final == selected,
        rollout_stats=dict(finish_reasons=finish, response_tokens=response_tokens, cap_hits=cap_hits,
                           mean_response_tokens=response_tokens / max(1, len(files))),
        problems=problems, manual_audit=False)
    out = e3.node_report(f"T4_{domain}_alignment_full_audit.json", result)
    print(out, "PASSED" if result["passed"] else "FAILED", "eligible", result["eligible"], "/", len(files),
          "replaced", len(result["replaced_selected_ids"]), problems[:5], flush=True)
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
