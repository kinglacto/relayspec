#!/usr/bin/env python3
"""E3b stage A2 (CPU, 2 cores): machine audit of the complete generation of all three domains and the pre-registered
final selection. Never releases.

Per domain: generation summary complete with N+16 records under the released collection contract; exactly N+16 rollout
files whose stems are the frozen rows; every rollout carries the contract key, the frozen row's Qwen prompt IDs,
full_ids = prompt + output, 0 < output <= 4,096, finish_reason stop|length (length only at the cap).
Eligibility (README 2.3, fixed in advance): a rollout is INELIGIBLE iff len(output_ids) < 2, the only condition under
which the canonical T2 capture (collect_missing.capture) refuses a training record. Final selection = the first N
eligible rows in rank order among the N selected + 16 reserve rows (common_e3b.final_selection). Reports the replaced
selected IDs, reserves used, decoded ineligible outputs, 12 length-stratified decoded samples, response-length and cap
statistics. Writes node_reports/eligibility_audit.json (+ log copy).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402


def sampled(size: int, count: int) -> list[int]:
    return list(range(size)) if size <= count else sorted({round(i * (size - 1) / (count - 1)) for i in range(count)})


def audit_domain(d: str, tok) -> dict:
    folder = c.collection_folder(d)
    key = folder.name
    rows = c.frozen_rows(d)
    problems = []
    if c.digest(c.read(folder / "contract.json")) != key:
        problems.append("contract digest differs from folder name")
    gen = c.read(folder / "generation_summary.json")
    if not (gen.get("complete") and not gen.get("preflight") and gen.get("records") == len(rows) and gen.get("contract") == key):
        problems.append(f"generation summary {gen}")
    files = sorted(p.stem for p in (folder / "rollouts").glob("*.json"))
    if files != sorted(c.stem(r["id"]) for r in rows):
        problems.append(f"rollout files are not exactly the frozen rows ({len(files)} files)")
    ineligible, meta = [], []
    for r in rows:
        path = folder / "rollouts" / f"{c.stem(r['id'])}.json"
        if not path.is_file():
            continue
        x = c.read(path)
        out = x["output_ids"]
        if x.get("contract") != key or x["prompt_token_ids"] != r["prompt_token_ids_by_family"]["qwen"]:
            problems.append(f"{r['id']}: contract or prompt differs")
        if x["full_ids"] != x["prompt_token_ids"] + out or not 0 < len(out) <= 4096:
            problems.append(f"{r['id']}: full_ids or output length")
        if x["finish_reason"] not in ("stop", "length") or (x["finish_reason"] == "length" and len(out) != 4096):
            problems.append(f"{r['id']}: finish contract")
        if len(out) < 2:
            ineligible.append({"id": r["id"], "role": r["role"], "output_tokens": len(out), "finish_reason": x["finish_reason"],
                               "decoded_output": tok.decode(out, skip_special_tokens=False)})
        meta.append((len(out), r["id"], r["role"], x))
    order = [r["id"] for r in rows]
    bad = {x["id"] for x in ineligible}
    try:
        final = c.final_selection(order, bad, c.COUNTS[d])
    except RuntimeError as error:
        final = []
        problems.append(str(error))
    selected = order[:c.COUNTS[d]]
    sel_meta = sorted((m for m in meta if m[2] == "selected"), key=lambda m: (m[0], m[1]))
    decoded = []
    for i in sampled(len(sel_meta), 12):
        n, rid, _, x = sel_meta[i]
        decoded.append({"id": rid, "source_row_id": x["source_row_id"], "prompt": x["messages"][0]["content"][:1500],
                        "output_tokens": n, "finish_reason": x["finish_reason"],
                        "decoded_output": tok.decode(x["output_ids"], skip_special_tokens=True)[:3000]})
    lengths = [m[0] for m in meta]
    return {"domain": d, "contract": key, "rollouts": len(files), "final_selection_ids": final,
            "final_selection_sha256": c.digest(final) if final else None,
            "final_equals_t1_mixed_selection": final == selected,
            "replaced_selected_ids": [i for i in selected if i in bad], "reserve_ids_used": [i for i in final if i not in set(selected)],
            "ineligible": ineligible, "response_tokens_total": sum(lengths),
            "response_tokens_mean": round(sum(lengths) / max(1, len(lengths)), 1),
            "cap_hits": sum(m[3]["finish_reason"] == "length" for m in meta), "decoded_samples": decoded,
            "problems": problems[:200], "problem_count": len(problems)}


def main() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside the CPU-only Slurm audit job")
    c.verify_pins()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(c.ROOT / c.QWEN_TOKENIZER, local_files_only=True)
    report = {"pair": c.PAIR, "rule": "ineligible iff len(output_ids) < 2; final = first N eligible rows in rank order",
              "cases": [audit_domain(d, tok) for d in c.DOMAINS]}
    report["problems"] = [f"{x['domain']}: {p}" for x in report["cases"] for p in x["problems"][:50]]
    report["passed"] = not report["problems"]
    out = c.node_report("eligibility_audit.json", report)
    print(out, "PASSED" if report["passed"] else "FAILED", report["problems"][:5],
          {x["domain"]: (len(x["ineligible"]), x["final_equals_t1_mixed_selection"]) for x in report["cases"]}, flush=True)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
