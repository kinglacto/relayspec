#!/usr/bin/env python3
"""Stage (c) machine audit (CPU only, 2 cores; never releases).

Combines audits/export_record.json (exact BF16 export audit) with the bounded
decode smoke in preflight_eval/: for each task, the mapped run must load the
recorded export (checkpoint sha256 in its contract), finish all four capped
prompts with valid lengths/finish reasons, and is compared token-for-token
with the target-only AR smoke. Greedy speculative decoding should reproduce
AR; any BF16 near-tie disagreement is listed for manual review.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_mixed as mx  # noqa: E402

LOGS = Path("/home/yashas.kotre/spec_decode/mixed_fit_logs")
TASKS = ("math", "chat")


def main() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside the CPU-only Slurm audit job")
    mx.verify_pins()
    record = mx.read(HERE / "audits/export_record.json")
    problems = [] if record["passed"] else list(record["problems"])
    runs = {}
    for part in sorted((HERE / "preflight_eval").glob("*/part0.json")):
        value = mx.read(part)
        c = value["contract"]
        task = next((t for t in TASKS if c["case"]["eval"].endswith(f"{t}_confirmation.json")), None)
        if task is None or not c.get("timing_smoke"):
            continue
        runs.setdefault((task, c["method"]), []).append((part, value))
    comparisons = {}
    for task in TASKS:
        present = True
        for method in ("mapped", "ar"):
            if len(runs.get((task, method), [])) != 1:
                problems.append(f"expected one {method} smoke for {task}; found {len(runs.get((task, method), []))}")
                present = False
        if not present:
            continue
        (mp, mapped), (_, ar) = runs[(task, "mapped")][0], runs[(task, "ar")][0]
        if mapped["contract"]["checkpoint_sha"] != record["overrides_sha256"]:
            problems.append(f"{task}: mapped smoke did not load the recorded export")
        for value, name in ((mapped, "mapped"), (ar, "ar")):
            if not value.get("complete") or len(value["rows"]) != 4:
                problems.append(f"{task}/{name}: smoke incomplete")
            for row in value["rows"]:
                if not (0 < len(row["output_ids"]) <= row["cap"]) or row["finish_reason"] not in ("stop", "length"):
                    problems.append(f"{task}/{name}/{row['id']}: invalid output length or finish")
        by_id = {r["id"]: r for r in ar["rows"]}
        rows = []
        for r in mapped["rows"]:
            a = by_id.get(r["id"])
            rows.append({"id": r["id"], "cap": r["cap"], "mapped_tokens": len(r["output_ids"]),
                         "identical_to_ar": a is not None and a["output_ids"] == r["output_ids"],
                         "mean_acceptance": (sum(r["acceptance_lengths"]) / len(r["acceptance_lengths"])
                                             if r.get("acceptance_lengths") else None),
                         "mapped_text": r["text"][:300], "ar_text": (a or {}).get("text", "")[:300]})
        comparisons[task] = {"mapped_part": str(mp), "rows": rows}
    disagreements = [f"{t}/{r['id']}" for t, v in comparisons.items() for r in v["rows"] if not r["identical_to_ar"]]
    audit = {
        "passed": not problems,
        "problems": problems,
        "export": {k: record[k] for k in ("export_path_node08", "export_path_repo_relative", "overrides_sha256",
                                          "contract", "final_loss", "training_gpu_hours")},
        "smoke_comparisons": comparisons,
        "mapped_vs_ar_disagreements_for_manual_review": disagreements,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    out = HERE / "audits/export_audit.json"
    mx.write(out, audit)
    LOGS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, LOGS / f"export_audit_{os.environ.get('SLURM_JOB_ID')}.json")
    print(out, "PASSED" if not problems else problems, "disagreements:", disagreements, flush=True)
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
