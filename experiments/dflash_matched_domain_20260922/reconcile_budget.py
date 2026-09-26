#!/usr/bin/env python3
"""Reconcile this study's completed Slurm jobs into the repository GPU ledger."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "turing_budget.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-job", type=int, default=36218)
    args = parser.parse_args()
    raw = subprocess.check_output([
        "ssh", "yashas.kotre@turing.iiit.ac.in", "sacct", "-u", "yashas.kotre",
        "-X", "-S", "2026-09-22", "-n", "-P", "-o",
        "JobIDRaw,State,ElapsedRaw,AllocTRES%100",
    ], text=True)
    budget = json.loads(LEDGER.read_text())
    recorded = {str(row["slurm_job_id"]) for row in budget["usage_records"]}
    added = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        job, state, elapsed, tres = line.split("|", 3)
        terminal_state = state.split()[0]
        if (not job.isdigit() or int(job) < args.first_job or job in recorded
                or terminal_state not in {
                    "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL",
                    "OUT_OF_MEMORY", "PREEMPTED",
                }):
            continue
        match = re.search(r"gres/gpu=(\d+)", tres)
        gpus = int(match.group(1)) if match else 0
        seconds = int(elapsed)
        minutes = math.ceil(seconds / 60) * gpus if seconds else 0
        added.append({
            "slurm_job_id": job,
            "status": terminal_state,
            "gpu_count": gpus,
            "elapsed_seconds": seconds,
            "charged_gpu_minutes": minutes,
            "charged_gpu_hours": minutes / 60,
        })
    previous_used = float(budget["used"])
    budget["usage_records"].extend(added)
    active_ids = {str(job) for row in budget["active_reservations"] for job in row.get("job_ids", [])}
    terminal = {str(row["slurm_job_id"]) for row in added}
    known_terminal = terminal | recorded
    budget["active_reservations"] = [
        row for row in budget["active_reservations"]
        if not row.get("job_ids") or not set(map(str, row["job_ids"])) <= known_terminal
    ]
    # Historical aggregate records predate the charged_gpu_hours field, so the
    # stored cumulative total is authoritative and only new rows are added.
    budget["used"] = previous_used + sum(row["charged_gpu_hours"] for row in added)
    budget["reserved_active"] = sum(
        float(row["max_gpu_hours"]) for row in budget["active_reservations"]
        if row.get("status") == "ACTIVE"
    )
    budget["remaining"] = budget["approved"] - budget["used"] - budget["reserved_active"]
    budget["max_assistant_gpus"] = 8
    budget["concurrency_policy"]["max_concurrent_gpus"] = 8
    LEDGER.write_text(json.dumps(budget, indent=2) + "\n")
    print(json.dumps({
        "added_jobs": len(added),
        "added_gpu_hours": sum(row["charged_gpu_hours"] for row in added),
        "used": budget["used"],
        "reserved": budget["reserved_active"],
        "remaining": budget["remaining"],
    }, indent=2))


if __name__ == "__main__":
    main()
