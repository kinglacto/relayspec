#!/usr/bin/env python3
"""Release the single-record T4 Chat quarantine and replacement."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-review-note", required=True)
    parser.add_argument("--confirm-zero-unresolved-disagreements", action="store_true")
    args = parser.parse_args()
    if not args.confirm_zero_unresolved_disagreements:
        raise RuntimeError("Explicit zero-disagreement confirmation required")
    eligibility = json.loads((HERE / "validation/T4_chat_alignment_eligibility_audit.json").read_text())
    repair = json.loads((HERE / "validation/T4_chat_repair_preflight_audit.json").read_text())
    if eligibility["ineligible"] != 1 or eligibility["failures"][0]["id"] != repair["bad_id"]:
        raise RuntimeError("Quarantine set is not the audited singleton")
    if not repair["passed"]:
        raise RuntimeError("Replacement preflight did not pass")
    output = HERE / "validation/T4_chat_repair_release.json"
    output.write_text(json.dumps({
        "passed": True, "manual_audit": True, "contract": repair["contract"],
        "quarantined_ids": [repair["bad_id"]],
        "replacement_ids": [repair["replacement_id"]],
        "unresolved_disagreements": 0,
        "manual_review_note": args.manual_review_note,
        "released_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
