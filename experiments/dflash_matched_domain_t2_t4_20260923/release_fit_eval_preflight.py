#!/usr/bin/env python3
"""Record explicit manual review after a passing machine preflight audit."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["fit", "eval"])
    parser.add_argument("--pair", required=True, choices=["T2", "T4"])
    parser.add_argument("--domain", required=True, choices=["codealpaca", "chat"])
    parser.add_argument("--method", choices=["ar", "native", "mapped"])
    parser.add_argument("--manual-review-note", required=True)
    parser.add_argument("--confirm-zero-unresolved-disagreements", action="store_true")
    args = parser.parse_args()
    if not args.confirm_zero_unresolved_disagreements:
        raise RuntimeError("Manual release requires explicit zero-disagreement confirmation")
    if args.stage == "eval" and not args.method:
        raise RuntimeError("--method is required for an evaluation release")
    suffix = f"_{args.method}" if args.stage == "eval" else ""
    audit_path = HERE / f"validation/{args.pair}_{args.domain}_{args.stage}{suffix}_machine_audit.json"
    audit = json.loads(audit_path.read_text())
    if not audit.get("passed") or audit.get("issues"):
        raise RuntimeError("Machine audit has not passed cleanly")
    release = {
        "passed": True, "manual_audit": True, "contract": audit["contract"],
        "pair": args.pair, "domain": args.domain, "stage": args.stage,
        "method": args.method if args.stage == "eval" else None,
        "manual_review_note": args.manual_review_note,
        "unresolved_disagreements": 0,
        "released_at": datetime.now(timezone.utc).isoformat(),
        "machine_audit": str(audit_path),
    }
    if args.stage == "fit":
        run_id = f"{args.pair}_subsetmatched_{args.domain}_20260922_fivew"
        output = HERE / f"validation/{run_id}_release.json"
    else:
        output = HERE / f"validation/eval_{audit['contract']}_release.json"
    output.write_text(json.dumps(release, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
