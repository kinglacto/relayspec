#!/usr/bin/env python3
"""Record the human audit and release the exact full-collection contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path: Path):
    return json.loads(path.read_text())


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True, choices=["T2", "T4"])
    parser.add_argument("--auditor", required=True)
    parser.add_argument("--note", required=True)
    args = parser.parse_args()
    report = read(HERE / f"validation/{args.pair}_preflight_machine_audit.json")
    if not report["passed"] or report["disagreements"] or report["sample_count"] != 12:
        raise RuntimeError("Machine preflight is incomplete or contains an unresolved discrepancy")
    for domain in report["domains"]:
        contract = domain["contract"]
        write(
            HERE / f"validation/pair_collection_{args.pair}_{domain['domain']}_{contract}_release.json",
            {
                "passed": True,
                "manual_audit": True,
                "contract": contract,
                "pair": args.pair,
                "domain": domain["domain"],
                "auditor": args.auditor,
                "manual_audit_note": args.note,
                "audited_preflight_records": len(domain["samples"]),
                "unresolved_disagreements": 0,
            },
        )
    report["manual_audit_complete"] = True
    report["auditor"] = args.auditor
    report["manual_audit_note"] = args.note
    write(HERE / f"validation/{args.pair}_preflight_machine_audit.json", report)
    print("RELEASED", args.pair)


if __name__ == "__main__":
    main()

