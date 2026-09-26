#!/usr/bin/env python3
"""Write ONE per-stage release receipt after a passed machine audit AND a manual review (CPU, local).

Never launches anything. The audit JSON is the copy pulled from
/home/yashas.kotre/spec_decode/mixed_fit_logs/. After writing a receipt:
flip the next flag in execution_policy.json (only with user authorization),
rebuild the archive with build_archive.py and copy it to Turing.

  --stage capture       audits/capture_preflight_audit.json -> validation/capture_math_<key>_release.json
                        (releases the full 5,462-record math capture)
  --stage capture_full  capture_full_audit                  -> validation/capture_math_<key>_full_release.json
                        (releases manifest building and the bounded fit)
  --stage fit           fit_preflight_audit                 -> validation/T1_subsetmixed_20260925_fivew_release.json
                        (fit_cross's own gate for the 6,144-update fit)
  --stage export        fit_full_audit                      -> validation/export_validation_<contract>_release.json
                        (releases stage (c))
  --stage final         export_audit                        -> validation/mixed_export_<sha>_release.json
                        (marks the checkpoint usable by downstream evaluation packages)
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_mixed as mx  # noqa: E402

SCOPES = {"capture": "preflight", "capture_full": "full", "fit": "preflight", "export": "full"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["capture", "capture_full", "fit", "export", "final"])
    p.add_argument("--audit", required=True, type=Path)
    p.add_argument("--auditor", required=True)
    p.add_argument("--note", required=True, help="What was manually inspected")
    a = p.parse_args()
    audit = mx.read(a.audit)
    if not audit.get("passed") or audit.get("problems"):
        raise SystemExit(f"Audit did not pass: {audit.get('problems')}")
    if a.stage in SCOPES and audit.get("scope") != SCOPES[a.stage]:
        raise SystemExit(f"Wrong audit scope {audit.get('scope')} for stage {a.stage}")
    if a.stage == "final":
        contract, name = audit["export"]["contract"], f"mixed_export_{audit['export']['overrides_sha256']}_release.json"
    else:
        contract = audit["contract"]
        name = {"capture": f"capture_math_{contract}_release.json",
                "capture_full": f"capture_math_{contract}_full_release.json",
                "fit": f"{mx.RUN_ID}_release.json",
                "export": f"export_validation_{contract}_release.json"}[a.stage]
    out = HERE / "validation" / name
    if out.exists():
        raise SystemExit(f"{out} already exists; releases are never overwritten")
    receipt = {"passed": True, "manual_audit": True, "contract": contract, "stage": a.stage,
               "audit_file": a.audit.name, "audit_sha256": mx.sha(a.audit), "auditor": a.auditor,
               "note": a.note, "released_at": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    if a.stage == "final":
        receipt["export"] = audit["export"]
        receipt["mapped_vs_ar_disagreements_reviewed"] = audit["mapped_vs_ar_disagreements_for_manual_review"]
    mx.write(out, receipt)
    print(out)


if __name__ == "__main__":
    main()
