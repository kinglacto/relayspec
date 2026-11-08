#!/usr/bin/env python3
"""E3: write ONE manual release receipt after a passed machine audit AND a human review (CPU, local; launches nothing).

The audit JSON is a copy fetched from /home/yashas.kotre/spec_decode/rebuttal/logs/e3/ into sources/node_fetch/
(sources/ is never shipped in the code bundle). Receipts are written to validation/ and are never overwritten.
After writing a receipt: rebuild the code bundle (with --package for this package), copy it to Turing, and flip the
next stage flag in execution_policy.json only with explicit user authorization.

  --stage selection                                  data/ (local)              -> validation/selection_release.json
  --stage collection          --audit collection_preflight_audit*.json       -> validation/pair_collection_T4_<d>_<key>_release.json x3
                                                                                 (run_pair_collection's own full-generation gate)
  --stage alignment_preflight --domain D --audit T4_<d>_alignment_preflight_audit*.json -> validation/T4_<d>_alignment_preflight_release.json
  --stage alignment_full      --domain D --audit T4_<d>_alignment_full_audit*.json      -> validation/T4_<d>_alignment_full_release.json
                                                                                 (pins the final selection used by capture)
  --stage collection_full     --audit collection_full_audit*.json            -> validation/collection_full_release.json
  --stage fit                 --audit fit_preflight_audit*.json              -> validation/T4_subsetmixed_20261107_fivew_release.json
                                                                                 (fit_cross's own gate for the 6,144-update fit)
  --stage export              --audit fit_full_audit*.json                   -> validation/export_release.json
Evaluation releases are staged by audit_eval_preflights.py (E2a pattern).
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402


def emit(path: Path, value: dict) -> None:
    if path.exists():
        raise SystemExit(f"{path} already exists; releases are never overwritten")
    e3.write(path, value)
    print(path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["selection", "collection", "alignment_preflight", "alignment_full",
                                                      "collection_full", "fit", "export"])
    p.add_argument("--domain", choices=e3.DOMAINS)
    p.add_argument("--audit", type=Path)
    p.add_argument("--auditor", required=True)
    p.add_argument("--note", required=True, help="What was manually inspected")
    p.add_argument("--confirm-zero-unresolved-disagreements", action="store_true")
    a = p.parse_args()
    if not a.confirm_zero_unresolved_disagreements:
        raise SystemExit("Manual release requires --confirm-zero-unresolved-disagreements")
    base = {"passed": True, "manual_audit": True, "unresolved_disagreements": 0, "pair": e3.PAIR, "stage": a.stage,
            "auditor": a.auditor, "manual_review_note": a.note,
            "released_at": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    if a.stage == "selection":
        receipt = HERE / "data/frozen/release_receipt.json"
        e3.selection()  # refuses a changed selection.json
        report = e3.read(HERE / "data/decontamination_report.json")
        if not report.get("passed") or any(report["selected_hits"].values()):
            raise SystemExit("Decontamination report did not pass")
        emit(HERE / "validation/selection_release.json", {
            **base, "frozen_receipt_sha256": e3.sha(receipt), "selection_sha256": e3.sha(HERE / "data/selection.json"),
            "decontamination_report_sha256": e3.sha(HERE / "data/decontamination_report.json")})
        return
    if not a.audit:
        raise SystemExit("--audit is required for this stage")
    audit = e3.read(a.audit)
    base.update(audit_file=a.audit.name, audit_sha256=e3.sha(a.audit))
    if not audit.get("passed") or audit.get("problems") or audit.get("disagreements") or audit.get("unresolved_disagreements"):
        raise SystemExit("Machine audit did not pass cleanly")
    if a.stage == "collection":
        if audit.get("sample_count") != 18 or [d["domain"] for d in audit["domains"]] != list(e3.DOMAINS):
            raise SystemExit("Collection preflight audit must cover 6 records x 3 domains")
        for d in audit["domains"]:
            emit(HERE / f"validation/pair_collection_{e3.PAIR}_{d['domain']}_{d['contract']}_release.json",
                 {**base, "contract": d["contract"], "domain": d["domain"], "audited_preflight_records": len(d["samples"]),
                  "manual_audit_note": a.note})
        return
    if a.stage in ("alignment_preflight", "alignment_full"):
        if not a.domain or audit.get("domain") != a.domain or audit.get("stage") != a.stage.split("_")[1]:
            raise SystemExit("Audit domain/stage mismatch")
        out = HERE / f"validation/{e3.PAIR}_{a.domain}_{a.stage}_release.json"
        value = {**base, "domain": a.domain, "pin": audit["pin"], "collection_contract": audit["collection_contract"],
                 "records": audit["records"]}
        if a.stage == "alignment_full":
            frozen = e3.frozen_rows(a.domain)
            bad = {x["id"] for x in audit["ineligible"]}
            rule = [r["id"] for r in frozen if r["id"] not in bad][:e3.COUNTS[a.domain]]
            if audit["final_selection_ids"] != rule or e3.digest(rule) != audit["final_selection_sha256"]:
                raise SystemExit("Final selection does not follow the pre-registered rule")
            value.update(final_selection_ids=rule, final_selection_sha256=e3.digest(rule),
                         replaced_selected_ids=audit["replaced_selected_ids"], reserve_ids_used=audit["reserve_ids_used"],
                         ineligible=[{k: x[k] for k in x if k != "decoded_output"} for x in audit["ineligible"]],
                         exact_recomputations=audit["exact_recomputations"])
        emit(out, value)
        return
    if a.stage == "collection_full":
        cases = {c["domain"]: c for c in audit["cases"]}
        if sorted(cases) != sorted(e3.DOMAINS):
            raise SystemExit("Full collection audit must cover all three domains")
        for d in e3.DOMAINS:
            if cases[d]["final_selection_sha256"] != e3.alignment_full_release(d)["final_selection_sha256"]:
                raise SystemExit(f"{d}: audited final selection differs from the alignment release")
        emit(HERE / "validation/collection_full_release.json", {
            **base, "collection_contracts": {d: cases[d]["contract"] for d in e3.DOMAINS},
            "final_selection_sha256": {d: cases[d]["final_selection_sha256"] for d in e3.DOMAINS}})
        return
    if a.stage == "fit":
        if audit.get("scope") != "preflight":
            raise SystemExit("Fit release requires the preflight audit")
        emit(HERE / f"validation/{e3.RUN_ID}_release.json", {**base, "contract": audit["contract"]})
        return
    if audit.get("scope") != "full":
        raise SystemExit("Export release requires the full fit audit")
    fit = e3.read(HERE / f"validation/{e3.RUN_ID}_release.json")
    if fit["contract"] != audit["contract"]:
        raise SystemExit("Full fit contract differs from the released preflight contract")
    emit(HERE / "validation/export_release.json", {**base, "contract": audit["contract"], "export_sha256": audit["export_sha256"],
                                                   "export_path": e3.EXPORT_REL, "training_seconds": audit["training_seconds"],
                                                   "loss_first_last": audit["loss_first_last"]})


if __name__ == "__main__":
    main()
