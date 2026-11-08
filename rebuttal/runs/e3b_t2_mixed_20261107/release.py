#!/usr/bin/env python3
"""E3b: write ONE manual release receipt after a passed machine audit AND a human review (CPU, local; launches nothing).

The audit JSON is a copy fetched from /home/yashas.kotre/spec_decode/rebuttal/logs/e3b/ into sources/node_fetch/ (never
shipped in the code bundle). Receipts go to validation/ and are never overwritten. After writing a receipt: rebuild the
bundle (README 6), copy it to Turing, and flip the next stage flag only with explicit user authorization.

  --stage selection                                     data/ (local)             -> validation/selection_release.json
  --stage collection      --audit collection_preflight_audit*.json             -> validation/pair_collection_T2_<d>_<key>_release.json x3
                                                                                   (run_pair_collection's own full-collection gate)
  --stage eligibility     --audit eligibility_audit*.json                       -> validation/eligibility_release.json
                                                                                   (pins the final selection used by capture and fit)
  --stage collection_full --audit collection_full_audit*.json                   -> validation/collection_full_release.json
  --stage fit             --audit fit_preflight_audit*.json                     -> validation/T2_subsetmixed_20261107_fivew_release.json
                                                                                   (fit_cross's own gate for the 6,144-update fit)
  --stage export          --audit fit_full_audit*.json                          -> validation/export_release.json
Evaluation releases are staged by audit_eval_preflights.py.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402


def emit(path: Path, value: dict) -> None:
    if path.exists():
        raise SystemExit(f"{path} already exists; releases are never overwritten")
    c.write(path, value)
    print(path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["selection", "collection", "eligibility", "collection_full", "fit", "export"])
    p.add_argument("--audit", type=Path)
    p.add_argument("--auditor", required=True)
    p.add_argument("--note", required=True, help="What was manually inspected")
    p.add_argument("--confirm-zero-unresolved-disagreements", action="store_true")
    a = p.parse_args()
    if not a.confirm_zero_unresolved_disagreements:
        raise SystemExit("Manual release requires --confirm-zero-unresolved-disagreements")
    base = {"passed": True, "manual_audit": True, "unresolved_disagreements": 0, "pair": c.PAIR, "stage": a.stage,
            "auditor": a.auditor, "manual_review_note": a.note,
            "released_at": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    if a.stage == "selection":
        receipt = HERE / "data/frozen/release_receipt.json"
        c.selection()
        report = c.read(HERE / "data/decontamination_report.json")
        if not report.get("passed") or any(report["independent_recheck"]["hits"].values()):
            raise SystemExit("Decontamination report did not pass")
        emit(HERE / "validation/selection_release.json", {
            **base, "frozen_receipt_sha256": c.sha(receipt), "selection_sha256": c.sha(HERE / "data/selection.json"),
            "decontamination_report_sha256": c.sha(HERE / "data/decontamination_report.json")})
        return
    if not a.audit:
        raise SystemExit("--audit is required for this stage")
    audit = c.read(a.audit)
    base.update(audit_file=a.audit.name, audit_sha256=c.sha(a.audit))
    if not audit.get("passed") or audit.get("problems") or audit.get("disagreements") or audit.get("unresolved_disagreements"):
        raise SystemExit("Machine audit did not pass cleanly")
    if a.stage == "collection":
        if audit.get("sample_count") != 18 or [d["domain"] for d in audit["domains"]] != list(c.DOMAINS):
            raise SystemExit("Collection preflight audit must cover 6 records x 3 domains")
        for d in audit["domains"]:
            emit(HERE / f"validation/pair_collection_{c.PAIR}_{d['domain']}_{d['contract']}_release.json",
                 {**base, "contract": d["contract"], "domain": d["domain"], "audited_preflight_records": len(d["samples"]),
                  "manual_audit_note": a.note})
        return
    if a.stage == "eligibility":
        cases = {x["domain"]: x for x in audit["cases"]}
        if sorted(cases) != sorted(c.DOMAINS):
            raise SystemExit("Eligibility audit must cover all three domains")
        finals = {}
        for d in c.DOMAINS:
            order = [r["id"] for r in c.frozen_rows(d)]
            rule = c.final_selection(order, {x["id"] for x in cases[d]["ineligible"]}, c.COUNTS[d])
            if cases[d]["final_selection_ids"] != rule or cases[d]["contract"] != c.collection_release(d)["contract"]:
                raise SystemExit(f"{d}: final selection does not follow the pre-registered rule or the contract changed")
            finals[d] = rule
        emit(HERE / "validation/eligibility_release.json", {
            **base, "final_selection_ids": finals, "final_selection_sha256": {d: c.digest(v) for d, v in finals.items()},
            "collection_contracts": {d: cases[d]["contract"] for d in c.DOMAINS},
            "replaced_selected_ids": {d: cases[d]["replaced_selected_ids"] for d in c.DOMAINS},
            "reserve_ids_used": {d: cases[d]["reserve_ids_used"] for d in c.DOMAINS},
            "ineligible": {d: [{k: x[k] for k in x if k != "decoded_output"} for x in cases[d]["ineligible"]] for d in c.DOMAINS}})
        return
    if a.stage == "collection_full":
        cases = {x["domain"]: x for x in audit["cases"]}
        if sorted(cases) != sorted(c.DOMAINS):
            raise SystemExit("Full collection audit must cover all three domains")
        elig = c.require_release(HERE / "validation/eligibility_release.json")
        for d in c.DOMAINS:
            if cases[d]["final_selection_sha256"] != elig["final_selection_sha256"][d]:
                raise SystemExit(f"{d}: audited final selection differs from the eligibility release")
        emit(HERE / "validation/collection_full_release.json", {
            **base, "collection_contracts": {d: cases[d]["contract"] for d in c.DOMAINS},
            "final_selection_sha256": {d: cases[d]["final_selection_sha256"] for d in c.DOMAINS},
            "selected_positions": {d: cases[d]["selected_positions"] for d in c.DOMAINS}})
        return
    if a.stage == "fit":
        if audit.get("scope") != "preflight":
            raise SystemExit("Fit release requires the preflight audit")
        emit(HERE / f"validation/{c.RUN_ID}_release.json", {**base, "contract": audit["contract"]})
        return
    if audit.get("scope") != "full":
        raise SystemExit("Export release requires the full fit audit")
    fit = c.read(HERE / f"validation/{c.RUN_ID}_release.json")
    if fit["contract"] != audit["contract"]:
        raise SystemExit("Full fit contract differs from the released preflight contract")
    emit(HERE / "validation/export_release.json", {**base, "contract": audit["contract"], "export_sha256": audit["export_sha256"],
                                                   "export_path": c.EXPORT_REL, "training_seconds": audit["training_seconds"],
                                                   "loss_first_last": audit["loss_first_last"]})


if __name__ == "__main__":
    main()
