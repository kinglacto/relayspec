#!/usr/bin/env python3
"""W2D manual releases (local, written only after the preceding preflight's output was fetched and inspected). Never
overwrites an existing receipt.

  release_w2d.py --stage collection --domain D --contract <fetched preflight contract.json> --e3b-contract <fetched E3b
                 contract.json> --note TEXT
      -> validation/pair_collection_T2_<D>_<key>_release.json (run_pair_collection's own full-run gate). Requires: the
         contract equals E3b's contract of the same domain in every field except the six data fields.
  release_w2d.py --stage fit --domain D --summary <fetched preflight/<run_id>/summary.json> --note TEXT
      -> validation/<run_id>_release.json (fit_cross's own gate; contract from the 2-update preflight on the same manifest)
  release_w2d.py --stage eval --arm {native,math,chat} --part <fetched preflight_eval/<key>/part0.json> --note TEXT
      -> validation/eval_<key>_release.json for the 4 shards x 3 passes, keys derived from the preflight contract by
         replacing only timing_pass and case.eval/eval_sha (E3b audit_eval_preflights.py rule); shard 0 / pass 0 must
         reproduce the preflight key.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_w2d as c  # noqa: E402

DATA_FIELDS = {"scope", "domain", "dataset_release_sha256", "train_manifest_sha256", "selected_ids_sha256", "selected_count"}
AUDITOR = "Claude (W2D agent)"


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30))).isoformat(timespec="seconds")


def emit(path: Path, value: dict) -> None:
    if path.exists():
        if c.read(path) == value:
            return
        raise SystemExit(f"refusing to overwrite {path}")
    c.write(path, value)
    print("released", path.name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["collection", "fit", "eval"])
    p.add_argument("--domain", choices=c.DOMAINS)
    p.add_argument("--arm", choices=["native", *c.DOMAINS])
    p.add_argument("--contract")
    p.add_argument("--e3b-contract")
    p.add_argument("--summary")
    p.add_argument("--part")
    p.add_argument("--note", required=True)
    a = p.parse_args()
    if a.stage == "collection":
        contract, e3b = c.read(a.contract), c.read(a.e3b_contract)
        key = c.digest(contract)
        diff = sorted(k for k in set(contract) | set(e3b) if contract.get(k) != e3b.get(k))
        if set(diff) - DATA_FIELDS:
            raise SystemExit(f"contract differs from E3b's beyond the data fields: {sorted(set(diff) - DATA_FIELDS)}")
        if contract["domain"] != a.domain or contract["selected_count"] != c.NEW_COUNTS[a.domain] or \
                contract["train_manifest_sha256"] != c.sha(HERE / f"data/frozen/{a.domain}_train.json"):
            raise SystemExit("contract data fields do not describe this package's frozen rows")
        emit(HERE / f"validation/pair_collection_{c.PAIR}_{a.domain}_{key}_release.json",
             dict(passed=True, manual_audit=True, unresolved_disagreements=0, pair=c.PAIR, stage="collection",
                  domain=a.domain, contract=key, differs_from_e3b_in=diff, auditor=AUDITOR, released_at=now(),
                  manual_review_note=a.note))
    elif a.stage == "fit":
        s = c.read(a.summary)
        if not (s.get("complete") and s.get("preflight") and s.get("updates") == 2):
            raise SystemExit("not a complete 2-update fit preflight summary")
        run_id = c.RUN_ID[a.domain]
        emit(HERE / f"validation/{run_id}_release.json",
             dict(passed=True, manual_audit=True, unresolved_disagreements=0, stage="fit", run_id=run_id,
                  contract=s["contract"], preflight_history=s.get("history"), auditor=AUDITOR, released_at=now(),
                  manual_review_note=a.note))
    else:
        part = c.read(a.part)
        k, pre_key = part["contract"], part["key"]
        if c.digest(k) != pre_key or not part.get("complete") or not part.get("preflight") or len(part["rows"]) != 8:
            raise SystemExit("not a complete canonical 8-row preflight")
        want_ck = None if a.arm == "native" else c.EXPORT_REL[a.arm]
        if (k["method"] == "native") != (a.arm == "native") or (want_ck and k["checkpoint_sha"] is None):
            raise SystemExit("preflight arm mismatch")
        stamp = now()
        keys = []
        for r in (0, 1, 2):
            for s in range(4):
                cc = copy.deepcopy(k)
                cc["timing_pass"] = r
                cc["case"]["eval"] = c.SPECBENCH_SHARDS[s]
                cc["eval_sha"] = c.sha(c.ROOT / c.SPECBENCH_SHARDS[s])
                key = c.digest(cc)
                if (r, s) == (0, 0) and key != pre_key:
                    raise SystemExit("pass-0/shard-0 derived key differs from the preflight key")
                keys.append(key)
                emit(HERE / f"validation/eval_{key}_release.json",
                     dict(passed=True, manual_audit=True, unresolved_disagreements=0, contract=key, preflight_key=pre_key,
                          cell="specbench", arm=a.arm, timing_pass=r, shard=s, checkpoint_sha=k["checkpoint_sha"],
                          timestamp=stamp, auditor=AUDITOR, review=a.note))
        print("eval releases", a.arm, len(keys))


if __name__ == "__main__":
    main()
