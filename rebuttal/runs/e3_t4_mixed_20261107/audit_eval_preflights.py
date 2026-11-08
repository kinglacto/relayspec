#!/usr/bin/env python3
"""E3 stage C: audit the 12 bounded evaluation preflights and stage per-contract releases (CPU, local).

Adapted from rebuttal/runs/e2a_fresh_transfer_20261106/audit_preflights.py and
dflash_matched_domain_t2_t4_20260923/audit_fit_eval_preflight.py.

Usage: audit_eval_preflights.py <node package dir copy> --auditor NAME --note TEXT
       (copy = rsync of /tmp/yashas.kotre/spec_decode/rebuttal/runs/e3_t4_mixed_20261107/{preflight_eval,matched/preflight_evaluations}
        fetched into sources/node_fetch/; only these small JSONs are needed)
Gate (every plan cell):
  * exactly one complete 8-row bounded preflight, caps 1/16/64/64/64/64/64/2048, positive finite timings,
    acceptance traces valid (empty at cap 1; AR-free speculative lengths in [1, 16]);
  * prompt token IDs identical to the ORIGINAL cohort (canonical: workloads/llama/<task>_confirmation.json;
    matched: dflash_matched_domain_20260922 <domain>_confirmation.json, Llama family);
  * eval/warmup file hashes equal to the original files; T4 case (target, drafts, layers, warmup) canonical;
    cap 2048, temperature 0; mapped checkpoint hash == validation/export_release.json; matched code_sha256 ==
    the original harness (b9c7e39c...); canonical evaluate.py hash == pinned.
Informational only: mapped-vs-native greedy output prefix agreement.
Releases (written only if every cell passes): canonical -> validation/eval_<key>_release.json for each timing pass
(the pass is part of the canonical contract); matched -> matched/validation/eval_<key>_release.json (one key per cell).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

CAPS = [1, 16, 64, 64, 64, 64, 64, 2048]


def matches(cell: dict, kind: str, value: dict, export_sha: str) -> bool:
    c = value["contract"]
    if kind != cell["harness"]:
        return False
    if kind == "canonical":
        if not (c["case"].get("pair") == e3.PAIR and c["case"].get("eval") == cell["eval_file"] and c["method"] == cell["method"]):
            return False
        return cell["method"] != "mapped" or c["checkpoint_sha"] == export_sha
    if not (c.get("pair") == e3.PAIR and c.get("domain") == cell["cohort"] and c.get("method") == cell["method"]):
        return False
    return cell["method"] != "mapped" or c["checkpoint_sha256"] == export_sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--auditor", required=True)
    ap.add_argument("--note", required=True)
    a = ap.parse_args()
    plan = e3.read(HERE / "plan.json")
    export = e3.require_release(HERE / "validation/export_release.json")
    export_sha = export["export_sha256"]
    pins = e3.read(HERE / "data/pins.json")["node"]
    config = e3.read(e3.PHASE2 / "configs/T4.json")
    results = [("canonical", e3.read(f)) for f in sorted((a.src / "preflight_eval").glob("*/part0.json"))]
    results += [("matched", e3.read(f)) for f in sorted((a.src / "matched/preflight_evaluations").glob("*/pass0.json"))]
    found = {c["tag"]: [v for kind, v in results if matches(c, kind, v, export_sha)] for c in plan}
    native = {c["cohort"] + c["harness"]: (found[c["tag"]] or [None])[0] for c in plan if c["method"] == "native"}
    report, releases, ok = [], [], True
    for cell in plan:
        item = {"tag": cell["tag"], "problems": []}
        runs = found[cell["tag"]]
        if len(runs) != 1:
            item.update(passed=False, problems=[f"{len(runs)} preflight results"])
            report.append(item)
            ok = False
            continue
        v = runs[0]
        c, rows = v["contract"], v["rows"]
        if not (v.get("complete") and v.get("preflight") and len(rows) == 8):
            item["problems"].append("incomplete bounded run")
        if [r["cap"] for r in rows] != CAPS:
            item["problems"].append("caps")
        for r in rows:
            if not r["output_ids"] or len(r["output_ids"]) > r["cap"]:
                item["problems"].append(f"{r['id']}: output length")
            if not (math.isfinite(r["seconds"]) and r["seconds"] > 0):
                item["problems"].append(f"{r['id']}: timing")
            acc = r.get("acceptance_lengths", [])
            if r["cap"] == 1:
                if acc:
                    item["problems"].append(f"{r['id']}: cap-1 acceptance trace")
            elif not acc or not all(math.isfinite(x) and 1 <= x <= 16 for x in acc):
                item["problems"].append(f"{r['id']}: acceptance trace")
        eval_path = e3.ROOT / cell["eval_file"]
        if cell["harness"] == "canonical":
            want_case = dict(target=config["target_model"], adapter=None, tokenizer=config["target_model"],
                             draft=config["native_draft"] if cell["method"] == "native" else config["source_draft"],
                             source_model=config["source_model"],
                             layers=config["native_layers"] if cell["method"] == "native" else config["target_layers"],
                             eval=cell["eval_file"], warmup=config["warmup"], pair=e3.PAIR)
            if c["case"] != want_case:
                item["problems"].append(f"case differs from the canonical T4 case: {c['case']}")
            if c["eval_sha"] != e3.sha(eval_path) or c["warmup_sha"] != e3.sha(e3.ROOT / config["warmup"]):
                item["problems"].append("eval/warmup hash differs from the original file")
            if c["timing_pass"] != 0 or c["cap"] != 2048 or c["temperature"] != 0.0 or c["seed"] != 0 or c.get("timing_smoke"):
                item["problems"].append("timing pass / cap / temperature / seed / smoke")
            if c["code"].get("evaluate.py") != pins["experiments/paper_expansion_20260919/evaluate.py"] or \
                    c["code"].get("common.py") != pins["experiments/paper_expansion_20260919/common.py"]:
                item["problems"].append("canonical evaluator code differs from the pinned file")
            cohort = {r["id"]: r["prompt_token_ids"] for r in e3.read(eval_path)}
        else:
            # The harness read the package copies; their sha256 must be the originals' (pinned constants, and the
            # original files themselves when present locally).
            conf_name, warm_name = f"{cell['cohort']}_confirmation.json", f"{cell['cohort']}_warmup.json"
            for name in (conf_name, warm_name):
                want = e3.MATCHED_COPY_SHA256[name]
                original = e3.MATCHED / "data/frozen" / name
                if e3.sha(e3.MATCHED_COPY / "data/frozen" / name) != want or (original.is_file() and e3.sha(original) != want):
                    item["problems"].append(f"package copy of {name} differs from the original")
            if c["eval_sha256"] != e3.MATCHED_COPY_SHA256[conf_name] or c["warmup_sha256"] != e3.MATCHED_COPY_SHA256[warm_name]:
                item["problems"].append("eval/warmup hash differs from the original matched files")
            eval_path = e3.MATCHED_COPY / "data/frozen" / conf_name
            if c["code_sha256"] != e3.MATCHED_HARNESS_SHA256:
                item["problems"].append("harness code differs from the original evaluate_matched.py")
            if "timing_pass" in c or c["cap"] != 2048 or c["temperature"] != 0.0 or c["seed"] != 42:
                item["problems"].append("cap / temperature / seed / pass-in-contract")
            cohort = {r["id"]: r["prompt_token_ids_by_family"]["llama"] for r in e3.read(eval_path)["rows"]}
        item["inputs_equal"] = sum(cohort.get(r["id"]) == r["input_ids"] for r in rows)
        if item["inputs_equal"] != 8:
            item["problems"].append("prompt mismatch with the original cohort")
        if cell["method"] == "mapped":
            ref = native.get(cell["cohort"] + cell["harness"])
            if ref is not None:
                R = {r["id"]: r["output_ids"] for r in ref["rows"]}
                item["info_output_prefix_equal_vs_native"] = sum(
                    R[r["id"]][:len(r["output_ids"])] == r["output_ids"][:len(R[r["id"]])] for r in rows if r["id"] in R)
        item["samples"] = [{"id": r["id"], "cap": r["cap"], "output_tokens": len(r["output_ids"]), "text": r["text"][:600]}
                           for r in (rows[1], rows[-1])] if len(rows) == 8 else []
        item["passed"] = not item["problems"]
        ok &= item["passed"]
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if cell["harness"] == "canonical":
            keys = []
            for r in cell["passes"]:
                cc = copy.deepcopy(c)
                cc["timing_pass"] = r
                keys.append(e3.digest(cc))
            assert keys[0] == v["key"], "pass-0 key must equal the preflight contract key"
            dest = HERE / "validation"
        else:
            keys = [e3.digest(c)]
            assert keys[0] == v["key"]
            dest = HERE / "matched/validation"
        for k in keys:
            releases.append((dest, dict(passed=True, manual_audit=True, contract=k, preflight_key=v["key"], timestamp=now,
                                        auditor=a.auditor, review=f"E3 {cell['tag']}: {a.note}")))
        item["release_keys"] = keys
        report.append(item)
    e3.write(HERE / "audits/eval_preflight_audit.json", dict(passed=ok, export_sha256=export_sha, cases=report))
    if ok:
        for dest, r in releases:
            path = dest / f"eval_{r['contract']}_release.json"
            if path.exists():
                raise SystemExit(f"{path} exists; releases are never overwritten")
            e3.write(path, r)
    for i in report:
        print(f"{i['tag']:<28} {'PASS' if i['passed'] else 'FAIL'} inputs={i.get('inputs_equal')} "
              f"info_prefix_eq={i.get('info_output_prefix_equal_vs_native')} {i['problems'][:3]}")
    print("ALL PASSED" if ok else "NOT RELEASED", len(releases) if ok else 0, "releases staged")


if __name__ == "__main__":
    main()
