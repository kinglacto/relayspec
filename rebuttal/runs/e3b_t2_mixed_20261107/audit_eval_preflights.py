#!/usr/bin/env python3
"""E3b stage C1: audit every bounded evaluation preflight and stage the per-contract releases (CPU, local).

Adapted from E3's audit_eval_preflights.py and E3's specbench/audit_preflights.py (T1 Table 5 package audit).

Usage: audit_eval_preflights.py <node copy> --auditor NAME --note TEXT [--dry-run]
       (copy = rsync of <node root>/rebuttal/runs/e3b_t2_mixed_20261107/preflight_eval into sources/node_fetch/; only these
        small JSONs are needed)
Gate, for every arm of plan.json (cell x method):
  * exactly one complete 8-row bounded preflight, caps 1/16/64/64/64/64/64/2048, positive finite timings, acceptance
    traces valid (empty at cap 1; AR all 1; DFlash in [1, 16]);
  * rows = the canonical --preflight selection of the registered eval file and their input IDs = the stored prompt IDs;
  * case == the canonical T2 case with only 'eval' (+ fresh_cohort marker) swapped as registered; eval/warmup hashes =
    the local files; cap 2048, temperature 0, seed 0, pass 0, no smoke/profiling/trace; evaluate.py/common.py and
    upstream model.py = pinned; wrapper hashes = the local files; target/draft config hashes and EVERY staged model file
    hash in artifact_sha256 = rebuttal/runs/node_stage_20261106/expected_model_hashes.json; library versions = the paper's;
    mapped checkpoint sha = validation/export_release.json.
Informational: greedy prefix agreement mapped vs native and native vs AR on the 8 rows.
Releases (written only if every arm passes and not --dry-run): for each registered pass (and Spec-Bench shard), the
contract derived from the preflight contract by replacing only timing_pass (and case.eval/eval_sha) -> validation/
eval_<key>_release.json. The pass-0 (shard-0) key must equal the preflight key. Releases are never overwritten.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402

CAPS = [1, 16, 64, 64, 64, 64, 64, 2048]
PF_INDEX = [0, 18, 36, 54, 72, 90, 108, 127]
WRAPPER_FILES = ("e3b_eval.py", "common_e3b.py", "cohort_selection.json")
CONFIG_SHA = {"model_staging/dflash_qwen3_4b/target": "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
              "model_staging/dflash_qwen3_4b/draft": "2de97cdf48f429628074d229d024753f1ea02b575732983d6ed2bc882bbd63c8",
              "model_staging/dflash_qwen3_8b/draft": "9834d608c9ca53d5548b415471ae9e8ebc9aab6cedfc2a7af95b6bd097373102"}
NODE_ROOT = "/tmp/yashas.kotre/spec_decode/"


def eval_path(rel: str) -> Path:
    return c.ROOT / rel


def preflight_rows(rows: list[dict]) -> list[dict]:
    ordered = sorted(rows, key=lambda r: len(json.dumps(r)))
    return [ordered[i] for i in PF_INDEX]


def matches(p: dict, v: dict, export_sha: str | None) -> bool:
    k = v["contract"]
    if k["case"].get("pair") != c.PAIR or k["method"] != p["method"] or k["case"].get("eval") != p["eval_files"][0]:
        return False
    if k["case"].get("fresh_cohort") != p["fresh_cohort"]:
        return False
    return (k["checkpoint_sha"] == export_sha) if p["method"] == "mapped" else k["checkpoint_sha"] is None


def check_contract(p: dict, k: dict, pins: dict, export_sha: str | None) -> list[str]:
    bad = []
    want_case = c.canonical_case(p["method"], p["eval_files"][0], p["fresh_cohort"])
    if k["case"] != want_case:
        bad.append(f"case differs from the canonical T2 case: {k['case']}")
    if k["eval_sha"] != c.sha(eval_path(p["eval_files"][0])) or k["warmup_sha"] != pins[c.CANONICAL_WARMUP]:
        bad.append("eval/warmup hash differs from the local files")
    fixed = dict(cap=2048, temperature=0.0, seed=0, timing_pass=0, timing_smoke=False, profile_bridge=False, trace_prompts=0,
                 trace_only=False, bridge_generator_sha=None, engine="transformers", precision="bfloat16", attention="sdpa",
                 top_p=1, top_k=0, method=p["method"])
    bad += [f"{key}={k.get(key)!r} expected {v!r}" for key, v in fixed.items() if k.get(key) != v]
    if k["code"].get("evaluate.py") != pins["experiments/paper_expansion_20260919/evaluate.py"] or \
            k["code"].get("common.py") != pins["experiments/paper_expansion_20260919/common.py"]:
        bad.append("canonical evaluator code differs from the pinned files")
    bad += [f"wrapper {n} hash differs from the local file" for n in WRAPPER_FILES
            if k["code"].get(f"{c.CODE_PREFIX}/{n}") != c.sha(HERE / n)]
    if k["upstream_sha"] != pins["experiments/dflash_transformers_20260912/upstream/dflash/model.py"]:
        bad.append("upstream DFlash model.py differs")
    if k["target_config_sha"] != CONFIG_SHA[want_case["target"]] or k["draft_config_sha"] != CONFIG_SHA[want_case["draft"]]:
        bad.append("target/draft config hash differs from the staged expected hash")
    if k["checkpoint_sha"] != (export_sha if p["method"] == "mapped" else None):
        bad.append("checkpoint sha differs from the export release")
    if k["versions"] != {n: v for n, v in c.PAPER_VERSIONS.items() if n != "vllm"}:
        bad.append(f"library versions {k['versions']} differ from the paper's")
    expected = c.read(c.STAGING_HASHES)
    dirs = {want_case[r] for r in ("target", "draft", "source_model", "tokenizer")}
    seen = set()
    for path, h in k["artifact_sha256"].items():
        rel = path[len(NODE_ROOT):] if path.startswith(NODE_ROOT) else None
        if rel is None or not rel.startswith("model_staging/"):
            bad.append(f"artifact outside the node model staging: {path}")
            continue
        seen.add(rel.rsplit("/", 1)[0])
        want = expected.get(rel[len("model_staging/"):])
        if want is not None and want != h:
            bad.append(f"staged file {rel} hash differs from the expected hash")
        if want is None and not rel.endswith("download_manifest.json"):
            bad.append(f"unexpected staged file {rel}")
    if seen != dirs:
        bad.append(f"hashed model directories {sorted(seen)} != case directories {sorted(dirs)}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--auditor", required=True)
    ap.add_argument("--note", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    plan = c.read(HERE / "plan.json")
    pins = c.read(HERE / "data/pins.json")["node"]
    export_sha = c.export_release()["export_sha256"] if any(p["method"] == "mapped" for p in plan) else None
    results = [c.read(f) for f in sorted((a.src / "preflight_eval").glob("*/part0.json"))]
    report, releases, ok = [], [], True
    found = {(p["cell"], p["method"]): [v for v in results if matches(p, v, export_sha)] for p in plan}
    for p in plan:
        item = {"cell": p["cell"], "arm": p["arm"], "problems": []}
        runs = found[(p["cell"], p["method"])]
        if len(runs) != 1:
            item.update(passed=False, problems=[f"{len(runs)} preflight results"])
            report.append(item)
            ok = False
            continue
        v = runs[0]
        k, rows = v["contract"], v["rows"]
        if not (v.get("complete") and v.get("preflight") and len(rows) == 8) or c.digest(k) != v["key"]:
            item["problems"].append("incomplete bounded run or key != digest(contract)")
        if [r["cap"] for r in rows] != CAPS:
            item["problems"].append("caps")
        for r in rows:
            if not r["output_ids"] or len(r["output_ids"]) > r["cap"] or not (math.isfinite(r["seconds"]) and r["seconds"] > 0):
                item["problems"].append(f"{r['id']}: output length or timing")
            acc = r.get("acceptance_lengths") or []
            if r["cap"] == 1:
                if acc:
                    item["problems"].append(f"{r['id']}: cap-1 acceptance trace")
            elif p["method"] == "ar":
                if not acc or any(x != 1 for x in acc):
                    item["problems"].append(f"{r['id']}: AR acceptance trace")
            elif not acc or not all(math.isfinite(x) and 1 <= x <= 16 for x in acc):
                item["problems"].append(f"{r['id']}: acceptance trace")
        cohort = c.read(eval_path(p["eval_files"][0]))
        want_rows = preflight_rows(cohort)
        item["inputs_equal"] = sum(r["id"] == w.get("group_id", w.get("id")) and r["input_ids"] == w["prompt_token_ids"]
                                   for r, w in zip(rows, want_rows))
        if item["inputs_equal"] != 8:
            item["problems"].append("rows/prompts differ from the canonical preflight selection of the registered file")
        item["problems"] += check_contract(p, k, pins, export_sha)
        item["samples"] = [{"id": r["id"], "cap": r["cap"], "output_tokens": len(r["output_ids"]), "text": r["text"][:500]}
                           for r in (rows[1], rows[-1])] if len(rows) == 8 else []
        item["passed"] = not item["problems"]
        ok &= item["passed"]
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        targets = [(r, s) for r in p["passes"] for s in range(len(p["eval_files"]))]
        keys = []
        for r, s in targets:
            cc = copy.deepcopy(k)
            cc["timing_pass"] = r
            if p["kind"] == "specbench":
                cc["case"]["eval"] = p["eval_files"][s]
                cc["eval_sha"] = c.sha(eval_path(p["eval_files"][s]))
            keys.append(c.digest(cc))
            releases.append(dict(passed=True, manual_audit=True, contract=keys[-1], preflight_key=v["key"], cell=p["cell"],
                                 arm=p["arm"], timing_pass=r, shard=s if p["kind"] == "specbench" else None, timestamp=now,
                                 auditor=a.auditor, review=f"E3b {p['cell']}/{p['arm']}: {a.note}"))
        if keys[0] != v["key"]:
            item["problems"].append("pass-0 (shard-0) derived key differs from the preflight key")
            item["passed"] = ok = False
        item["release_keys"] = keys
        report.append(item)
    by = {(i["cell"], i["arm"]): i for i in report}
    for (cell, arm), i in by.items():   # informational greedy prefix agreement on the 8 bounded rows
        ref = {"mapped": "native", "native": "ar"}.get(arm)
        if ref and (cell, ref) in by and found.get((cell, arm)) and found.get((cell, ref)):
            A = {r["id"]: r["output_ids"] for r in found[(cell, arm)][0]["rows"]}
            B = {r["id"]: r["output_ids"] for r in found[(cell, ref)][0]["rows"]}
            i[f"info_prefix_equal_vs_{ref}"] = sum(A[x][:len(B[x])] == B[x][:len(A[x])] for x in A if x in B)
    c.write(HERE / "audits/eval_preflight_audit.json", dict(passed=ok, export_sha256=export_sha, dry_run=a.dry_run,
                                                           releases=len(releases), cases=report))
    if ok and not a.dry_run:
        for r in releases:
            path = HERE / f"validation/eval_{r['contract']}_release.json"
            if path.exists():
                raise SystemExit(f"{path} exists; releases are never overwritten")
        for r in releases:
            c.write(HERE / f"validation/eval_{r['contract']}_release.json", r)
    for i in report:
        print(f"{i['cell']:<18} {i['arm']:<7} {'PASS' if i['passed'] else 'FAIL'} inputs={i.get('inputs_equal')} "
              f"{ {k: v for k, v in i.items() if k.startswith('info_')} } {i['problems'][:3]}")
    print("ALL PASSED" if ok else "NOT RELEASED", len(releases), "releases", "(dry run)" if a.dry_run else "staged" if ok else "")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
