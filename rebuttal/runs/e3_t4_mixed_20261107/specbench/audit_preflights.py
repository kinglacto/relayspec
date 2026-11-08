#!/usr/bin/env python3
"""Audit the Spec-Bench T4 bounded preflights and stage per-contract releases (CPU only, local).

Usage: audit_preflights.py <node copy of this folder> --auditor NAME --note TEXT [--tokcheck PATH] [--dry-run]
       (copy = rsync of /tmp/yashas.kotre/spec_decode/rebuttal/runs/e3_t4_mixed_20261107/specbench/{preflight_eval,tokcheck}
        into sources/node_fetch/specbench/; only these small JSONs are needed)
Logic of experiments/specbench_t1_20260925/audit_preflights.py, with the T4 pins. Per plan arm:
  * exactly one complete bounded 8-row run (matched by case.eval = shard 0, method, checkpoint sha), timing pass 0,
    caps 1/16/64x5/2048, positive finite timings, non-empty outputs <= cap, acceptance traces valid
    (cap 1: empty; AR: all 1; DFlash: 1..16);
  * the 8 rows are exactly the canonical --preflight selection of the local shard 0 and cover all six groups;
    prompt IDs identical to the frozen T4 Spec-Bench cohort and shard rows (Llama-3.1 rendering, pinned date);
  * contract = canonical T4: case (configs/T4.json target/tokenizer/draft/source/layers/warmup, pair T4, eval = shard 0),
    eval_sha = local shard 0, warmup/bridge/upstream/target-config/draft-config hashes = the paper's T4 values,
    every staged model file hash = rebuttal/runs/node_stage_20261106/expected_model_hashes.json, library versions =
    the paper's, cap 2048, temperature 0, seed 0, BF16/SDPA/transformers, no smoke/trace/profile, canonical
    evaluate.py/common.py hashes pinned, wrapper/common_sb/cohort_selection hashes = local files, checkpoint sha = plan;
  * greedy output equality as prefixes: every mapped arm vs native, native vs AR (BF16 near-ties between the 16-token
    verification forward and the 1-token AR forward can break this; inspect and list accepted cases in
    reviewed_exceptions.json as {arm: note}; only output-prefix problems can be excepted);
  * the node tokenization check (tokcheck) passed on files whose sha256 equal the local ones, on the pinned tokenizer.
Releases (only if every arm passes and not --dry-run): for every arm, shard 0..3 and pass in the plan, the preflight
contract with only case.eval, eval_sha and timing_pass replaced (the shard-0/pass-0 key must equal the preflight key),
written to validation/eval_<key>_release.json; an existing release is never overwritten (an identical one is kept).
Writes audits/preflight_audit.json.
"""
import argparse
import copy
import datetime
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_sb as sb  # noqa: E402

FIXED = dict(cap=2048, temperature=0.0, seed=0, precision="bfloat16", attention="sdpa", engine="transformers",
             timing_smoke=False, profile_bridge=False, trace_prompts=0, trace_only=False, top_p=1, top_k=0, timing_pass=0,
             sampling_seed_policy="seed reset for each prompt, same across fits",
             timer_contract="cuda-synchronized generation only; prompt tokenize/copy/RNG setup outside; output CPU conversion outside")
NODE_PREFIX = "/tmp/yashas.kotre/spec_decode/model_staging/"
EXPECTED_MODELS = sb.ROOT / "rebuttal/runs/node_stage_20261106/expected_model_hashes.json"


def first_diff(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), None)


def expected_case(cfg, method, eval_path):
    return dict(target=cfg["target_model"], adapter=None, tokenizer=cfg["target_model"],
                draft=cfg["native_draft"] if method == "native" else cfg["source_draft"], source_model=cfg["source_model"],
                layers=cfg["native_layers"] if method == "native" else cfg["target_layers"], eval=eval_path,
                warmup=cfg["warmup"], pair=sb.PAIR)


def artifact_problems(c, cfg, models):
    """Every hashed staged file must carry the staged (expected) hash; the hashed directories must be the case's."""
    dirs = {c["case"][k] for k in ("target", "draft", "source_model", "tokenizer") if c["case"].get(k)}
    problems = []
    seen = set()
    for path, digest_ in c["artifact_sha256"].items():
        if not path.startswith(NODE_PREFIX):
            problems.append(f"artifact outside model_staging: {path}")
            continue
        rel = path[len(NODE_PREFIX):]
        seen.add("model_staging/" + rel.rsplit("/", 1)[0])
        if rel not in models:
            problems.append(f"artifact {rel} not in expected_model_hashes.json")
        elif models[rel] != digest_:
            problems.append(f"artifact {rel} hash differs from the staged expected hash")
    if seen != dirs:
        problems.append(f"hashed directories {sorted(seen)} != case directories {sorted(dirs)}")
    for rel in models:   # every expected file of the case's directories must be hashed
        if "model_staging/" + rel.rsplit("/", 1)[0] in dirs and NODE_PREFIX + rel not in c["artifact_sha256"]:
            problems.append(f"expected staged file {rel} not hashed")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--auditor", required=True)
    ap.add_argument("--note", required=True)
    ap.add_argument("--tokcheck", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="write the audit report only, never releases")
    a = ap.parse_args()
    plan = sb.read(HERE / "plan.json")
    sel = sb.read(HERE / "cohort_selection.json")
    cfg = sb.read(sb.PHASE2 / "configs/T4.json")
    models = sb.read(EXPECTED_MODELS)
    shard_paths = sel["shards"]
    pf_path = shard_paths[sel["preflight_shard"]]
    shard_sha = [sb.sha(sb.ROOT / p) for p in shard_paths]
    cohort = {r["id"]: r for r in sb.read(sb.ROOT / sel["cohort"])}
    shard0 = {r["id"]: r for r in sb.read(sb.ROOT / pf_path)}
    expected_ids = [r["id"] for r in sb.preflight_rows(sb.read(sb.ROOT / pf_path))]
    local_code = {"evaluate.py": sb.EVALUATE_SHA, "common.py": sb.COMMON_SHA,
                  **{f"{sb.CODE_PREFIX}/{n}": sb.sha(HERE / n) for n in ("specbench_eval.py", "common_sb.py", "cohort_selection.json")}}
    assert sb.sha(sb.EXPANSION / "evaluate.py") == sb.EVALUATE_SHA and sb.sha(sb.EXPANSION / "common.py") == sb.COMMON_SHA
    assert sb.sha(sb.ROOT / cfg["warmup"]) == sb.WARMUP_SHA

    found = {}
    for f in sorted((a.src / "preflight_eval").glob("*/part0.json")):
        j = sb.read(f)
        c = j["contract"]
        if c["case"].get("eval") != pf_path:
            continue
        for p in plan:
            if p["method"] == c["method"] and (p["method"] != "mapped" or c["checkpoint_sha"] == p["checkpoint_sha256"]):
                found.setdefault(p["arm"], []).append(j)
    reviewed = sb.read(HERE / "reviewed_exceptions.json") if (HERE / "reviewed_exceptions.json").exists() else {}
    first = lambda arm: (found.get(arm) or [None])[0]
    native, ar = first("native"), first("ar")

    tpath = a.tokcheck or a.src / "tokcheck/node_render.json"
    tok = dict(path=str(tpath))
    if tpath.exists():
        t = sb.read(tpath)
        want = {"cohort": sb.sha(sb.ROOT / sel["cohort"]), **{f"shard{i}": s for i, s in enumerate(shard_sha)}}
        want.update({f"historical_{n}": sb.sha(sb.HIST_LLAMA / f"{n}.json") for n in sb.HIST_LLAMA_FILES})
        hashes_ok = all(t["files"].get(k, {}).get("sha256") == v for k, v in want.items())
        tok.update(passed=t["passed"], mode=t.get("mode"), total_mismatches=t["total_mismatches"], versions=t["versions"],
                   host=t["host"], job_id=t.get("job_id"), hashes_match_local=hashes_ok,
                   tokenizer_pinned=t.get("tokenizer_sha256") == sb.LLAMA_TOKENIZER_SHA256)
        tok_ok = bool(t["passed"] and hashes_ok and t.get("mode") == "node" and tok["tokenizer_pinned"])
    else:
        tok.update(passed=False, problem="missing tokcheck report")
        tok_ok = False

    report, releases, ok = [], [], tok_ok
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    for p in plan:
        item = dict(arm=p["arm"], problems=[])
        runs = found.get(p["arm"], [])
        if len(runs) != 1:
            item.update(passed=False, problems=[f"{len(runs)} preflight results"])
            report.append(item)
            ok = False
            continue
        j = runs[0]
        c, rows = j["contract"], j["rows"]
        if not (j.get("complete") and j.get("preflight") and len(rows) == 8):
            item["problems"].append("incomplete bounded run")
        if sb.digest(c) != j["key"]:
            item["problems"].append("recorded key is not the digest of the recorded contract")
        if [r["cap"] for r in rows] != sb.PF_CAPS:
            item["problems"].append("caps differ from 1/16/64x5/2048")
        for r in rows:
            if not r["output_ids"] or len(r["output_ids"]) > r["cap"]:
                item["problems"].append(f"{r['id']}: output length")
            if not (math.isfinite(r["seconds"]) and r["seconds"] > 0):
                item["problems"].append(f"{r['id']}: timing")
            acc = r.get("acceptance_lengths") or []
            if r["cap"] == 1:
                if acc:
                    item["problems"].append(f"{r['id']}: cap-1 acceptance trace")
            elif p["method"] == "ar":
                if not acc or any(x != 1 for x in acc):
                    item["problems"].append(f"{r['id']}: AR acceptance trace")
            elif not acc or not all(1 <= x <= 16 for x in acc):
                item["problems"].append(f"{r['id']}: acceptance trace")
        if c["eval_sha"] != shard_sha[sel["preflight_shard"]]:
            item["problems"].append("eval file hash differs from local shard 0")
        for k, v in FIXED.items():
            if c.get(k) != v:
                item["problems"].append(f"contract {k}={c.get(k)!r} (expected {v!r})")
        if c["case"] != expected_case(cfg, p["method"], pf_path):
            item["problems"].append(f"case differs from the canonical T4 case: {c['case']}")
        pins = dict(warmup_sha=sb.WARMUP_SHA, bridge_generator_sha=sb.BRIDGE_SHA, upstream_sha=sb.UPSTREAM_SHA,
                    target_config_sha=sb.TARGET_CONFIG_SHA,
                    draft_config_sha=sb.DRAFT_CONFIG_SHA["native" if p["method"] == "native" else "source"],
                    versions=sb.PAPER_VERSIONS, checkpoint_sha=p["checkpoint_sha256"])
        for k, v in pins.items():
            if c.get(k) != v:
                item["problems"].append(f"contract {k}={c.get(k)!r} differs from the pinned T4 value")
        for k, v in local_code.items():
            if c["code"].get(k) != v:
                item["problems"].append(f"code hash {k} differs from the local/pinned file")
        item["problems"] += artifact_problems(c, cfg, models)
        ids = [r["id"] for r in rows]
        if ids != expected_ids:
            item["problems"].append("rows differ from the canonical preflight selection of shard 0")
        item["categories"] = sorted({cohort[i]["category"] for i in ids if i in cohort})
        if set(item["categories"]) != set(sb.GROUPS):
            item["problems"].append("preflight does not cover all six category groups")
        item["inputs_equal"] = sum(i in cohort and cohort[i]["prompt_token_ids"] == r["input_ids"] == shard0[i]["prompt_token_ids"]
                                   for i, r in zip(ids, rows))
        if item["inputs_equal"] != 8:
            item["problems"].append("prompt mismatch vs the frozen T4 cohort/shard")
        if p["method"] != "ar":
            ref, ref_name = (native, "native") if p["method"] == "mapped" else (ar, "AR")
            if ref is None:
                item["problems"].append(f"no {ref_name} preflight reference")
            else:
                R = {r["id"]: r["output_ids"] for r in ref["rows"]}
                eq, diffs = 0, {}
                for r in rows:
                    x, y = r["output_ids"], R.get(r["id"])
                    if y is not None and x[:len(y)] == y[:len(x)]:
                        eq += 1
                    else:
                        diffs[r["id"]] = dict(first_diff=first_diff(x, y or []), cap=r["cap"], category=cohort[r["id"]]["category"])
                item[f"output_prefix_equal_vs_{ref_name.lower()}"] = eq
                if diffs:
                    item["divergences"] = diffs
                if eq != 8:
                    item["problems"].append(f"{8 - eq} output prefix mismatches vs {ref_name}")
        if item["problems"] and p["arm"] in reviewed and all("output prefix mismatches" in x for x in item["problems"]):
            item["reviewed_exception"] = reviewed[p["arm"]]
            item["problems"] = []
        item["samples"] = [dict(id=r["id"], cap=r["cap"], output_tokens=len(r["output_ids"]), text=r["text"][:400])
                           for r in rows[-2:]]
        item["passed"] = not item["problems"]
        ok &= item["passed"]
        keys = []
        for k, path in enumerate(shard_paths):
            for r in p["passes"]:
                d = copy.deepcopy(c)
                d["case"]["eval"] = path
                d["eval_sha"] = shard_sha[k]
                d["timing_pass"] = r
                keys.append(dict(shard=k, timing_pass=r, key=sb.digest(d)))
        k00 = next(x["key"] for x in keys if x["shard"] == sel["preflight_shard"] and x["timing_pass"] == 0)
        if k00 != j["key"]:
            item["problems"].append("shard-0/pass-0 key differs from the preflight key")
            item["passed"] = False
            ok = False
        for x in keys:
            releases.append(dict(passed=True, manual_audit=True, contract=x["key"], preflight_key=j["key"], timestamp=now,
                                 shard=x["shard"], timing_pass=x["timing_pass"], arm=p["arm"], auditor=a.auditor,
                                 review=f"E3 Spec-Bench T4 {p['arm']}: 8 length-stratified bounded outputs on shard 0 covering "
                                        f"all six categories, prompts identical to the frozen T4 cohort, canonical T4 contract; "
                                        f"shard {x['shard']} / pass {x['timing_pass']} differ from the audited contract only in "
                                        f"case.eval, eval_sha and timing_pass. Auditor note: {a.note}"))
        item["release_keys"] = [x["key"] for x in keys]
        report.append(item)
    written = kept = 0
    if ok and not a.dry_run:
        dest = HERE / "validation"
        for r in releases:
            path = dest / f"eval_{r['contract']}_release.json"
            if path.exists():
                old = sb.read(path)
                same = all(old.get(k) == r[k] for k in ("contract", "preflight_key", "arm", "shard", "timing_pass"))
                if not same:
                    raise SystemExit(f"{path} exists with different content; releases are never overwritten")
                kept += 1
                continue
            sb.write(path, r, indent=2)
            written += 1
    sb.write(HERE / "audits/preflight_audit.json",
             dict(passed=ok, dry_run=a.dry_run, auditor=a.auditor, note=a.note, tokcheck=tok, cases=report,
                  release_count=len(releases) if ok else 0, releases_written=written, releases_kept=kept))
    print("tokcheck", {k: v for k, v in tok.items() if k != "path"})
    for i in report:
        print(f"{i['arm']:<24}", "PASS" if i["passed"] else "FAIL", i.get("inputs_equal"),
              i.get("output_prefix_equal_vs_native", i.get("output_prefix_equal_vs_ar")), i.get("categories"), i["problems"][:4])
    print("ALL PASSED" if ok else "NOT RELEASED", len(releases) if ok else 0, "releases",
          "(dry run, none written)" if a.dry_run else f"({written} written, {kept} already present)")


if __name__ == "__main__":
    main()
