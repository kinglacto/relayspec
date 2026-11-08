#!/usr/bin/env python3
"""E3b: field-by-field contract diffs against the paper's T2 records, E2b's T2 runs, E3's T4 mixed fit and the paper's T1
Table 5 Spec-Bench runs (CPU, local). Adapted from E3's verify_contracts.py and E3 specbench/verify_contracts.py.

  verify_contracts.py --stage collection <node copy>   (<copy>/preflight_pair_collection/T2/<d>/<key>/contract.json)
  verify_contracts.py --stage fit <node copy>          (<copy>/manifests/T2_mixed_20261107.json, <copy>/{preflight,fits}/<run>/summary.json)
  verify_contracts.py --stage eval <node copy> [--ref-dir DIR ...]   (<copy>/preflight_eval/*/part0.json)

collection  vs the paper's T2 collection contract 61575f88... (reference/paper_t2_collection_contract.json, reconstructed and
            digest-verified by E2b): allowed = scope, domain, dataset_release_sha256, train_manifest_sha256,
            selected_ids_sha256, selected_count; those four data fields must equal this package's frozen files and
            selected_ids_sha256 must equal E3's T4 mixed collection contract of the same domain (same training rows).
fit         manifest ID order = the released final selections in global rank order (= E3's T4 mixed manifest order when no
            reserve row is used); fit contract = fit_cross's digest recomputed; config/interface/canonical fit-source hashes =
            the paper's T2 fit reference (reference/paper_t2_fit_reference.json).
eval        every preflight contract vs
            (R1) the paper's T2 canonical contracts (experiments/paper_expansion_20260919/evaluations, Tables 3/4),
            (R2) E2b's T2 canonical contracts (node08, 2026-11-07; reference/e2b_t2_canonical_contracts.json),
            (R3) the paper's T1 Table 5 Spec-Bench contracts (experiments/specbench_t1_20260925/{ev_raw,pf_raw}),
            (R4) any --ref-dir node copy (<dir>/*/part0.json).
            Allowed differences: checkpoint identity, timing pass, this package's wrapper hashes (code.e3b_t2_mixed_20261107/*),
            and per reference class: fresh cells case.eval/eval_sha/case.fresh_cohort (R1; R2 only case.eval with an equal
            eval_sha); Spec-Bench vs R1 case.eval/eval_sha; Spec-Bench vs R3 the T1->T2 pair fields (case.target/tokenizer/
            draft/source_model/pair, target/draft config, artifact_sha256) and the T1 wrapper hashes; AR vs R1 also method
            (the paper has no canonical T2 AR run). code.* entries other than evaluate.py/common.py/bridge_profile.py hash
            auxiliary scripts the evaluator never imports (listed for information).
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402

CRITICAL = {"code.evaluate.py", "code.common.py", "code.bridge_profile.py"}
OURS = f"code.{c.CODE_PREFIX}/"
PAIR_FIELDS = {"case.target", "case.tokenizer", "case.draft", "case.source_model", "case.pair", "target_config_sha",
               "draft_config_sha", "artifact_sha256"}


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k != "artifact_sha256":
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def compare(new: dict, ref: dict, allowed: set[str], allowed_prefixes: tuple[str, ...] = ()) -> tuple[list, list, list]:
    a, b = flat(new), flat(ref)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    diff = [k for k in diff if not k.startswith(OURS)]
    aux = [k for k in diff if k.startswith("code.") and k not in CRITICAL and not k.startswith(allowed_prefixes)]
    bad = [k for k in diff if k not in allowed and k not in aux and not k.startswith(allowed_prefixes)]
    return diff, aux, bad


# ---------------------------------------------------------------------------------------------------- collection
def stage_collection(src: Path) -> bool:
    paper = c.read(HERE / "reference/paper_t2_collection_contract.json")["contract"]
    e3 = c.read(HERE / "reference/e3_t4_identity.json")["collection_contracts"]
    allowed = {"scope", "domain", "dataset_release_sha256", "train_manifest_sha256", "selected_ids_sha256", "selected_count"}
    ok = True
    for d in c.DOMAINS:
        files = sorted(glob.glob(str(src / f"preflight_pair_collection/{c.PAIR}/{d}/*/contract.json")))
        if len(files) != 1:
            print(f"{d:<11} expected one preflight contract, found {len(files)}")
            ok = False
            continue
        new = c.read(files[0])
        key = c.digest(new)
        _, _, bad = compare(new, paper, allowed)
        rows = c.read(HERE / f"data/frozen/{d}_train.json")["rows"]
        want = {"scope": f"T2_matched_{d}", "domain": d, "dataset_release_sha256": c.sha(HERE / "data/frozen/release_receipt.json"),
                "train_manifest_sha256": c.sha(HERE / f"data/frozen/{d}_train.json"),
                "selected_ids_sha256": c.digest([r["id"] for r in rows]), "selected_count": len(rows)}
        bad += [f"{k}={new.get(k)!r} expected {v!r}" for k, v in want.items() if new.get(k) != v]
        if new.get("selected_ids_sha256") != e3[d]["selected_ids_sha256"] or new.get("selected_count") != e3[d]["selected_count"]:
            bad.append("selected IDs differ from E3's T4 mixed collection contract")
        if Path(files[0]).parent.name != key:
            bad.append("folder name != digest(contract)")
        ok &= not bad
        print(f"{d:<11} key {key[:12]} vs paper T2 61575f88: allowed={sorted(allowed)} UNEXPECTED={bad or 'none'}; "
              f"selected IDs = E3 T4 {e3[d]['key'][:12]}: {not bad}")
    print("COLLECTION CONTRACTS IDENTICAL TO THE PAPER'S T2 CONTRACT (except the pre-registered data fields)" if ok
          else "COLLECTION CONTRACT DIFFERENCES FOUND")
    return ok


# ---------------------------------------------------------------------------------------------------- fit
def stage_fit(src: Path) -> bool:
    import build_manifest
    import e3b_fit
    ref = c.read(HERE / "reference/paper_t2_fit_reference.json")
    e3 = c.read(HERE / "reference/e3_t4_identity.json")["fit_manifest"]
    m = c.read(src / f"manifests/{c.PAIR}_mixed_20261107.json")
    problems = []
    elig = c.require_release(HERE / "validation/eligibility_release.json")
    finals = elig["final_selection_ids"]
    order = [rid for _, rid in build_manifest.ordered(finals)]
    ids = [i["id"] for i in m["items"]]
    if ids != order:
        problems.append("manifest ID order differs from the released final selections in rank order")
    no_reserve = not any(elig["reserve_ids_used"].values())
    same_as_e3 = c.digest(ids) == e3["id_order_sha256"]
    if no_reserve and not same_as_e3:
        problems.append("no reserve row used but the ID order differs from E3's T4 mixed manifest")
    if any(set(i) != {"id", "target_path", "source_path", "fraction", "segment"} or i["fraction"] != 0.25
           or i["segment"] != "prompt_response" for i in m["items"]):
        problems.append("manifest item format differs from build_fit_manifest.py")
    if (m["pair"], m["fraction"], m["subset_seed"], m["preflight_only"]) != (c.PAIR, 0.25, c.SUBSET_SEED, False):
        problems.append("manifest header")
    config_sha = c.sha(c.PHASE2 / "configs/T2.json")
    interface_sha = c.sha(c.PHASE2 / "interfaces.py")
    if config_sha != ref["config_sha256"] or interface_sha != ref["interface_sha256"]:
        problems.append("T2 config / interfaces.py differ from the paper's T2 fit")
    sources = e3b_fit.sources()
    for rel in ("experiments/paper_expansion_20260919/fit_cross.py", "experiments/paper_expansion_20260919/cross_data.py",
                "experiments/paper_expansion_20260919/common.py", "experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py"):
        if sources[rel] != ref["sources"][rel]:
            problems.append(f"{rel} differs from the paper's T2 fit source")
    recomputed = c.digest(dict(manifest=m, config=c.read(c.PHASE2 / "configs/T2.json"), sources=sources, interface_sha=interface_sha))
    summaries = [p for p in (src / "preflight" / c.RUN_ID / "summary.json", src / "fits" / c.RUN_ID / "summary.json") if p.is_file()]
    for p in summaries:
        if c.read(p).get("contract") != recomputed:
            problems.append(f"{p.parent.parent.name}: summary contract != fit_cross formula on (manifest, T2.json, sources, interfaces)")
    print(f"manifest items {len(ids)}; id_order {c.digest(ids)[:12]} (E3 T4 {e3['id_order_sha256'][:12]}, identical={same_as_e3}, "
          f"reserves used={not no_reserve}); fit contract {recomputed[:12]} checked in {len(summaries)} summaries")
    print("FIT INPUTS MATCH THE PAPER'S T2 RECIPE AND E3'S ROW ORDER" if not problems else f"FIT DIFFERENCES: {problems}")
    return not problems


# ---------------------------------------------------------------------------------------------------- eval
def load_refs(ref_dirs: list[Path]) -> dict[str, list[tuple[str, dict]]]:
    refs = {"R1": [], "R2": [], "R3": [], "R4": []}
    for f in glob.glob(str(c.EXPANSION / "evaluations/*/part0.json")):
        d = c.read(f)
        k = d.get("contract", {})
        if d.get("complete") and not d.get("preflight") and k.get("case", {}).get("pair") == c.PAIR and k.get("temperature") == 0.0:
            refs["R1"].append((f, k))
    for name, v in c.read(HERE / "reference/e2b_t2_canonical_contracts.json")["runs"].items():
        refs["R2"].append((f"e2b:{name}", v["contract"]))
    for f in glob.glob(str(c.T1SB / "ev_raw/*/part0.json")) + glob.glob(str(c.T1SB / "pf_raw/*/part0.json")):
        refs["R3"].append((f, c.read(f)["contract"]))
    for dd in ref_dirs:
        for f in glob.glob(str(dd / "*/part0.json")):
            refs["R4"].append((f, c.read(f)["contract"]))
    return refs


def cell_of(k: dict) -> str:
    case = k["case"]
    if case.get("fresh_cohort"):
        return f"fresh_{case['fresh_cohort']}"
    if case["eval"] in c.SPECBENCH_SHARDS:
        return "specbench"
    return "original_" + Path(case["eval"]).name.split("_")[0]


def stage_eval(src: Path, ref_dirs: list[Path]) -> bool:
    refs = load_refs(ref_dirs)
    new = [c.read(f)["contract"] for f in sorted((src / "preflight_eval").glob("*/part0.json"))]
    ok = bool(new)
    base_allowed = {"checkpoint_sha", "timing_pass"}
    for k in new:
        cell, method = cell_of(k), k["method"]
        checks = []   # (label, candidates, allowed, prefixes, extra requirement)
        if cell.startswith("original_"):
            checks.append(("R1 paper T2", [r for r in refs["R1"] if r[1]["case"]["eval"] == k["case"]["eval"] and r[1]["method"] == method],
                           base_allowed, ()))
            checks.append(("R2 E2b T2", [r for r in refs["R2"] if r[1]["case"]["eval"] == k["case"]["eval"] and r[1]["method"] == method],
                           base_allowed, ()))
        elif cell.startswith("fresh_"):
            checks.append(("R1 paper T2", [r for r in refs["R1"] if r[1]["method"] == method],
                           base_allowed | {"case.eval", "eval_sha", "case.fresh_cohort"}, ()))
            checks.append(("R2 E2b T2 fresh", [r for r in refs["R2"] if r[1]["method"] == method and r[1]["eval_sha"] == k["eval_sha"]
                                               and r[1]["case"].get("fresh_cohort") == k["case"].get("fresh_cohort")],
                           base_allowed | {"case.eval"}, ()))
        else:
            t1m = {"ar": "ar", "native": "native", "mapped": "mapped"}[method]
            checks.append(("R3 paper T1 Table 5", [r for r in refs["R3"] if r[1]["case"]["eval"] == k["case"]["eval"] and r[1]["method"] == t1m],
                           base_allowed | PAIR_FIELDS, ("code.specbench_t1_20260925/",)))
            r1 = [r for r in refs["R1"] if r[1]["method"] == (method if method != "ar" else "mapped")]
            checks.append(("R1 paper T2", r1, base_allowed | {"case.eval", "eval_sha"} | ({"method"} if method == "ar" else set()), ()))
        checks.append(("R4 --ref-dir", [r for r in refs["R4"] if r[1]["case"].get("pair") == c.PAIR and r[1]["method"] == method
                                        and r[1]["case"].get("eval") == k["case"]["eval"]], base_allowed, ()))
        for label, cands, allowed, prefixes in checks:
            if not cands:
                if not label.startswith(("R2", "R4")):   # R2 exists only for code cells; R4 only when given
                    print(f"{cell:<18}{method:<7}{label:<22} NO REFERENCE CONTRACT FOUND")
                    ok = False
                continue
            best = min(cands, key=lambda r: (len(compare(k, r[1], allowed, prefixes)[2]), len(compare(k, r[1], allowed, prefixes)[0])))
            diff, aux, bad = compare(k, best[1], allowed, prefixes)
            ok &= not bad
            print(f"{cell:<18}{method:<7}{label:<22} vs {Path(best[0]).parent.name[:12] if '/' in best[0] else best[0]:<22} "
                  f"allowed={[x for x in diff if x in allowed or x.startswith(prefixes)]} UNEXPECTED={bad or 'none'}"
                  + (f" aux-not-imported={aux}" if aux else ""))
            for x in bad[:6]:
                print(f"      {x}: new={str(flat(k).get(x))[:90]} ref={str(flat(best[1]).get(x))[:90]}")
    print("CONTRACTS CONSISTENT WITH THE PAPER'S T2 / T1-TABLE-5 AND E2b CONTRACTS (only pre-registered differences)" if ok
          else "CONTRACT DIFFERENCES FOUND")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["collection", "fit", "eval"])
    ap.add_argument("src", type=Path)
    ap.add_argument("--ref-dir", type=Path, action="append", default=[])
    a = ap.parse_args()
    ok = {"collection": lambda: stage_collection(a.src), "fit": lambda: stage_fit(a.src),
          "eval": lambda: stage_eval(a.src, a.ref_dir)}[a.stage]()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
