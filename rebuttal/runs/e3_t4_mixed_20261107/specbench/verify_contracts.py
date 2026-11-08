#!/usr/bin/env python3
"""Contract diff of every Spec-Bench T4 preflight contract against the paper's records (CPU only, local).

Usage: verify_contracts.py <node copy of this folder> [--ref-dir DIR ...]
For each new preflight contract (src/preflight_eval/*/part0.json) two reference families are diffed field by field
(nested; artifact_sha256 compared as one value):
  (A) the paper's T1 Spec-Bench contracts (experiments/specbench_t1_20260925/pf_raw/*/part0.json: the Table 5 preflights,
      same harness/wrapper design, same method). Allowed to differ ONLY:
        pair      case.{target,tokenizer,draft,layers,warmup,pair}, target_config_sha, draft_config_sha, warmup_sha,
                  bridge_generator_sha, artifact_sha256 (the T4 models/bridge/warmup instead of T1's)
        prompt    case.eval, eval_sha
        checkpoint checkpoint_sha
        pass      timing_pass
        wrapper   code.specbench_t1_20260925/* <-> code.e3_t4_mixed_20261107/specbench/* (wrapper/selection identity)
  (B) the canonical T4 contracts: the paper's T4 runs (experiments/paper_expansion_20260919/evaluations/*/part0.json,
      case.pair T4, temperature 0, complete, not preflight; the Table 3/4 NuminaMath-fit and native runs) plus any
      canonical T4 contract found under --ref-dir (e.g. node copies of E2a's or E3's preflight_eval/evaluations).
      Allowed to differ ONLY: prompt (case.eval, eval_sha, case.fresh_cohort), checkpoint (checkpoint_sha), pass
      (timing_pass), wrapper code keys (code.<package>/*). AR has no T4 canonical run in the paper; it is diffed against
      the T4 mapped contracts, where `method` is additionally allowed (AR's case equals mapped's in evaluate.py).
In both, `code.<name>` entries other than evaluate.py/common.py/bridge_profile.py hash auxiliary scripts of
paper_expansion_20260919 that the evaluator never imports; they are listed for information (as in E2a/E3).
Everything else (cap, temperature, seed policy, timer, precision, attention, engine, upstream DFlash hash, canonical
evaluator hashes, library versions, smoke/trace/profile flags, and for (B) every model/bridge/warmup hash) must be identical.
Prints CONTRACTS CONSISTENT ... and exits 0, or lists every unexpected field and exits 1. Writes audits/contract_diff.json.
"""
import argparse
import glob
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_sb as sb  # noqa: E402

CRITICAL_CODE = {"code.evaluate.py", "code.common.py", "code.bridge_profile.py"}
PAIR_FIELDS = {"case.target", "case.tokenizer", "case.draft", "case.layers", "case.warmup", "case.pair",
               "target_config_sha", "draft_config_sha", "warmup_sha", "bridge_generator_sha", "artifact_sha256"}
PROMPT = {"case.eval", "eval_sha", "case.fresh_cohort"}
CHECKPOINT = {"checkpoint_sha"}
PASS = {"timing_pass"}


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and k != "artifact_sha256":
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def is_wrapper_code(k):
    return k.startswith("code.") and "/" in k   # package wrapper/selection entries (code.<package>/<file>)


def load(pattern_list, pair, need_complete=True):
    out = []
    for pat in pattern_list:
        for f in glob.glob(pat, recursive=True):
            try:
                d = sb.read(f)
            except Exception:
                continue
            c = d.get("contract") if isinstance(d, dict) else None
            if not isinstance(c, dict) or "eval_sha" not in c or c.get("case", {}).get("pair") != pair:
                continue
            if c.get("temperature") != 0.0 or (need_complete and not d.get("complete")):
                continue
            out.append((f, c, bool(d.get("preflight"))))
    return out


def classify(new, ref, allowed):
    a, b = flat(new), flat(ref)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    wrapper = [k for k in diff if is_wrapper_code(k)]
    aux = [k for k in diff if k.startswith("code.") and k not in CRITICAL_CODE and k not in wrapper]
    bad = [k for k in diff if k not in allowed and k not in wrapper and k not in aux]
    return dict(diff=diff, allowed=[k for k in diff if k in allowed], wrapper=wrapper, aux=aux, bad=bad, a=a, b=b)


def best(new, cands, allowed):
    scored = [(f, classify(new, c, allowed)) for f, c, _ in cands]
    return min(scored, key=lambda x: (len(x[1]["bad"]), len(x[1]["diff"])), default=(None, None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--ref-dir", type=Path, action="append", default=[])
    a = ap.parse_args()
    t1 = load([str(sb.T1SB / "pf_raw/*/part0.json")], "T1", need_complete=True)
    t4 = [x for x in load([str(sb.EXPANSION / "evaluations/*/part0.json")], "T4") if not x[2]]
    for d in a.ref_dir:
        t4 += load([str(d / "**/preflight_eval/*/part0.json"), str(d / "**/evaluations/*/part0.json"),
                    str(d / "preflight_eval/*/part0.json"), str(d / "evaluations/*/part0.json")], "T4")
    t4 = list({f: (f, c, p) for f, c, p in t4}.values())
    new = [(f, sb.read(f)["contract"]) for f in sorted((a.src / "preflight_eval").glob("*/part0.json"))]
    ok = bool(new)
    out = []
    for f, c in new:
        method = c["method"]
        label = f"{method:<7} {str(c.get('checkpoint_sha'))[:12]:<12}"
        row = dict(file=str(f), method=method, checkpoint_sha=c.get("checkpoint_sha"))
        # (A) T1 Spec-Bench, same method
        cands = [x for x in t1 if x[1]["method"] == method]
        ref_f, r = best(c, cands, PAIR_FIELDS | PROMPT | CHECKPOINT | PASS)
        if r is None:
            print(f"{label} (A) NO T1 SPEC-BENCH REFERENCE")
            ok = False
        else:
            ok &= not r["bad"]
            row["vs_t1_specbench"] = dict(reference=ref_f, allowed=r["allowed"], wrapper=r["wrapper"], aux=r["aux"], unexpected=r["bad"])
            print(f"{label} (A) vs T1 Spec-Bench {Path(ref_f).parent.name[:12]}: allowed={r['allowed']} "
                  f"UNEXPECTED={r['bad'] or 'none'}")
            for k in r["bad"]:
                print(f"      {k}: new={str(r['a'].get(k))[:100]} ref={str(r['b'].get(k))[:100]}")
        # (B) canonical T4, same method (AR: vs mapped, method allowed)
        allowed_b = PROMPT | CHECKPOINT | PASS | ({"method"} if method == "ar" else set())
        cands = [x for x in t4 if x[1]["method"] == (method if method != "ar" else "mapped")]
        ref_f, r = best(c, cands, allowed_b)
        if r is None:
            print(f"{label} (B) NO CANONICAL T4 REFERENCE")
            ok = False
        else:
            ok &= not r["bad"]
            row["vs_t4_canonical"] = dict(reference=ref_f, allowed=r["allowed"], wrapper=r["wrapper"], aux=r["aux"], unexpected=r["bad"])
            print(f"{label} (B) vs T4 canonical {Path(ref_f).parent.name[:12]}: allowed={r['allowed']} "
                  f"UNEXPECTED={r['bad'] or 'none'}" + (f"  aux-scripts-not-imported={r['aux']}" if r["aux"] else ""))
            for k in r["bad"]:
                print(f"      {k}: new={str(r['a'].get(k))[:100]} ref={str(r['b'].get(k))[:100]}")
        out.append(row)
    sb.write(HERE / "audits/contract_diff.json", dict(passed=ok, t1_references=len(t1), t4_references=len(t4), contracts=out))
    print("CONTRACTS CONSISTENT: only pair/prompt/checkpoint/pass (+wrapper identity) differ" if ok else "CONTRACT DIFFERENCES FOUND")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
