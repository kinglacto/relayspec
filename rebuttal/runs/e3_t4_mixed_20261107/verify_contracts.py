#!/usr/bin/env python3
"""E3 stage C: prove every E3 evaluation preflight contract equals the paper's T4 contract of the same harness, cohort
and method except for checkpoint identity and timing pass (CPU, local). Adapted from
rebuttal/runs/e2a_fresh_transfer_20261106/verify_contracts.py.

References (all full, non-preflight paper runs):
  canonical: experiments/paper_expansion_20260919/evaluations/*/part0.json with case.pair T4, the same eval file,
             method and temperature 0 (the E2 NuminaMath-fit and native runs behind Tables 3/4);
  matched:   sources/paper_reference/t2t4_evaluations/*/pass*.json (read-only copies of the T4 contracts on Turing:
             ~/rebuttal_backup_20261006/node09/.../dflash_matched_domain_t2_t4_20260923/evaluations, harness b9c7e39c...).
Allowed differences: canonical {checkpoint_sha, timing_pass, code.e3/*}; matched {checkpoint_sha256}. Canonical
'code' entries other than evaluate.py/common.py/bridge_profile.py hash auxiliary scripts that the evaluator never
imports; they are listed for information. Everything else (models and every staged file hash, tokenizer, layers,
drafts, eval/warmup hashes, cap, temperature, seeds, precision, attention, timer, upstream/bridge/harness hashes,
library versions) must be identical.

Usage: verify_contracts.py <node package dir copy>
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

CRITICAL_CODE = {"code.evaluate.py", "code.common.py", "code.bridge_profile.py"}
ALLOWED = {"canonical": {"checkpoint_sha", "timing_pass"}, "matched": {"checkpoint_sha256"}}


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and k != "artifact_sha256":
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def kind(c: dict) -> str | None:
    return "canonical" if "eval_sha" in c else ("matched" if "eval_sha256" in c else None)


def sig(c: dict):
    if kind(c) == "canonical":
        return ("canonical", c["case"].get("pair"), c["case"].get("eval"), c["method"], c["temperature"])
    return ("matched", c.get("pair"), c.get("domain"), c.get("method"), c.get("temperature"))


def references() -> dict:
    refs = {}
    files = glob.glob(str(e3.EXPANSION / "evaluations/*/part0.json"))
    files += glob.glob(str(HERE / "sources/paper_reference/t2t4_evaluations/*/pass*.json"))
    for f in files:
        d = e3.read(f)
        c = d.get("contract")
        if not isinstance(c, dict) or d.get("preflight") or not d.get("complete") or kind(c) is None:
            continue
        if sig(c)[1] == e3.PAIR and c.get("method") in ("mapped", "native"):
            refs.setdefault(sig(c), []).append((f, c))
    return refs


def main() -> None:
    src = Path(sys.argv[1])
    refs = references()
    new = [e3.read(f)["contract"] for f in sorted((src / "preflight_eval").glob("*/part0.json"))]
    new += [e3.read(f)["contract"] for f in sorted((src / "matched/preflight_evaluations").glob("*/pass0.json"))]
    ok = bool(new)
    for c in new:
        s = sig(c)
        cands = refs.get(s, [])
        label = f"{s[0]} {s[2] if s[0] == 'matched' else Path(s[2]).stem} {s[3]}"
        if not cands:
            print(f"{label:<44} NO PAPER REFERENCE CONTRACT FOUND")
            ok = False
            continue

        def classify(rc):
            a, b = flat(c), flat(rc)
            diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            if s[0] == "canonical":
                diff = [k for k in diff if not k.startswith("code.e3/")]
            aux = [k for k in diff if k.startswith("code.") and k not in CRITICAL_CODE]
            bad = [k for k in diff if k not in ALLOWED[s[0]] and k not in aux]
            return diff, aux, bad, a, b

        f, rc = min(cands, key=lambda x: (len(classify(x[1])[2]), len(classify(x[1])[0])))
        diff, aux, bad, a, b = classify(rc)
        ok &= not bad
        print(f"{label:<44} vs {Path(f).parent.name[:12]} allowed-diff={[k for k in diff if k in ALLOWED[s[0]]]} "
              f"UNEXPECTED={bad if bad else 'none'}" + (f"  aux-scripts-not-imported={aux}" if aux else ""))
        for k in bad:
            print(f"      {k}: new={str(a.get(k))[:100]} paper={str(b.get(k))[:100]}")
    print("CONTRACTS IDENTICAL TO PAPER (except checkpoint identity / timing pass)" if ok else "CONTRACT DIFFERENCES FOUND")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
