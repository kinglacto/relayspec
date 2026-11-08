#!/usr/bin/env python3
"""Node-side prerequisite check, run by every GPU job right after bundle extraction, UNDER the shared extraction lock
(`flock -s .rebuttal-extract.lock`), in a retry loop in the sbatch script (a concurrent re-extraction briefly removes
files). CPU only; reads files, writes nothing.

  node_check.py --arm ARM --stage {preflight,full}

  * stage flag (and mixed_arm_authorized for mapped_mixed) true in this folder's execution_policy.json; Slurm job;
  * every file in data/pins.json (canonical evaluator, upstream DFlash, T4 bridge, T4 config/warmup, frozen shards and
    cohort) has its pinned sha256;
  * the staged Llama tokenizer files equal the pinned revision-4699cc75 hashes;
  * ARM is an arm of plan.json; mapped: the checkpoint exists and its sha256 equals the plan's (for mapped_mixed also
    E3's export release: passed, same path, same sha256);
  * full stage: a staged release exists for every (shard, pass) of ARM in validation/.
"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_sb as sb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--stage", choices=["preflight", "full"], required=True)
    a = ap.parse_args()
    plan = {p["arm"]: p for p in sb.read(HERE / "plan.json")}
    if a.arm not in plan:
        raise SystemExit(f"{a.arm} is not an arm of plan.json")
    arm = plan[a.arm]
    sb.guard("evaluation_preflight_authorized" if a.stage == "preflight" else "evaluation_authorized",
             mixed=a.arm == "mapped_mixed")
    bad = sb.pin_mismatches()
    if bad:
        raise SystemExit(f"pinned sources differ: {bad}")
    for name, want in sb.LLAMA_TOKENIZER_SHA256.items():
        if sb.sha(sb.LLAMA_TOKENIZER_NODE / name) != want:
            raise SystemExit(f"staged Llama tokenizer file {name} differs from the pinned revision")
    if arm["method"] == "mapped":
        path = sb.ROOT / arm["checkpoint"] if not arm["checkpoint"].startswith("/") else Path(arm["checkpoint"])
        if not path.is_file() or sb.sha(path) != arm["checkpoint_sha256"]:
            raise SystemExit(f"checkpoint {path} missing or sha256 differs from the plan")
        if a.arm == "mapped_mixed":
            release = sb.e3_export_release()
            if release["export_sha256"] != arm["checkpoint_sha256"]:
                raise SystemExit("plan sha256 of mapped_mixed differs from E3's export release")
    if a.stage == "full":
        have = set()
        for f in (HERE / "validation").glob("eval_*_release.json"):
            r = sb.read(f)
            if r.get("arm") == a.arm and r.get("passed") and r.get("manual_audit") and f.name == f"eval_{r['contract']}_release.json":
                have.add((r["shard"], r["timing_pass"]))
        want = {(k, p) for k in range(sb.SHARDS) for p in arm["passes"]}
        if not want <= have:
            raise SystemExit(f"missing staged releases for {a.arm}: {sorted(want - have)}")
    print("NODE_CHECK_OK", a.arm, a.stage, flush=True)


if __name__ == "__main__":
    main()
