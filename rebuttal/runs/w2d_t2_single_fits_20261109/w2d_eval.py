#!/usr/bin/env python3
"""W2D stage C: the UNCHANGED canonical evaluator (experiments/paper_expansion_20260919/evaluate.py) on Spec-Bench (the
paper's Table 5 shards, used in place), exactly E3b's `specbench` cell (e3b_eval.py), for the arms native, mapped (W2D math
fit) and mapped (W2D chat fit). Only four module-level names of evaluate.py are rebound (as in E3b):
  resolve_case     -> the canonical T2 case with case['eval'] = specbench_t1_shard<K>.json
  HERE             -> this package (preflight_eval/<key>/part0.json, evaluations/<key>/part0.json,
                      validation/eval_<key>_release.json)
  execution_guard  -> this package's policy flag + Slurm check (+ for mapped: the fit's final summary and export exist);
                      then the SHARED extraction lock is taken and data/pins.json verified under it
  source_hashes    -> canonical hashes plus the sha256 of this wrapper and common_w2d.py; releases the lock

  w2d_eval.py --cohort specbench --shard K --pair T2 --task chat --method {native,mapped}
              [--checkpoint rebuttal/runs/w2d_t2_single_fits_20261109/fits/<run_id>/export/overrides.safetensors]
              --temperature 0 --timing-pass R [--preflight]
Refused: any other pair/task/temperature/seed/cap, worker/profiling/trace flags, an unregistered (method, checkpoint), a
pass outside 0..2, a preflight other than pass 0 / shard 0.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_w2d as c  # noqa: E402

sys.path.insert(0, str(c.EXPANSION))
import evaluate as canonical  # noqa: E402

_canonical_case = canonical.resolve_case
_canonical_hashes = canonical.source_hashes
FORBIDDEN = ("--size", "--domain", "--timing-smoke", "--preflight-case", "--worker", "--workers", "--profile-bridge",
             "--trace-prompts", "--trace-only")
WRAPPER_FILES = ("w2d_eval.py", "common_w2d.py")
ARMS = {("native", None): "native", **{("mapped", c.EXPORT_REL[d]): d for d in c.DOMAINS}}
PASSES = (0, 1, 2)
SHARD, ARM, _LOCK = None, None, None


def pop(argv, flag):
    if flag not in argv:
        return None
    i = argv.index(flag)
    value = argv[i + 1]
    del argv[i:i + 2]
    return value


def check_argv(argv, cohort, shard):
    def value(flag):
        return argv[argv.index(flag) + 1] if flag in argv else None
    bad = [f for f in FORBIDDEN if f in argv]
    if bad:
        raise SystemExit(f"flags not used by W2D: {bad}")
    if cohort != "specbench" or shard is None or not 0 <= shard < 4:
        raise SystemExit("W2D evaluates --cohort specbench --shard 0..3 only")
    if value("--pair") != c.PAIR or value("--task") != "chat":
        raise SystemExit("--pair T2 --task chat only")
    if value("--temperature") not in ("0", "0.0") or value("--seed") not in (None, "0") or value("--cap") not in (None, "2048"):
        raise SystemExit("temperature 0, seed 0, cap 2048 only")
    arm = ARMS.get((value("--method"), value("--checkpoint")))
    if arm is None:
        raise SystemExit("not a registered W2D arm")
    timing_pass = int(value("--timing-pass") or 0)
    if timing_pass not in PASSES:
        raise SystemExit("unregistered timing pass")
    if "--preflight" in argv and (timing_pass != 0 or shard != 0):
        raise SystemExit("the bounded preflight is timing pass 0, shard 0")
    return {"arm": arm, "method": value("--method"), "checkpoint": value("--checkpoint")}


def resolve_case(a):
    if a.pair != c.PAIR or a.task != "chat":
        raise RuntimeError("W2D runs --pair T2 --task chat only")
    case = _canonical_case(a)
    case["eval"] = c.SPECBENCH_SHARDS[SHARD]
    return case


def execution_guard(preflight=False):
    global _LOCK
    c.guard("evaluation_preflight_authorized" if preflight else "evaluation_authorized")
    if ARM is None:
        raise RuntimeError("arm not checked (run w2d_eval.py as a script)")
    if ARM["method"] == "mapped":
        d = ARM["arm"]
        summary = c.read(HERE / "fits" / c.RUN_ID[d] / "summary.json")
        if not (summary.get("complete") and not summary.get("preflight") and summary.get("updates") == 6144):
            raise RuntimeError(f"{d} fit not complete")
        if not (c.ROOT / c.EXPORT_REL[d]).is_file():
            raise RuntimeError("export missing")
    _LOCK = c.lock_shared()


def source_hashes():
    global _LOCK
    try:
        return dict(_canonical_hashes(), **{f"{c.CODE_PREFIX}/{name}": c.sha(HERE / name) for name in WRAPPER_FILES})
    finally:
        c.unlock(_LOCK)
        _LOCK = None


canonical.resolve_case = resolve_case
canonical.HERE = HERE
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes

if __name__ == "__main__":
    cohort = pop(sys.argv, "--cohort")
    shard = pop(sys.argv, "--shard")
    SHARD = int(shard) if shard is not None else None
    ARM = check_argv(sys.argv, cohort, SHARD)
    canonical.main()
