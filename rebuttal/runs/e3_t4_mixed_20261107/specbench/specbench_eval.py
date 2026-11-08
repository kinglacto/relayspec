#!/usr/bin/env python3
"""Thin wrapper: run the UNCHANGED canonical evaluator on one 128-row Spec-Bench T4 shard.

Transposition of experiments/specbench_t1_20260925/specbench_eval.py from --pair T1 to --pair T4.
experiments/paper_expansion_20260919/evaluate.py is imported and its main() is executed as is. Only four module-level
names are rebound (the same four as the T1 package):
  resolve_case     -> the canonical T4 case (configs/T4.json: Llama-3.1-8B-Instruct target and tokenizer, native Llama
                      DFlash drafter or the Qwen3-4B DFlash drafter, layers, Qwen3-4B source model, the canonical T4
                      warmup workloads/llama/math_warmup.json) with 'eval' swapped to the selected Spec-Bench T4 shard
  HERE             -> this folder: preflight_eval/<key>/part0.json, evaluations/<key>/part0.json,
                      validation/eval_<key>_release.json
  execution_guard  -> this folder's execution_policy.json (+ mixed_arm_authorized for the E3 export, + Slurm check);
                      then takes the SHARED extraction lock (flock(2) on .rebuttal-extract.lock, which every job's
                      `flock ... tar -xf` takes exclusively) and verifies data/pins.json under it, with retries
  source_hashes    -> canonical hashes plus the sha256 of this wrapper, common_sb.py and cohort_selection.json;
                      releases the shared lock after hashing (the eval rows, eval_sha, upstream_sha and the code
                      hashes are therefore read while no re-extraction can run)
Generation, seed 0, the two 64-token warmups, the CUDA-synchronized timer, the 2,048-token cap, natural EOS, BF16 SDPA,
the source E/H facade and the live T4 tokenizer bridge (t4/generation.py:cross_generate) for mapped, and the
pass-in-contract rule are the canonical evaluator's own, exactly as in the paper's T4 cells.

Extra CLI argument: `--shard K` (0..3), consumed before the canonical parser runs; the shard is recorded in the contract
through case['eval'] and eval_sha. `--task chat` is a placeholder the canonical parser requires.
  specbench_eval.py --shard K --pair T4 --task chat --method {ar,native,mapped} [--checkpoint X]
                    --temperature 0 --timing-pass R [--preflight]
Refused before anything runs: any other pair/task/temperature/seed/cap, worker/profiling/trace/smoke/relocated-case
flags, a (method, checkpoint) pair or timing pass that is not an arm of plan.json.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_sb as sb  # noqa: E402

sys.path.insert(0, str(sb.EXPANSION))
import evaluate as canonical  # noqa: E402  (performs `from common import *`)

SELECTION = sb.read(HERE / "cohort_selection.json")
_canonical_case = canonical.resolve_case
_canonical_hashes = canonical.source_hashes
FORBIDDEN = ("--size", "--domain", "--timing-smoke", "--preflight-case", "--worker", "--workers", "--profile-bridge",
             "--trace-prompts", "--trace-only")


def _pop_shard(argv):
    if "--shard" not in argv:
        raise SystemExit("specbench_eval.py requires --shard K")
    i = argv.index("--shard")
    k = int(argv[i + 1])
    del argv[i:i + 2]
    if not 0 <= k < len(SELECTION["shards"]):
        raise SystemExit(f"--shard must be in 0..{len(SELECTION['shards']) - 1}")
    return k


SHARD = _pop_shard(sys.argv) if __name__ == "__main__" else None
ARM = None    # plan arm of this invocation (set by check_argv)
_LOCK = None  # shared extraction-lock descriptor held from execution_guard to the end of source_hashes


def check_argv(argv):
    """Refuse anything that is not a registered arm of plan.json at the canonical T4 settings. Returns the arm."""
    def value(flag):
        return argv[argv.index(flag) + 1] if flag in argv else None
    bad = [f for f in FORBIDDEN if f in argv]
    if bad:
        raise SystemExit(f"flags not used by this stage: {bad}")
    if value("--pair") != sb.PAIR or value("--task") != SELECTION["task_placeholder"]:
        raise SystemExit("this stage runs --pair T4 --task chat (placeholder) only")
    if value("--temperature") not in ("0", "0.0") or value("--seed") not in (None, "0") or value("--cap") not in (None, "2048"):
        raise SystemExit("this stage runs temperature 0, seed 0, cap 2048 only (canonical T4 greedy settings)")
    method, checkpoint = value("--method"), value("--checkpoint")
    plan = sb.read(HERE / "plan.json")
    arms = [p for p in plan if p["method"] == method and p["checkpoint"] == checkpoint]
    if len(arms) != 1:
        raise SystemExit(f"(method={method}, checkpoint={checkpoint}) is not an arm of plan.json")
    timing_pass = int(value("--timing-pass") or 0)
    if "--preflight" in argv and timing_pass != 0:
        raise SystemExit("the bounded preflight is timing pass 0")
    if timing_pass not in arms[0]["passes"]:
        raise SystemExit(f"timing pass {timing_pass} is not registered for {arms[0]['arm']}")
    return arms[0]


def resolve_case(a):
    if a.pair != sb.PAIR or a.task != SELECTION["task_placeholder"]:
        raise RuntimeError("Spec-Bench T4 stage exists only for --pair T4 --task chat (placeholder)")
    case = _canonical_case(a)
    case["eval"] = SELECTION["shards"][SHARD]
    return case


def execution_guard(preflight=False):
    global _LOCK
    sb.guard("evaluation_preflight_authorized" if preflight else "evaluation_authorized",
             mixed=bool(ARM) and ARM["arm"] == "mapped_mixed")
    if preflight and SHARD != SELECTION["preflight_shard"]:
        raise RuntimeError("bounded preflight is defined on the preflight shard only")
    _LOCK = sb.lock_shared()


def source_hashes():
    global _LOCK
    try:
        return dict(_canonical_hashes(), **{f"{sb.CODE_PREFIX}/{name}": sb.sha(HERE / name)
                                            for name in ("specbench_eval.py", "common_sb.py", "cohort_selection.json")})
    finally:
        sb.unlock(_LOCK)
        _LOCK = None


canonical.resolve_case = resolve_case
canonical.HERE = HERE
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes

if __name__ == "__main__":
    ARM = check_argv(sys.argv)
    canonical.main()
