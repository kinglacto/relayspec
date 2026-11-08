#!/usr/bin/env python3
"""E3b stage C: the UNCHANGED canonical evaluator (experiments/paper_expansion_20260919/evaluate.py, sha ddc05c57...) for
every E3b cell: Spec-Bench (the paper's Table 5 shards), the E2a fresh cohorts and the original T2 workloads.

Same pattern as experiments/specbench_t1_20260925/specbench_eval.py (Table 5), rebuttal/runs/e2a_fresh_transfer_20261106/
e2a_eval.py and E3's specbench_eval.py. evaluate.py is imported and its main() runs as is; only four module-level names
are rebound:
  resolve_case     -> the canonical T2 case (configs/T2.json: Qwen3-4B target and tokenizer, native Qwen3-4B DFlash drafter
                      or the Qwen3-8B DFlash source drafter, layers [1,9,17,25,33], Qwen3-8B source model, warmup
                      workloads/qwen/warmup.json) with 'eval' swapped as the cell registers it:
                        fresh_*     -> fresh/qwen/<cohort>_fresh.json + 'fresh_cohort' marker (E2a/E2b convention)
                        original_*  -> untouched (the paper's own T2 eval file for --task)
                        specbench   -> experiments/specbench_t1_20260925/data/shards/specbench_t1_shard<K>.json
  HERE             -> this package (preflight_eval/<key>/part0.json, evaluations/<key>/part0.json,
                      validation/eval_<key>_release.json)
  execution_guard  -> this package's policy flag + Slurm check (+ for mapped: the manual export release and the export's
                      sha256); then takes the SHARED extraction lock and verifies data/pins.json under it, with retries
  source_hashes    -> canonical hashes plus the sha256 of this wrapper, common_e3b.py and cohort_selection.json; releases
                      the lock (eval rows, eval_sha, checkpoint/config/upstream hashes and code hashes are read locked)
Generation, seed 0, the two 64-token warmups, the CUDA-synchronized timer, the 2,048-token cap, natural EOS, BF16 SDPA,
the source embedding/head facade for mapped and the pass-in-contract rule are the canonical evaluator's own, exactly as in
the paper's T2 cells (Tables 3/4) and the paper's Table 5.

  e3b_eval.py --cohort <cell> [--shard K] --pair T2 --task <task> --method {ar,native,mapped}
              [--checkpoint rebuttal/runs/e3b_t2_mixed_20261107/fits/T2_subsetmixed_20261107_fivew/export/overrides.safetensors]
              --temperature 0 --timing-pass R [--preflight]
Refused before anything runs: any other pair/task/temperature/seed/cap, worker/profiling/trace/smoke/relocated-case flags,
a (cell, method, checkpoint) that is not an arm of plan.json, an unregistered pass, a preflight on a pass other than 0 or
(Spec-Bench) on a shard other than 0.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402

sys.path.insert(0, str(c.EXPANSION))
import evaluate as canonical  # noqa: E402  (performs `from common import *`)

_canonical_case = canonical.resolve_case
_canonical_hashes = canonical.source_hashes
FORBIDDEN = ("--size", "--domain", "--timing-smoke", "--preflight-case", "--worker", "--workers", "--profile-bridge",
             "--trace-prompts", "--trace-only")
WRAPPER_FILES = ("e3b_eval.py", "common_e3b.py", "cohort_selection.json")
COHORT, SHARD, ARM, _LOCK = None, None, None, None


def pop(argv: list[str], flag: str) -> str | None:
    if flag not in argv:
        return None
    i = argv.index(flag)
    value = argv[i + 1]
    del argv[i:i + 2]
    return value


def check_argv(argv: list[str], cohort: str, shard: int | None) -> dict:
    """Refuse anything that is not a registered arm of plan.json at the canonical T2 greedy settings. Returns the arm."""
    def value(flag):
        return argv[argv.index(flag) + 1] if flag in argv else None
    bad = [f for f in FORBIDDEN if f in argv]
    if bad:
        raise SystemExit(f"flags not used by E3b: {bad}")
    cell = c.CELL.get(cohort)
    if cell is None:
        raise SystemExit(f"unknown --cohort {cohort}")
    if value("--pair") != c.PAIR or value("--task") != cell["task"]:
        raise SystemExit(f"{cohort} runs --pair T2 --task {cell['task']} only")
    if value("--temperature") not in ("0", "0.0") or value("--seed") not in (None, "0") or value("--cap") not in (None, "2048"):
        raise SystemExit("E3b runs temperature 0, seed 0, cap 2048 only (canonical T2 greedy settings)")
    if (cell["kind"] == "specbench") != (shard is not None):
        raise SystemExit("--shard is required for (and only for) the Spec-Bench cell")
    if shard is not None and not 0 <= shard < len(cell["eval_files"]):
        raise SystemExit("--shard must be 0..3")
    method, checkpoint = value("--method"), value("--checkpoint")
    plan = c.read(HERE / "plan.json")
    arms = [p for p in plan if p["cell"] == cohort and p["method"] == method and p["checkpoint"] == checkpoint]
    if len(arms) != 1:
        raise SystemExit(f"({cohort}, method={method}, checkpoint={checkpoint}) is not an arm of plan.json")
    timing_pass = int(value("--timing-pass") or 0)
    if "--preflight" in argv and (timing_pass != 0 or (shard is not None and shard != c.SPECBENCH_PREFLIGHT_SHARD)):
        raise SystemExit("the bounded preflight is timing pass 0 (Spec-Bench: shard 0)")
    if timing_pass not in arms[0]["passes"]:
        raise SystemExit(f"timing pass {timing_pass} is not registered for {cohort}/{method}")
    return arms[0]


def resolve_case(a):
    cell = c.CELL[COHORT]
    if a.pair != c.PAIR or a.task != cell["task"]:
        raise RuntimeError("E3b cells run --pair T2 with the registered task only")
    case = _canonical_case(a)
    if cell["kind"] == "fresh":
        case["eval"] = cell["eval_files"][0]
        case["fresh_cohort"] = cell["fresh_cohort"]
    elif cell["kind"] == "specbench":
        case["eval"] = cell["eval_files"][SHARD]
    elif case["eval"] != cell["eval_files"][0]:
        raise RuntimeError("original cell must evaluate the paper's own T2 eval file")
    return case


def execution_guard(preflight=False):
    global _LOCK
    c.guard("evaluation_preflight_authorized" if preflight else "evaluation_authorized")
    if ARM is None:
        raise RuntimeError("arm not checked (run e3b_eval.py as a script)")
    if ARM["method"] == "mapped":
        release = c.export_release()
        if c.sha(c.ROOT / c.EXPORT_REL) != release["export_sha256"]:
            raise RuntimeError("mapped checkpoint differs from the released E3b export")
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
    COHORT = pop(sys.argv, "--cohort")
    shard = pop(sys.argv, "--shard")
    SHARD = int(shard) if shard is not None else None
    if COHORT is None:
        raise SystemExit("--cohort is required")
    ARM = check_argv(sys.argv, COHORT, SHARD)
    canonical.main()
