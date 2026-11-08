#!/usr/bin/env python3
"""E3 stage C: the UNCHANGED canonical evaluator (experiments/paper_expansion_20260919/evaluate.py) on the ORIGINAL
Table 3/4 T4 prompts (dflash_phase2_20260913/data/workloads/llama/{math,gsm,code,chat}_confirmation.json, as named
in configs/T4.json), for the E3 mixed checkpoint (mapped) and the native Llama DFlash drafter (native).

Same pattern as mixed_fit_t1_20260925/eval_smoke.py and rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval.py.
Rebound module-level names only:
  HERE            -> this package (outputs preflight_eval/<key>/part0.json, evaluations/<key>/part0.json;
                     releases validation/eval_<key>_release.json)
  execution_guard -> this package's execution_policy.json + Slurm allocation check
  source_hashes   -> canonical hashes plus this wrapper and common_e3.py (recorded in the contract)
resolve_case, prompts, warmup, cap 2,048, temperature 0, seed 0, BF16 SDPA, source E/H facade, the live T4 tokenizer
bridge (t4/generation.py:cross_generate), the CUDA-synchronized timer and the pass-in-contract rule are the paper's.
This wrapper only refuses anything other than --pair T4 at temperature 0 and, for mapped, the E3 export.

  e3_eval.py --pair T4 --task {math,gsm,code,chat} --method {mapped,native} [--checkpoint <E3 export>]
             --temperature 0 --timing-pass R [--preflight]
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

sys.path.insert(0, str(e3.EXPANSION))
import evaluate as canonical  # noqa: E402  (performs `from common import *`)

_canonical_hashes = canonical.source_hashes


def execution_guard(preflight: bool = False) -> None:
    e3.guard("evaluation_preflight_authorized" if preflight else "evaluation_authorized")


def source_hashes():
    return dict(_canonical_hashes(), **{f"e3/{name}": e3.sha(HERE / name) for name in ("e3_eval.py", "common_e3.py")})


def check_argv(argv: list[str]) -> None:
    def value(flag):
        return argv[argv.index(flag) + 1] if flag in argv else None
    if value("--pair") != e3.PAIR or value("--temperature") not in ("0", "0.0"):
        raise SystemExit("E3 evaluates --pair T4 at --temperature 0 only")
    if value("--method") == "mapped" and value("--checkpoint") != e3.EXPORT_REL:
        raise SystemExit(f"E3 mapped runs must use --checkpoint {e3.EXPORT_REL}")
    if value("--method") not in ("mapped", "native"):
        raise SystemExit("E3 runs mapped and native only")


canonical.HERE = HERE
canonical.execution_guard = execution_guard
canonical.source_hashes = source_hashes

if __name__ == "__main__":
    check_argv(sys.argv)
    e3.verify_pins()
    canonical.main()
