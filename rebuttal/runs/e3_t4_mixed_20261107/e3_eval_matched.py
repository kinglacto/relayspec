#!/usr/bin/env python3
"""E3 stage C: the ORIGINAL T4 matched-domain harness, unmodified, on the ORIGINAL matched CodeAlpaca and Chat
confirmation prompts (the cells of Table 3 "same dataset" and Table 4 "CodeAlpaca").

experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py is loaded from its original path (so its
recorded code_sha256 is the paper's b9c7e39c...) and its main() runs as is. Only these module-level names are
rebound before main(), as in rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval_matched.py:
  HERE / BASE -> rebuttal/runs/e3_t4_mixed_20261107/matched (outputs preflight_evaluations/, evaluations/; releases
                 matched/validation/eval_<key>_release.json; data/frozen/ holds BYTE-IDENTICAL copies of the ORIGINAL
                 dflash_matched_domain_20260922 {codealpaca,chat}_{confirmation,warmup}.json, verified by sha256 here,
                 so eval_sha256/warmup_sha256 in the contract equal the paper's)
  checkpoint  -> the E3 mixed export (fits/T4_subsetmixed_20261107_fivew/export/overrides.safetensors)
  guard       -> this package's execution_policy.json + Slurm allocation check
Prompt rendering (Llama date 22 Sep 2026), warmup, seed 42, facade, T4 bridge, timer and cap are the harness's.

  e3_eval_matched.py --pair T4 --domain {codealpaca,chat} --method {mapped,native} --timing-pass R [--preflight]
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_e3 as e3  # noqa: E402

MATCHED_OUT = e3.MATCHED_COPY


def export_path(pair: str, domain: str) -> Path:
    if pair != e3.PAIR:
        raise RuntimeError("E3 has a T4 checkpoint only")
    return e3.ROOT / e3.EXPORT_REL


def policy_guard(preflight: bool) -> None:
    e3.guard("evaluation_preflight_authorized" if preflight else "evaluation_authorized")


def load_harness():
    if e3.sha(e3.MATCHED_HARNESS) != e3.MATCHED_HARNESS_SHA256:
        raise RuntimeError("Matched harness differs from the paper's evaluate_matched.py")
    spec = importlib.util.spec_from_file_location("matched_harness_t2t4", e3.MATCHED_HARNESS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, want in e3.MATCHED_COPY_SHA256.items():
        if e3.sha(MATCHED_OUT / "data/frozen" / name) != want:
            raise RuntimeError(f"matched/data/frozen/{name} is not the paper's file")
    mod.HERE = MATCHED_OUT
    mod.BASE = MATCHED_OUT
    mod.checkpoint = export_path
    mod.guard = policy_guard
    return mod


def main() -> None:
    argv = sys.argv
    if argv[argv.index("--pair") + 1] != e3.PAIR or argv[argv.index("--method") + 1] not in ("mapped", "native"):
        raise SystemExit("E3 runs --pair T4 with --method mapped|native only")
    e3.verify_pins()
    load_harness().main()


if __name__ == "__main__":
    main()
