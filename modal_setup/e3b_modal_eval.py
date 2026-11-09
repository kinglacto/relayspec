#!/usr/bin/env python3
"""E3b canonical-evaluator cells on Modal (2026-11-09; user-approved: Modal allocation recorded as SLURM_JOB_ID=modal-<task id>).

Thin Modal-side wrapper of rebuttal/runs/e3b_t2_mixed_20261107/e3b_eval.py. Importing e3b_eval imports the UNCHANGED
canonical evaluator experiments/paper_expansion_20260919/evaluate.py (sha ddc05c57...) and installs E3b's resolve_case
(canonical T2 case; original_* cells evaluate configs/T2.json's own eval file, untouched). canonical.main() then runs as is.
On top of E3b's bindings this wrapper rebinds ONLY:
  HERE             -> $E3B_MODAL_OUT (output dir on the relayspec-work volume): evaluations/<key>/part0.json
  execution_guard  -> Modal gate: SLURM_JOB_ID must be 'modal-' + MODAL_TASK_ID; then E3b's own execution_guard (policy
                      flag evaluation_authorized, Slurm-id presence, for mapped the released export sha 9943bdfa..., and
                      every data/pins.json pin verified under the shared extraction lock)
  require_release  -> Modal gate (replaces the per-key manual release, which exists only for Turing keys): the contract
                      is diffed against E3b's Turing contract of the same method (original_chat pass 0, node09 L40S);
                      allowed differences only: case.eval/eval_sha (must be configs/T2.json's file for --task and its
                      pinned sha), timing_pass, one added code key (this wrapper), and the staging receipts inside
                      artifact_sha256 (Turing download_manifest.json vs Modal modal_stage_receipt.json). Every weight /
                      config / tokenizer hash, versions, cap, seed, sampler, timer, checkpoint sha and all canonical +
                      E3b code hashes must be equal. Writes <OUT>/modal_gate/<key>.json; refuses otherwise.
  source_hashes    -> E3b's source_hashes (canonical + e3b_eval.py, common_e3b.py, cohort_selection.json; releases the
                      shared lock) plus the sha256 of this wrapper
Argument checks are E3b's check_argv rule, with the arm taken from common_e3b.CELL (the registered cells incl. the
original_numina tier, which was not rendered into plan.json on Turing) instead of plan.json.

  e3b_modal_eval.py --cohort {original_chat,original_math,original_gsm} --pair T2 --task <task> --method {native,mapped}
                    [--checkpoint rebuttal/runs/e3b_t2_mixed_20261107/fits/T2_subsetmixed_20261107_fivew/export/overrides.safetensors]
                    --temperature 0 --timing-pass R
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "rebuttal/runs/e3b_t2_mixed_20261107"
sys.path.insert(0, str(PKG))
import e3b_eval  # noqa: E402  (imports common_e3b and the canonical evaluator; installs E3b's bindings)

c = e3b_eval.c
canonical = e3b_eval.canonical
OUT = Path(os.environ["E3B_MODAL_OUT"])
REF_DIR = Path(__file__).resolve().parent / "e3b_reference"     # Turing original_chat pass-0 contracts (shipped)
ALLOWED_COHORTS = ("original_chat", "original_math", "original_gsm")
STAGING_RECEIPTS = ("download_manifest.json", "modal_stage_receipt.json")
WRAPPER_KEY = "modal_setup/e3b_modal_eval.py"


def sha(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_argv(argv: list[str], cohort: str) -> dict:
    """E3b's check_argv rule with the arm from common_e3b.CELL (not plan.json)."""
    def value(flag):
        return argv[argv.index(flag) + 1] if flag in argv else None
    bad = [f for f in e3b_eval.FORBIDDEN + ("--preflight",) if f in argv]
    if bad:
        raise SystemExit(f"flags not used here: {bad}")
    if cohort not in ALLOWED_COHORTS:
        raise SystemExit(f"--cohort must be one of {ALLOWED_COHORTS}")
    cell = c.CELL[cohort]
    if value("--pair") != c.PAIR or value("--task") != cell["task"]:
        raise SystemExit(f"{cohort} runs --pair T2 --task {cell['task']} only")
    if value("--temperature") not in ("0", "0.0") or value("--seed") not in (None, "0") or value("--cap") not in (None, "2048"):
        raise SystemExit("temperature 0, seed 0, cap 2048 only (canonical T2 greedy settings)")
    method, checkpoint = value("--method"), value("--checkpoint")
    if method not in cell["arms"]:
        raise SystemExit(f"{method} is not an arm of {cohort}")
    if checkpoint != (c.EXPORT_REL if method == "mapped" else None):
        raise SystemExit(f"checkpoint must be {c.EXPORT_REL} for mapped and absent otherwise")
    timing_pass = int(value("--timing-pass") or 0)
    if timing_pass not in cell["arms"][method]:
        raise SystemExit(f"timing pass {timing_pass} is not registered for {cohort}/{method}")
    return dict(cell=cohort, method=method, checkpoint=checkpoint, passes=cell["arms"][method])


def execution_guard(preflight=False):
    task = os.environ.get("MODAL_TASK_ID")
    if not task or os.environ.get("SLURM_JOB_ID") != f"modal-{task}":
        raise RuntimeError("Modal gate: SLURM_JOB_ID must be modal-<MODAL_TASK_ID>")
    if preflight:
        raise RuntimeError("Modal gate: full runs only")
    e3b_eval.execution_guard(preflight=False)


def source_hashes():
    return dict(e3b_eval.source_hashes(), **{WRAPPER_KEY: sha(__file__)})


def _diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += _diff(a.get(k, "<absent>"), b.get(k, "<absent>"), f"{path}.{k}" if path else k)
        return out
    return [] if a == b else [path]


def require_release(path, key):
    contract = sys._getframe(1).f_locals["contract"]           # canonical main()'s contract (read only)
    if c.digest(contract) != key:
        raise RuntimeError("Modal gate: contract/key mismatch")
    ref = json.loads((REF_DIR / f"original_chat_{contract['method']}_p0_contract.json").read_text())
    cell = c.CELL[e3b_eval.COHORT]
    problems = []
    if contract["case"]["eval"] != cell["eval_files"][0]:
        problems.append("case.eval is not the registered file")
    pins = c.read(c.HERE / "data/pins.json")["node"]
    if contract["eval_sha"] != pins.get(cell["eval_files"][0]):
        problems.append("eval_sha differs from data/pins.json")
    if set(contract["code"]) - set(ref["code"]) != {WRAPPER_KEY} or set(ref["code"]) - set(contract["code"]):
        problems.append("code keys differ beyond the added wrapper key")
    if any(contract["code"][k] != v for k, v in ref["code"].items() if k in contract["code"]):
        problems.append("a canonical/E3b code hash differs")
    art_a = {k: v for k, v in contract["artifact_sha256"].items() if Path(k).name not in STAGING_RECEIPTS}
    art_b = {k: v for k, v in ref["artifact_sha256"].items() if Path(k).name not in STAGING_RECEIPTS}
    if art_a != art_b:
        problems.append(f"artifact hashes differ: {_diff(art_a, art_b)}")
    skip = {"case", "eval_sha", "timing_pass", "code", "artifact_sha256"}
    other = _diff({k: v for k, v in contract.items() if k not in skip}, {k: v for k, v in ref.items() if k not in skip})
    case_diff = [d for d in _diff(contract["case"], ref["case"]) if d != "eval"]
    if other or case_diff:
        problems.append(f"contract fields differ: {other + ['case.' + d for d in case_diff]}")
    receipt = dict(key=key, cohort=e3b_eval.COHORT, method=contract["method"], timing_pass=contract["timing_pass"],
                   reference=f"Turing E3b original_chat {contract['method']} pass 0 (node09 L40S)", reference_key=c.digest(ref),
                   full_diff_vs_reference=_diff(contract, ref), passed=not problems, problems=problems,
                   slurm_job_id=os.environ.get("SLURM_JOB_ID"), gpu=os.environ.get("RELAYSPEC_GPU"))
    c.write(OUT / "modal_gate" / f"{key}.json", receipt)
    print("MODAL GATE", json.dumps({k: receipt[k] for k in ("key", "passed", "problems")}), flush=True)
    if problems:
        raise RuntimeError(f"Modal gate refused {key}: {problems}")


canonical.HERE = OUT
canonical.execution_guard = execution_guard
canonical.require_release = require_release
canonical.source_hashes = source_hashes

if __name__ == "__main__":
    cohort = e3b_eval.pop(sys.argv, "--cohort")
    if cohort is None:
        raise SystemExit("--cohort is required")
    e3b_eval.COHORT, e3b_eval.SHARD = cohort, None
    e3b_eval.ARM = check_argv(sys.argv, cohort)
    canonical.main()
