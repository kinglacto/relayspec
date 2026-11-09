#!/usr/bin/env python3
"""E3b T2 mixed export on the ORIGINAL matched CodeAlpaca prompts with the paper's matched harness, on Modal (2026-11-09;
user-approved: Modal allocation recorded as SLURM_JOB_ID=modal-<task id>).

experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py (sha b9c7e39c..., the harness of the paper's Table 3
T2 CodeAlpaca cells and of E2b's original-CodeAlpaca cell) is loaded from its original path (so its contract code_sha256
is the paper's) and its main() runs as is for --pair T2 --domain codealpaca. Only these module-level names are rebound
(as in rebuttal/runs/e3_t4_mixed_20261107/e3_eval_matched.py and rebuttal/runs/e2b_t2_refit_20261107/e2b_eval_matched.py):
  HERE            -> $E3B_MODAL_OUT (outputs evaluations/<key>/pass<R>.json on the relayspec-work volume)
  BASE            -> unchanged: experiments/dflash_matched_domain_20260922 (the paper's frozen codealpaca_{confirmation,
                     warmup}.json; their sha256 must equal E2b's Turing contract: b296114c..., 3d59b5f1...)
  checkpoint      -> the E3b mixed export rebuttal/runs/e3b_t2_mixed_20261107/fits/T2_subsetmixed_20261107_fivew/export/
                     overrides.safetensors (sha must equal E3b's export release 9943bdfa...)
  guard           -> Modal gate: SLURM_JOB_ID == 'modal-' + MODAL_TASK_ID; E3b's policy flag evaluation_authorized;
                     for mapped the released export sha; every E3b data/pins.json pin verified under the shared lock
  require_release -> Modal gate: contract diffed against E2b's Turing contract of the same method (original CodeAlpaca,
                     node08 L40S). Allowed differences only: checkpoint_sha256 (mapped: the E3b export instead of the E2b
                     refit 2dbcbe42...) and the staging receipts inside artifact_sha256. Writes <OUT>/modal_gate/<key>.json.

  e3b_modal_eval_matched.py --method {native,mapped} --timing-pass R      (pair T2 and domain codealpaca are fixed)
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "rebuttal/runs/e3b_t2_mixed_20261107"
sys.path.insert(0, str(PKG))
import common_e3b as c  # noqa: E402

OUT = Path(os.environ["E3B_MODAL_OUT"])
HARNESS = ROOT / "experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py"
HARNESS_SHA256 = "b9c7e39c65db3456e2ba527e2e5008e73d21141db992cc9a95cfbc2fb4dc326f"
REF_DIR = Path(__file__).resolve().parent / "e3b_reference"
STAGING_RECEIPTS = ("download_manifest.json", "modal_stage_receipt.json")
E2B_REFIT_SHA256 = "2dbcbe42e382dd05377e9877443991e4a34189859cb86dda4f9595f9e43c97a8"
METHOD = None


def _diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += _diff(a.get(k, "<absent>"), b.get(k, "<absent>"), f"{path}.{k}" if path else k)
        return out
    return [] if a == b else [path]


def export_path(pair: str, domain: str) -> Path:
    if (pair, domain) != ("T2", "codealpaca"):
        raise RuntimeError("T2 codealpaca only")
    return c.ROOT / c.EXPORT_REL


def modal_guard(preflight: bool) -> None:
    task = os.environ.get("MODAL_TASK_ID")
    if not task or os.environ.get("SLURM_JOB_ID") != f"modal-{task}":
        raise RuntimeError("Modal gate: SLURM_JOB_ID must be modal-<MODAL_TASK_ID>")
    if preflight:
        raise RuntimeError("Modal gate: full runs only")
    c.guard("evaluation_authorized")
    if METHOD == "mapped" and c.sha(c.ROOT / c.EXPORT_REL) != c.export_release()["export_sha256"]:
        raise RuntimeError("mapped checkpoint differs from the released E3b export")
    c.verify_pins()


def modal_require_release(path, key):
    contract = sys._getframe(1).f_locals["contract"]           # the harness main()'s contract (read only)
    if c.digest(contract) != key:
        raise RuntimeError("Modal gate: contract/key mismatch")
    ref = json.loads((REF_DIR / f"e2b_codealpaca_original_{contract['method']}_contract.json").read_text())
    problems = []
    if contract["method"] == "mapped":
        if contract["checkpoint_sha256"] != c.export_release()["export_sha256"] or ref["checkpoint_sha256"] != E2B_REFIT_SHA256:
            problems.append("checkpoint is not the released E3b export")
    art_a = {k: v for k, v in contract["artifact_sha256"].items() if Path(k).name not in STAGING_RECEIPTS}
    art_b = {k: v for k, v in ref["artifact_sha256"].items() if Path(k).name not in STAGING_RECEIPTS}
    if art_a != art_b:
        problems.append(f"artifact hashes differ: {_diff(art_a, art_b)}")
    skip = {"checkpoint_sha256", "artifact_sha256"}
    other = _diff({k: v for k, v in contract.items() if k not in skip}, {k: v for k, v in ref.items() if k not in skip})
    if other:
        problems.append(f"contract fields differ: {other}")
    receipt = dict(key=key, harness="evaluate_matched.py (t2t4)", method=contract["method"],
                   reference=f"E2b Turing original CodeAlpaca {contract['method']} (node08 L40S)", reference_key=c.digest(ref),
                   full_diff_vs_reference=_diff(contract, ref), passed=not problems, problems=problems,
                   slurm_job_id=os.environ.get("SLURM_JOB_ID"), gpu=os.environ.get("RELAYSPEC_GPU"))
    c.write(OUT / "modal_gate" / f"{key}.json", receipt)
    print("MODAL GATE", json.dumps({k: receipt[k] for k in ("key", "passed", "problems")}), flush=True)
    if problems:
        raise RuntimeError(f"Modal gate refused {key}: {problems}")


def main() -> None:
    global METHOD
    argv = sys.argv[1:]
    for bad in ("--pair", "--domain", "--preflight"):
        if bad in argv:
            raise SystemExit(f"{bad} is fixed here (T2, codealpaca, full runs)")
    METHOD = argv[argv.index("--method") + 1] if "--method" in argv else None
    if METHOD not in ("native", "mapped"):
        raise SystemExit("--method native|mapped is required")
    if c.sha(HARNESS) != HARNESS_SHA256:
        raise RuntimeError("Matched harness differs from the paper's evaluate_matched.py")
    spec = importlib.util.spec_from_file_location("e3b_modal_matched_harness", HARNESS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.HERE = OUT
    mod.checkpoint = export_path
    mod.guard = modal_guard
    mod.require_release = modal_require_release
    sys.argv = [str(HARNESS), "--pair", "T2", "--domain", "codealpaca"] + argv
    mod.main()


if __name__ == "__main__":
    main()
