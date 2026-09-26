#!/usr/bin/env python3
"""Stage (c), GPU part 1: independent exact audit of the full mixed-fit export.

Uses the UNCHANGED check_weight() from experiments/paper_expansion_20260919/audit_exports.py
(the same FP32-compose-then-BF16 exact-equality check the canonical and
matched-domain exports passed), plus: frozen fusion identical to the Qwen3-4B
DFlash fc.weight; export.json schema identical to a released matched-domain
export (so paper_expansion evaluate.py loads it as a mapped T1 checkpoint via
--checkpoint); fit summary complete at 6,144 updates. Records the export path
and sha256 in audits/export_record.json. Requires
validation/export_validation_<fit contract>_release.json.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_mixed as mx  # noqa: E402

mx.verify_pins()
sys.path.insert(0, str(mx.EXPANSION))
import audit_exports  # noqa: E402  (unchanged canonical module; only check_weight is used)

ROOT = mx.ROOT
LOGS = Path("/home/yashas.kotre/spec_decode/mixed_fit_logs")
REFERENCE_EXPORT = mx.EXPANSION / "fits/T1_subsetmatched_codealpaca_20260922_fivew/export/export.json"


def main() -> None:
    mx.guard("export_validation_authorized")
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    run = HERE / "fits" / mx.RUN_ID
    summary = mx.read(run / "summary.json")
    mx.require_release(f"export_validation_{summary['contract']}_release.json", summary["contract"])
    problems = []
    if not (summary.get("complete") and not summary.get("preflight") and summary.get("updates") == 6144):
        problems.append("full fit summary incomplete")
    config = mx.read(ROOT / "experiments/dflash_phase2_20260913/configs/T1.json")
    interface = torch.load(run / "interface.pt", weights_only=True, map_location="cpu", mmap=True)
    base = load_file(str(ROOT / config["source_draft"] / "model.safetensors"))["fc.weight"]
    if not torch.equal(interface["fusion"], base.to(interface["fusion"].dtype)):
        problems.append("frozen fusion differs from source draft fc.weight")
    expected = torch.cat([f.cuda() @ w.cuda() for f, w in zip(interface["fusion"].chunk(5, 1), interface["maps"])], 1)
    export_path = run / "export/overrides.safetensors"
    export = load_file(str(export_path))
    if set(export) != {"fc.weight"}:
        problems.append(f"unexpected export tensors {sorted(export)}")
    check = audit_exports.check_weight(export["fc.weight"], expected)  # raises on any BF16 mismatch
    export_json = mx.read(run / "export/export.json")
    reference = mx.read(REFERENCE_EXPORT)
    same = {k: export_json.get(k) == reference.get(k) for k in ("pair", "kind", "base_draft", "embedding_head_model", "layers")}
    if set(export_json) != set(reference) or not all(same.values()):
        problems.append(f"export.json schema differs from the matched-domain export: {same}")
    if export_json["expansion_contract"] != summary["contract"]:
        problems.append("export.json contract differs from the fit summary")
    record = {
        "passed": not problems,
        "problems": problems,
        "run_id": mx.RUN_ID,
        "contract": summary["contract"],
        "export_path_repo_relative": str(export_path.relative_to(ROOT)),
        "export_path_node08": f"/scratch/node08/yashas.kotre/spec_decode/{export_path.relative_to(ROOT)}",
        "overrides_sha256": mx.sha(export_path),
        "export_json_sha256": mx.sha(run / "export/export.json"),
        "interface_sha256": mx.sha(run / "interface.pt"),
        "summary_sha256": mx.sha(run / "summary.json"),
        "exact_bf16_check": check,
        "export_json": export_json,
        "reference_export_json": str(REFERENCE_EXPORT.relative_to(ROOT)),
        "updates": summary["updates"],
        "final_loss": summary["history"][-1]["loss"],
        "training_seconds": summary["training_seconds"],
        "training_gpu_hours": summary["training_gpu_hours"],
        "evaluate_usage": ("python experiments/paper_expansion_20260919/evaluate.py --pair T1 --task <math|gsm|code|chat> "
                           f"--method mapped --checkpoint {export_path.relative_to(ROOT)}  (or any wrapper that rebinds HERE)"),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    out = HERE / "audits/export_record.json"
    mx.write(out, record)
    LOGS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, LOGS / f"export_record_{os.environ.get('SLURM_JOB_ID')}.json")
    print("EXPORT", record["export_path_node08"], record["overrides_sha256"], "PASSED" if not problems else problems, flush=True)
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
