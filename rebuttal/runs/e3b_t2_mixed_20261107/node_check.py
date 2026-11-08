#!/usr/bin/env python3
"""E3b stage A0 (CPU, 2 cores): read-only readiness check on the compute node before any GPU job. Never releases.

Checks: every pinned node file (data/pins.json "node": reused paper code, configs, workloads, the paper's Spec-Bench shards,
this package's frozen rows and fresh cohorts) under the shared extraction lock; the staging receipt and the small staged
Qwen3-4B/Qwen3-8B file hashes equal rebuttal/runs/node_stage_20261106/expected_model_hashes.json (the paper's T2 records),
weights present; library versions equal those in the paper's T2 contracts; every training prompt (16,432 rows) and every
evaluation prompt (5 fresh cohorts, 4 original T2 workloads + warmup, 4 Spec-Bench shards) re-renders byte-identically
with the STAGED Qwen3-4B tokenizer (T2 rendering: add_generation_prompt=True, enable_thinking=False); free space.
Writes node_reports/node_check.json (+ log copy). Flag: collection_preflight_authorized.
"""

from __future__ import annotations

import importlib.metadata
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402

QWEN_DIRS = ("dflash_qwen3_4b/target", "dflash_qwen3_4b/draft", "dflash_qwen3_8b/target", "dflash_qwen3_8b/draft")
NEED_GIB = 350   # README 5: ~245 GiB of features + rollouts/caches expected


def main() -> None:
    c.guard("collection_preflight_authorized")
    problems = []
    try:
        c.verify_pins()
    except RuntimeError as error:
        problems.append(str(error)[:2000])
    for rel in ("model_staging/rebuttal_stage_receipt.json", f"{c.REL}/validation/selection_release.json"):
        if not (c.ROOT / rel).is_file():
            problems.append(f"missing {rel}")
    expected = c.read(c.STAGING_HASHES)
    receipt = c.read(c.ROOT / "model_staging/rebuttal_stage_receipt.json") if \
        (c.ROOT / "model_staging/rebuttal_stage_receipt.json").is_file() else {}
    weights = {}
    for d in QWEN_DIRS:
        files = {k.split("/", 2)[2]: v for k, v in expected.items() if k.startswith(d + "/")}
        if receipt.get(d, {}).get("files") != files:
            problems.append(f"staging receipt for {d} differs from the expected hashes")
        for name, want in files.items():
            path = c.ROOT / "model_staging" / d / name
            if name.endswith(".safetensors"):
                weights[f"{d}/{name}"] = path.stat().st_size if path.is_file() else None
                if not path.is_file():
                    problems.append(f"staged weight {d}/{name} missing")
            elif not path.is_file() or c.sha(path) != want:
                problems.append(f"staged {d}/{name} missing or hash differs")
    versions = {n: importlib.metadata.version(n) for n in c.PAPER_VERSIONS}
    problems += [f"{n}=={versions[n]} differs from the paper's {v}" for n, v in c.PAPER_VERSIONS.items() if versions[n] != v]
    rendering = {}
    if not problems:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(c.ROOT / c.QWEN_TOKENIZER, local_files_only=True)

        def ids(messages):
            return tok.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True,
                                           enable_thinking=False)
        for d in c.DOMAINS:
            rows = c.frozen_rows(d)
            bad = [r["id"] for r in rows if ids(r["messages"]) != r["prompt_token_ids_by_family"]["qwen"]]
            rendering[f"train/{d}"] = {"rows": len(rows), "mismatches": len(bad)}
        files = {cell["cell"] + "/" + Path(f).name: f for cell in c.CELLS for f in cell["eval_files"]}
        files["warmup"] = c.CANONICAL_WARMUP
        for name, rel in files.items():
            rows = c.read(c.ROOT / rel)
            bad = [r["id"] for r in rows if ids(r["messages"]) != r["prompt_token_ids"]]
            rendering[name] = {"rows": len(rows), "mismatches": len(bad)}
        problems += [f"{k}: {v['mismatches']} prompts re-render differently on the node" for k, v in rendering.items() if v["mismatches"]]
    free = shutil.disk_usage(c.ROOT).free
    if free < NEED_GIB * 2**30:
        problems.append(f"only {free / 2**30:.0f} GiB free on node scratch (need >= {NEED_GIB} GiB)")
    result = {"passed": not problems, "problems": problems, "versions": versions, "rendering": rendering,
              "free_gib": round(free / 2**30, 1), "weights_bytes": weights, "root": str(c.ROOT), "node": os.uname().nodename,
              "python": sys.version, "slurm_job": os.environ.get("SLURM_JOB_ID")}
    out = c.node_report("node_check.json", result)
    print(out, "PASSED" if result["passed"] else "FAILED", problems[:8], flush=True)
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
