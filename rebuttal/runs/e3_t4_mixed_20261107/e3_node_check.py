#!/usr/bin/env python3
"""E3 stage A0 (CPU, 2 cores): read-only readiness check on the compute node before any GPU job. Never releases.

Checks: reused code pins (data/pins.json "node"); every file the E3 jobs open is present in the extracted bundle
(incl. the mse25/mse50 sampler trees); the staging receipt; tokenizer/config hashes of the T4 models equal the staged
expected hashes; library versions equal those recorded in the paper's T4 contracts; the E3 frozen rows re-render
byte-identically with the node tokenizer and per-domain Llama date; free space on node scratch.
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
import common_e3 as e3  # noqa: E402

PAPER_VERSIONS = {"torch": "2.13.0+cu129", "transformers": "5.16.1", "vllm": "0.28.0+cu129", "peft": "0.20.0",
                  "safetensors": "0.8.0", "tokenizers": "0.23.1"}
NEEDED = [
    "experiments/paper_expansion_20260919/collect_missing.py",
    "experiments/dflash_mse25_20260914/sampling.py",
    "experiments/dflash_mse50_20260914/sampling.py",
    *[f"{e3.REL}/matched/data/frozen/{d}_{s}.json" for d in ("codealpaca", "chat") for s in ("confirmation", "warmup")],
    "experiments/dflash_phase2_20260913/t4/upstream/experiments/handoff_transfer/cross/alignment.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/t4_alignment_cache.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/build_t4_alignment_cache.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/audit_preflight.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py",
    f"{e3.REL}/data/frozen/math_train.json",
    f"{e3.REL}/data/frozen/codealpaca_train.json",
    f"{e3.REL}/data/frozen/chat_train.json",
    f"{e3.REL}/validation/selection_release.json",
    "model_staging/rebuttal_stage_receipt.json",
]


def main() -> None:
    e3.guard("collection_preflight_authorized")
    problems = []
    try:
        e3.verify_pins()
    except RuntimeError as error:
        problems.append(str(error))
    missing = [p for p in NEEDED if not (e3.ROOT / p).is_file()]
    problems += [f"missing {p}" for p in missing]
    expected = e3.read(HERE / "data/expected_model_hashes_t4.json")["files"]
    small = {k: v for k, v in expected.items() if not k.endswith(".safetensors")}
    for key, want in small.items():
        path = e3.ROOT / "model_staging" / key
        if not path.is_file() or e3.sha(path) != want:
            problems.append(f"staged {key} missing or hash differs")
    weights = {k: (e3.ROOT / "model_staging" / k).stat().st_size if (e3.ROOT / "model_staging" / k).is_file() else None
               for k in expected if k.endswith(".safetensors")}
    problems += [f"staged weight {k} missing" for k, v in weights.items() if v is None]
    versions = {name: importlib.metadata.version(name) for name in PAPER_VERSIONS}
    problems += [f"{n}=={versions[n]} differs from the paper's {v}" for n, v in PAPER_VERSIONS.items() if versions[n] != v]
    rendering = {}
    if not missing:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(e3.ROOT / "model_staging/phase2_llama/llama8-source", local_files_only=True)
        for domain in e3.DOMAINS:
            rows = e3.frozen_rows(domain)
            bad = [r["id"] for r in rows if tok.apply_chat_template(
                r["messages"], tokenize=True, return_dict=False, add_generation_prompt=True,
                date_string=e3.LLAMA_DATE[domain]) != r["prompt_token_ids_by_family"]["llama"]]
            if domain == "math":  # the NuminaMath fits rendered without date_string
                bad += [r["id"] for r in rows if tok.apply_chat_template(
                    r["messages"], tokenize=True, return_dict=False, add_generation_prompt=True,
                    enable_thinking=False) != r["prompt_token_ids_by_family"]["llama"]]
            rendering[domain] = {"rows": len(rows), "mismatches": len(bad)}
            problems += [f"{domain}: {len(bad)} prompts re-render differently on the node"] if bad else []
    free = shutil.disk_usage(e3.ROOT).free
    if free < 400 * 2**30:  # README: ~210 GiB of new features/rollouts/caches expected
        problems.append(f"only {free / 2**30:.0f} GiB free on node scratch (need >= 400 GiB incl. margin)")
    result = {"passed": not problems, "problems": problems, "versions": versions, "rendering": rendering,
              "free_gib": round(free / 2**30, 1), "weights_bytes": weights, "root": str(e3.ROOT),
              "python": sys.version, "slurm_job": os.environ.get("SLURM_JOB_ID")}
    out = e3.node_report("node_check.json", result)
    print(out, "PASSED" if result["passed"] else "FAILED", problems[:8], flush=True)
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
