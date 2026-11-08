#!/usr/bin/env python3
"""E3 stage A (CPU): machine audit of the bounded collection preflights (6 rollouts x 3 domains). Never releases.

Per-record checks are the UNCHANGED audit_domain() of experiments/dflash_matched_domain_t2_t4_20260923/audit_preflight.py
(HERE rebound to this package): contract key = folder name, capture summary, rollout contract, full_ids, cap and
finish contract, non-empty decoded output, feature presence, fingerprint, widths 20480/12800, finiteness, equal
position counts, and T4 positions recomputed from the canonical aligned_blocks + 25% sampler. The one-token-cap
record must have been skipped by capture().
E3-specific contract checks: the per-domain Llama date (system header decoded from every prompt), stored prompt IDs
identical to the frozen E3 rows, dataset/manifest hashes of THIS package, selected count N+16, collector/capture code
hashes equal to the pinned originals, the collector's artifact list keeps its original path, and every model file
hash equal to the staged expected hash (= the paper's T4 collections).
Writes node_reports/collection_preflight_audit.json (+ log copy) with decoded samples for the manual review.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

sys.path.insert(0, str(e3.T2T4))
import audit_preflight as paper_audit  # noqa: E402  (original file, unchanged)

paper_audit.HERE = e3.HERE

PAPER_GENERATOR = "vLLM greedy BF16; TP1; 128 sequences; 8192 batch tokens; prefix cache disabled"
PAPER_CAPTURE = "Transformers BF16 SDPA; paired target/source teacher-forced passes"


def main() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside the CPU-only Slurm audit job")
    pins = e3.verify_pins()
    from transformers import AutoTokenizer
    expected_models = e3.read(HERE / "data/expected_model_hashes_t4.json")["files"]
    receipt_sha = e3.sha(HERE / "data/frozen/release_receipt.json")
    domains, disagreements = [], []
    for domain in e3.DOMAINS:
        report, found = paper_audit.audit_domain(e3.PAIR, domain)
        folder = Path(report["folder"])
        contract = e3.read(folder / "contract.json")
        rows = {r["id"]: r for r in e3.frozen_rows(domain)}
        tok = AutoTokenizer.from_pretrained(e3.ROOT / contract["case"]["tokenizer"], local_files_only=True)
        extra = []
        want = {
            "llama_template_date": e3.LLAMA_DATE[domain],
            "dataset_release_sha256": receipt_sha,
            "train_manifest_sha256": e3.sha(HERE / f"data/frozen/{domain}_train.json"),
            "selected_count": e3.COUNTS[domain] + e3.RESERVE,
            "selected_ids_sha256": e3.digest(list(rows)),
            "code_sha256": pins["experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py"],
            "upstream_collector_sha256": pins["experiments/paper_expansion_20260919/collect_missing.py"],
            "response_cap": 4096, "seed": 42, "generator": PAPER_GENERATOR, "capture_backend": PAPER_CAPTURE,
        }
        extra += [f"contract.{k}={contract.get(k)!r} expected {v!r}" for k, v in want.items() if contract.get(k) != v]
        artifacts = contract["artifacts"]
        original = str(e3.T2T4 / "run_pair_collection.py")
        if artifacts.get(original) != want["code_sha256"] or str(HERE / "run_pair_collection.py") in artifacts:
            extra.append("collector artifact path/hash is not the original file")
        staged = {p.split("model_staging/", 1)[1]: h for p, h in artifacts.items() if "model_staging/" in p}
        extra += [f"model file {k} hash differs from the staged expected hash" for k, h in staged.items()
                  if expected_models.get(k) != h]
        if not any(k.endswith(".safetensors") for k in staged):
            extra.append("no model weights pinned in the contract")
        generation = e3.read(folder / "generation_summary.json")
        if not (generation.get("complete") and generation.get("preflight") and generation.get("records") == 6):
            extra.append(f"generation summary {generation}")
        capture = e3.read(folder / "capture_summary.json")
        skipped = capture.get("skipped", [])
        if capture.get("records") != 5 or len(skipped) != 1 or \
                skipped[0].get("reason") != "Intentional one-token cap boundary check; not a fitting record":
            extra.append(f"capture summary {capture}")
        header = f"Today Date: {e3.LLAMA_DATE[domain]}\n"
        for sample in report["samples"]:
            r = e3.read(folder / "rollouts" / f"{e3.stem(sample['id'])}.json")
            if r["prompt_token_ids"] != rows[sample["id"]]["prompt_token_ids_by_family"]["llama"]:
                extra.append(f"{sample['id']}: prompt IDs differ from the frozen E3 row")
            decoded = tok.decode(r["prompt_token_ids"], skip_special_tokens=False)
            sample["prompt_header_ok"] = header in decoded.split("<|eot_id|>", 1)[0]
            if not sample["prompt_header_ok"]:
                extra.append(f"{sample['id']}: system header does not carry {header.strip()!r}")
        report["e3_contract_checks"] = extra
        report["contract_key"] = folder.name
        domains.append(report)
        disagreements += [{"domain": domain, "kind": x} for x in found] + [{"domain": domain, "kind": x} for x in extra]
    result = {"pair": e3.PAIR, "passed": not disagreements, "manual_audit_complete": False,
              "sample_count": sum(len(d["samples"]) for d in domains), "domains": domains,
              "disagreements": disagreements, "paper_audit_sha256": e3.sha(e3.T2T4 / "audit_preflight.py")}
    if result["sample_count"] != 18:
        result["passed"] = False
        result["disagreements"].append({"kind": f"sample_count={result['sample_count']} (expected 18)"})
    out = e3.node_report("collection_preflight_audit.json", result)
    print(out, "PASSED" if result["passed"] else "FAILED", result["disagreements"][:5], flush=True)
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
