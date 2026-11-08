#!/usr/bin/env python3
"""E3b stage A1 (CPU): machine audit of the bounded collection preflights (6 rollouts x 3 domains). Never releases.

Per-record checks are the UNCHANGED audit_domain() of experiments/dflash_matched_domain_t2_t4_20260923/audit_preflight.py
(HERE rebound to this package): contract key = folder name, capture summary, rollout contract, full_ids, cap and finish
contract, non-empty decoded output, feature presence, fingerprint, widths 12800 (Qwen3-4B target) / 20480 (Qwen3-8B
source), finiteness, equal position counts, and T2 positions recomputed with the canonical 25% sampler. The one-token-cap
record must have been skipped by capture().
E3b contract checks (identity with the paper's T2 collection contract 61575f88..., reference/paper_t2_collection_contract.json):
every field except scope/domain/dataset_release_sha256/train_manifest_sha256/selected_ids_sha256/selected_count must be
identical (case, all 23 artifact hashes incl. the original collector path, versions, generator, capture backend, position
sampling, cap, seed, collector/capture code hashes, llama date None); the four allowed fields must equal this package's
frozen files, N+16 and the digest of the frozen row IDs (= E3's T4 collection contracts, reference/e3_t4_identity.json).
Every stored prompt equals the frozen E3b row and decodes to the non-thinking Qwen template.
Writes node_reports/collection_preflight_audit.json (+ log copy) with decoded samples for the manual review.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402

sys.path.insert(0, str(c.T2T4))
import audit_preflight as paper_audit  # noqa: E402  (original file, unchanged)

paper_audit.HERE = c.HERE
ALLOWED = {"scope", "domain", "dataset_release_sha256", "train_manifest_sha256", "selected_ids_sha256", "selected_count"}
SKIP_REASON = "Intentional one-token cap boundary check; not a fitting record"
NON_THINKING_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def contract_problems(domain: str, contract: dict, paper: dict, e3: dict) -> list[str]:
    problems = [f"contract.{k} differs from the paper's T2 contract" for k in sorted(set(paper) | set(contract))
                if k not in ALLOWED and contract.get(k) != paper.get(k)]
    rows = c.frozen_rows(domain)
    want = {"scope": f"{c.PAIR}_matched_{domain}", "domain": domain,
            "dataset_release_sha256": c.sha(HERE / "data/frozen/release_receipt.json"),
            "train_manifest_sha256": c.sha(HERE / f"data/frozen/{domain}_train.json"),
            "selected_ids_sha256": c.digest([r["id"] for r in rows]), "selected_count": c.COUNTS[domain] + c.RESERVE}
    problems += [f"contract.{k}={contract.get(k)!r}, expected {v!r}" for k, v in want.items() if contract.get(k) != v]
    if contract.get("selected_ids_sha256") != e3["collection_contracts"][domain]["selected_ids_sha256"]:
        problems.append("selected_ids_sha256 differs from E3's T4 collection contract (not the same training rows)")
    return problems


def main() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside the CPU-only Slurm audit job")
    c.verify_pins()
    from transformers import AutoTokenizer
    paper = c.read(HERE / "reference/paper_t2_collection_contract.json")["contract"]
    e3 = c.read(HERE / "reference/e3_t4_identity.json")
    tok = AutoTokenizer.from_pretrained(c.ROOT / c.QWEN_TOKENIZER, local_files_only=True)
    domains, disagreements = [], []
    for domain in c.DOMAINS:
        report, found = paper_audit.audit_domain(c.PAIR, domain)
        folder = Path(report["folder"])
        contract = c.read(folder / "contract.json")
        rows = {r["id"]: r for r in c.frozen_rows(domain)}
        extra = contract_problems(domain, contract, paper, e3)
        generation = c.read(folder / "generation_summary.json")
        if not (generation.get("complete") and generation.get("preflight") and generation.get("records") == 6):
            extra.append(f"generation summary {generation}")
        capture = c.read(folder / "capture_summary.json")
        skipped = capture.get("skipped", [])
        if capture.get("records") != 5 or len(skipped) != 1 or skipped[0].get("reason") != SKIP_REASON:
            extra.append(f"capture summary {capture}")
        for sample in report["samples"]:
            r = c.read(folder / "rollouts" / f"{c.stem(sample['id'])}.json")
            if r["prompt_token_ids"] != rows[sample["id"]]["prompt_token_ids_by_family"]["qwen"]:
                extra.append(f"{sample['id']}: prompt IDs differ from the frozen E3b row")
            sample["prompt_template_ok"] = tok.decode(r["prompt_token_ids"], skip_special_tokens=False).endswith(NON_THINKING_SUFFIX)
            if not sample["prompt_template_ok"]:
                extra.append(f"{sample['id']}: prompt does not end with the non-thinking Qwen assistant header")
        report["e3b_contract_checks"] = extra
        report["contract_key"] = folder.name
        domains.append(report)
        disagreements += [{"domain": domain, "kind": x} for x in found] + [{"domain": domain, "kind": x} for x in extra]
    result = {"pair": c.PAIR, "passed": not disagreements, "manual_audit_complete": False,
              "sample_count": sum(len(d["samples"]) for d in domains), "domains": domains,
              "disagreements": disagreements, "paper_audit_sha256": c.sha(c.T2T4 / "audit_preflight.py")}
    if result["sample_count"] != 18:
        result["passed"] = False
        result["disagreements"].append({"kind": f"sample_count={result['sample_count']} (expected 18)"})
    out = c.node_report("collection_preflight_audit.json", result)
    print(out, "PASSED" if result["passed"] else "FAILED", result["disagreements"][:5], flush=True)
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
