#!/usr/bin/env python3
"""E3b stage A3 (CPU, 2 cores): machine audit of the complete T2 paired capture of all three domains. Never releases.

Adapted from rebuttal/runs/e3_t4_mixed_20261107/audit_collection_full.py with the T2 position rule of
dflash_matched_domain_t2_t4_20260923/audit_preflight.py (identical token IDs, no alignment): per domain the contract digest,
generation (N+16) and capture (N, nothing skipped) summaries, feature files exactly the released final selection, and for
EVERY captured record: payload keys {features, fingerprint, id, positions}, fingerprint = collection contract, id, BF16,
widths 12800 / 20480, equal row counts, ordered unique non-negative positions, and target positions == source positions ==
dflash_mse25_20260914/sampling.select_positions(historical digest(full_ids), prompt length, length, 'prompt_response')
(the canonical T2 capture rule). Finiteness on 32 deterministic records per domain, 12 decoded samples per domain,
selected positions and response tokens. Writes node_reports/collection_full_audit.json (+ log copy).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402

PAYLOAD_KEYS = ["features", "fingerprint", "id", "positions"]


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sampled(size: int, count: int) -> list[int]:
    return list(range(size)) if size <= count else sorted({round(i * (size - 1) / (count - 1)) for i in range(count)})


def record_problems(rid: str, key: str, r: dict, t: dict, u: dict, sampling, historical) -> list[str]:
    """Every per-record check of the full T2 capture (also unit-tested in tests/cpu_test.py)."""
    import torch
    item = []
    if sorted(t) != PAYLOAD_KEYS or sorted(u) != PAYLOAD_KEYS:
        item.append("payload keys")
    if t["fingerprint"] != key or u["fingerprint"] != key or t["id"] != rid or u["id"] != rid:
        item.append("fingerprint/id")
    if t["features"].dtype != torch.bfloat16 or u["features"].dtype != torch.bfloat16:
        item.append("dtype")
    if t["features"].ndim != 2 or t["features"].shape[1] != c.TARGET_WIDTH or u["features"].ndim != 2 \
            or u["features"].shape[1] != c.SOURCE_WIDTH or t["features"].shape[0] != u["features"].shape[0]:
        item.append("shape")
    full, pre = r["full_ids"], len(r["prompt_token_ids"])
    expected = sampling.select_positions(historical.digest(full), pre, len(full), "prompt_response")
    if t["positions"] != expected or u["positions"] != expected or len(expected) != t["features"].shape[0]:
        item.append("T2_sampling")
    return item


def main() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside the CPU-only Slurm audit job")
    c.verify_pins()
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(2)
    sampling = load(c.ROOT / "experiments/dflash_mse25_20260914/sampling.py", "quarter_sampling")
    historical = load(c.PHASE2 / "common.py", "historical_feature_contract")
    tokenizer = AutoTokenizer.from_pretrained(c.ROOT / c.QWEN_TOKENIZER, local_files_only=True)
    report = {"passed": True, "pair": c.PAIR, "cases": [], "unresolved_disagreements": []}
    for domain in c.DOMAINS:
        folder = c.collection_folder(domain)
        key = folder.name
        problems = []
        if c.digest(c.read(folder / "contract.json")) != key:
            problems.append("contract digest differs from folder name")
        final = c.final_ids(domain)
        frozen = {r["id"]: r for r in c.frozen_rows(domain)}
        n, total = c.COUNTS[domain], c.COUNTS[domain] + c.RESERVE
        generation = c.read(folder / "generation_summary.json")
        capture = c.read(folder / "capture_summary.json")
        if not (generation.get("complete") and generation.get("records") == total and generation.get("contract") == key):
            problems.append(f"generation summary {generation}")
        if not (capture.get("complete") and capture.get("records") == n and capture.get("contract") == key and not capture.get("skipped")):
            problems.append(f"capture summary {capture}")
        targets = {f.name.removesuffix("_target.pt"): f for f in (folder / "features").glob("*_target.pt")}
        sources = {f.name.removesuffix("_source.pt"): f for f in (folder / "features").glob("*_source.pt")}
        want = {c.stem(i) for i in final}
        if set(targets) != want or set(sources) != want:
            problems.append(f"feature files are not exactly the final selection (target {len(targets)}, source {len(sources)})")
        finiteness = set(sampled(len(final), 32))
        meta, samples, positions_total, checked = [], [], 0, 0
        for index, rid in enumerate(final):
            s = c.stem(rid)
            r = c.read(folder / "rollouts" / f"{s}.json")
            if r.get("contract") != key or r["full_ids"] != r["prompt_token_ids"] + r["output_ids"]:
                problems.append(f"{rid}: rollout contract/concatenation")
            if r["prompt_token_ids"] != frozen[rid]["prompt_token_ids_by_family"]["qwen"]:
                problems.append(f"{rid}: prompt differs from the frozen E3b row")
            meta.append((len(r["output_ids"]), rid, r))
            if s not in targets or s not in sources:
                continue
            t = torch.load(targets[s], map_location="cpu", mmap=True, weights_only=True)
            u = torch.load(sources[s], map_location="cpu", mmap=True, weights_only=True)
            item = record_problems(rid, key, r, t, u, sampling, historical)
            positions_total += len(t["positions"])
            checked += 1
            if index in finiteness:
                if not (torch.isfinite(t["features"]).all() and torch.isfinite(u["features"]).all()):
                    item.append("nonfinite")
                samples.append({"id": rid, "positions": len(t["positions"]), "target_shape": list(t["features"].shape),
                                "source_shape": list(u["features"].shape), "problems": item})
            problems.extend(f"{rid}: {x}" for x in item)
            if index % 1024 == 0:
                print(domain, index, "records audited", flush=True)
        meta.sort(key=lambda m: (m[0], m[1]))
        decoded = []
        for i in sampled(len(meta), 12):
            _, rid, r = meta[i]
            decoded.append({"id": rid, "source_row_id": r["source_row_id"], "prompt": r["messages"][0]["content"][:1500],
                            "output_tokens": len(r["output_ids"]), "finish_reason": r["finish_reason"],
                            "decoded_output": tokenizer.decode(r["output_ids"], skip_special_tokens=True)[:3000],
                            "rollout_sha256": hashlib.sha256((folder / "rollouts" / f"{c.stem(rid)}.json").read_bytes()).hexdigest()})
        report["cases"].append({
            "domain": domain, "contract": key, "final_selection_sha256": c.digest(final),
            "counts": {"final": len(final), "feature_pairs": len(set(targets) & set(sources))},
            "positions_recomputed": checked, "selected_positions": positions_total, "finiteness_checked": len(samples),
            "selected_response_tokens": sum(m[0] for m in meta), "selected_cap_hits": sum(m[2]["finish_reason"] == "length" for m in meta),
            "feature_samples": samples, "decoded_samples": decoded, "problems": sorted(set(problems))[:200],
            "problem_count": len(problems)})
        if problems:
            report["unresolved_disagreements"].append({"domain": domain, "problem_count": len(problems)})
    report["passed"] = not report["unresolved_disagreements"]
    out = c.node_report("collection_full_audit.json", report)
    print(out, "PASSED" if report["passed"] else "FAILED", report["unresolved_disagreements"], flush=True)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
