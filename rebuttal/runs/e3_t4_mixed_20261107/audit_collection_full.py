#!/usr/bin/env python3
"""E3 stage A (CPU): machine audit of the complete T4 collection of one or all domains. Never releases.

Adapted from dflash_matched_domain_seed_extension_t2_t4_20260924/audit_full_collection.py (counts, fingerprints,
IDs, widths, row alignment, ordered unique positions; finiteness on 32 deterministic pairs; 12 decoded samples),
plus: every captured record is exactly the released final selection, every stored prompt equals the frozen E3 row,
and EVERY record's target/source positions equal the canonical 25% sampler applied to its audited cached alignment
(the same recomputation audit_preflight.py performs on the bounded records).

  audit_collection_full.py [--domain D]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

sys.path.insert(0, str(e3.T2T4))
import t4_alignment_cache as t4c  # noqa: E402

t4c.HERE = e3.HERE
PAYLOAD_KEYS = ["features", "fingerprint", "id", "positions"]


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sampled_indices(size: int, count: int) -> list[int]:
    return list(range(size)) if size <= count else sorted({round(i * (size - 1) / (count - 1)) for i in range(count)})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--domain", choices=e3.DOMAINS)
    a = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside the CPU-only Slurm audit job")
    e3.verify_pins()
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(2)
    sampling = load(e3.ROOT / "experiments/dflash_mse25_20260914/sampling.py", "quarter_sampling")
    historical = load(e3.PHASE2 / "common.py", "historical_feature_contract")
    report = {"passed": True, "pair": e3.PAIR, "cases": [], "unresolved_disagreements": []}
    for domain in ([a.domain] if a.domain else e3.DOMAINS):
        folder = e3.collection_folder(domain)
        contract = e3.read(folder / "contract.json")
        key = folder.name
        problems = []
        if e3.digest(contract) != key:
            problems.append("contract digest differs from folder name")
        release = e3.alignment_full_release(domain)
        pin = t4c.digest(t4c.descriptor(domain))
        if release["pin"] != pin:
            problems.append("alignment pin changed since release")
        final = e3.final_ids(domain)
        frozen = {r["id"]: r for r in e3.frozen_rows(domain)}
        n, total = e3.COUNTS[domain], e3.COUNTS[domain] + e3.RESERVE
        generation = e3.read(folder / "generation_summary.json")
        capture = e3.read(folder / "capture_summary.json")
        if not (generation.get("complete") and generation.get("records") == total and generation.get("contract") == key):
            problems.append(f"generation summary {generation}")
        if not (capture.get("complete") and capture.get("records") == n and capture.get("contract") == key and not capture.get("skipped")):
            problems.append(f"capture summary {capture}")
        tokenizer = AutoTokenizer.from_pretrained(e3.ROOT / contract["case"]["tokenizer"], local_files_only=True)
        rollouts = sorted((folder / "rollouts").glob("*.json"))
        targets = {f.name.removesuffix("_target.pt"): f for f in (folder / "features").glob("*_target.pt")}
        sources = {f.name.removesuffix("_source.pt"): f for f in (folder / "features").glob("*_source.pt")}
        want_stems = {e3.stem(i) for i in final}
        if len(rollouts) != total:
            problems.append(f"rollouts={len(rollouts)}")
        if set(targets) != want_stems or set(sources) != want_stems:
            problems.append(f"feature files are not exactly the final selection "
                            f"(target {len(targets)}, source {len(sources)}, wanted {len(want_stems)})")
        finiteness = set(sampled_indices(len(final), 32))
        meta, feature_samples, positions_checked = [], [], 0
        for index, rid in enumerate(final):
            s = e3.stem(rid)
            r = e3.read(folder / "rollouts" / f"{s}.json")
            if r.get("contract") != key or r["full_ids"] != r["prompt_token_ids"] + r["output_ids"]:
                problems.append(f"{rid}: rollout contract/concatenation")
            if r["prompt_token_ids"] != frozen[rid]["prompt_token_ids_by_family"]["llama"]:
                problems.append(f"{rid}: prompt differs from the frozen E3 row")
            meta.append((len(r["output_ids"]), rid, r))
            if s not in targets or s not in sources:
                continue
            t = torch.load(targets[s], map_location="cpu", mmap=True, weights_only=True)
            u = torch.load(sources[s], map_location="cpu", mmap=True, weights_only=True)
            item = []
            if sorted(t) != PAYLOAD_KEYS or sorted(u) != PAYLOAD_KEYS:
                item.append("payload keys")
            if t["fingerprint"] != key or u["fingerprint"] != key:
                item.append("fingerprint")
            if t["id"] != rid or u["id"] != rid:
                item.append("id")
            if t["features"].dtype != torch.bfloat16 or u["features"].dtype != torch.bfloat16:
                item.append("dtype")
            if t["features"].ndim != 2 or t["features"].shape[1] != e3.TARGET_WIDTH or u["features"].shape[1] != e3.SOURCE_WIDTH:
                item.append("width")
            if t["features"].shape[0] != u["features"].shape[0]:
                item.append("rows")
            for side, positions, rows in (("target", t["positions"], t["features"].shape[0]),
                                          ("source", u["positions"], u["features"].shape[0])):
                if len(positions) != rows or positions != sorted(set(positions)) or any(x < 0 for x in positions):
                    item.append(f"{side} positions")
            full, pre = r["full_ids"], len(r["prompt_token_ids"])
            aligned = t4c.read_cache(domain, full, pin)
            population = sorted(aligned["blocks"], key=lambda b: b["target_anchor"])
            npre = sum(b["target_anchor"] < pre for b in population)
            chosen = [population[i] for i in sampling.select_positions(historical.digest(full), npre, len(population), "prompt_response")]
            if t["positions"] != [b["target_anchor"] for b in chosen] or u["positions"] != [b["source_anchor"] for b in chosen]:
                item.append("T4_alignment_or_sampling")
            positions_checked += 1
            if index in finiteness:
                if not (torch.isfinite(t["features"]).all() and torch.isfinite(u["features"]).all()):
                    item.append("nonfinite")
                feature_samples.append({"id": rid, "positions": len(t["positions"]), "target_shape": list(t["features"].shape),
                                        "source_shape": list(u["features"].shape), "problems": item})
            problems.extend(f"{rid}: {x}" for x in item)
            if index % 1024 == 0:
                print(domain, index, "records audited", flush=True)
        meta.sort(key=lambda m: (m[0], m[1]))
        decoded = []
        for i in sampled_indices(len(meta), 12):
            _, rid, r = meta[i]
            decoded.append({"id": rid, "source_row_id": r["source_row_id"], "prompt": r["messages"][0]["content"][:1500],
                            "output_tokens": len(r["output_ids"]), "finish_reason": r["finish_reason"],
                            "decoded_output": tokenizer.decode(r["output_ids"], skip_special_tokens=True)[:3000],
                            "rollout_sha256": hashlib.sha256((folder / "rollouts" / f"{e3.stem(rid)}.json").read_bytes()).hexdigest()})
        response = [m[0] for m in meta]
        case = {"domain": domain, "contract": key, "pin": pin,
                "counts": {"rollouts": len(rollouts), "final": len(final), "feature_pairs": len(set(targets) & set(sources))},
                "positions_recomputed": positions_checked, "finiteness_checked": len(feature_samples),
                "final_selection_sha256": e3.digest(final),
                "selected_response_tokens": sum(response), "selected_cap_hits": sum(m[2]["finish_reason"] == "length" for m in meta),
                "feature_samples": feature_samples, "decoded_samples": decoded, "problems": sorted(set(problems))[:200],
                "problem_count": len(problems)}
        report["cases"].append(case)
        if problems:
            report["unresolved_disagreements"].append({"domain": domain, "problem_count": len(problems)})
    report["passed"] = not report["unresolved_disagreements"]
    name = f"collection_full_audit_{a.domain}.json" if a.domain else "collection_full_audit.json"
    out = e3.node_report(name, report)
    print(out, "PASSED" if report["passed"] else "FAILED", report["unresolved_disagreements"], flush=True)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
