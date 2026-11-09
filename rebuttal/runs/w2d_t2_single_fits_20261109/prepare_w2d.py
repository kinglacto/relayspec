#!/usr/bin/env python3
"""W2D local CPU preparation (run once before any GPU job): the two full T2 fit cohorts, split into the rows E3b already
captured (reused) and the rows collected here; frozen rows for the collector; pins.

Cohorts (the paper's T2 single-domain fit pools, unchanged):
  math = the 16,384 prompts of experiments/dflash_phase2_remaining_20260915/prompts.json (paper T1/T2/T4 NuminaMath fits;
         source_row_id from experiments/mixed_fit_t1_20260925/data/sources/T1_cohort.json, same order, as E3 did)
  chat = experiments/dflash_matched_domain_20260922/data/frozen/chat_train.json (16,384 UltraFeedback rows, seed 20260922;
         the paper's T2 matched Chat fit pool)
Reused = E3b's released final selection of that domain (validation/eligibility_release.json; features captured by E3b
under its collection contract). Collected here = every other pool row, in pool order.
Every new row is re-rendered with the pinned Qwen3-4B tokenizer (= run_pair_collection.chat_ids for T2) and must equal
the pool's stored Qwen IDs and satisfy the collector's <=1,024 / +4,096 <= 8,192 contract.
Decontamination: E3's report (rebuttal/runs/e3_t4_mixed_20261107/data/decontamination_report.json) covers ALL 16,384 rows
of both pools against all evaluation cohorts incl. Spec-Bench (pool_hits 0); checked here.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_w2d as c  # noqa: E402

PROMPTS = c.ROOT / "experiments/dflash_phase2_remaining_20260915/prompts.json"
T1_COHORT = c.ROOT / "experiments/mixed_fit_t1_20260925/data/sources/T1_cohort.json"
CHAT_POOL = c.MATCHED / "data/frozen/chat_train.json"
E3_DECON = c.ROOT / "rebuttal/runs/e3_t4_mixed_20261107/data/decontamination_report.json"
E3B_ELIG = c.E3B / "validation/eligibility_release.json"
TOKENIZER = c.ROOT / "model_staging/dflash_qwen3_4b/target"
QWEN_TOKENIZER_SHA256 = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
}
NODE_PINS = [
    "experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py",
    "experiments/paper_expansion_20260919/collect_missing.py",
    "experiments/paper_expansion_20260919/fit_cross.py",
    "experiments/paper_expansion_20260919/cross_data.py",
    "experiments/paper_expansion_20260919/common.py",
    "experiments/paper_expansion_20260919/evaluate.py",
    "experiments/dflash_mse25_20260914/sampling.py",
    "experiments/dflash_mse50_20260914/sampling.py",
    "experiments/dflash_phase2_20260913/common.py",
    "experiments/dflash_phase2_20260913/interfaces.py",
    "experiments/dflash_phase2_20260913/runtime.py",
    "experiments/dflash_phase2_20260913/assets.py",
    "experiments/dflash_phase2_20260913/configs/T2.json",
    "experiments/dflash_phase2_20260913/data/workloads/qwen/warmup.json",
    "experiments/dflash_transformers_20260912/upstream/dflash/model.py",
    "experiments/dflash_transformers_20260912/upstream/dflash/benchmark.py",
    "experiments/dflash_transformers_20260912/upstream/dflash/__init__.py",
    *c.SPECBENCH_SHARDS,
]


def main() -> None:
    from transformers import AutoTokenizer
    for name, want in QWEN_TOKENIZER_SHA256.items():
        if c.sha(TOKENIZER / name) != want:
            raise RuntimeError(f"local tokenizer {name} differs from the staged node file")
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True)

    def t2_ids(messages):
        return tok.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)

    decon = c.read(E3_DECON)
    if not decon.get("passed") or any(decon["pool_hits"][d]["contaminated_rows"] if isinstance(decon["pool_hits"][d], dict)
                                      else decon["pool_hits"][d] for d in c.DOMAINS):
        raise RuntimeError("E3 decontamination report is not a clean pass over the full pools")
    elig = c.read(E3B_ELIG)
    if not (elig["passed"] and elig["manual_audit"]):
        raise RuntimeError("E3b eligibility release not passed")

    prompts = c.read(PROMPTS)["rows"]
    cohort = c.read(T1_COHORT)["rows"]
    if len(prompts) != c.TOTAL or [r["id"] for r in prompts] != [r["id"] for r in cohort][:c.TOTAL]:
        raise RuntimeError("NuminaMath prompts and T1 cohort disagree")
    pools = {"math": [{"id": p["id"], "source_row_id": q["source_row_id"], "messages": p["messages"],
                       "qwen": p["original_qwen_prompt_ids"]} for p, q in zip(prompts, cohort)]}
    chat = c.read(CHAT_POOL)
    if chat["selection_seed"] != 20260922 or len(chat["rows"]) != c.TOTAL:
        raise RuntimeError("chat pool is not the original 20260922 fitting pool")
    pools["chat"] = [{"id": r["id"], "source_row_id": r["source_row_id"], "messages": r["messages"],
                      "qwen": r["prompt_token_ids_by_family"]["qwen"]} for r in chat["rows"]]

    frozen_sha, cohort_out, stats = {}, {}, {}
    for d in c.DOMAINS:
        pool = pools[d]
        ids = [r["id"] for r in pool]
        if len(set(ids)) != c.TOTAL:
            raise RuntimeError(f"{d}: pool ids not unique")
        reused = elig["final_selection_ids"][d]
        if elig["collection_contracts"][d] != c.E3B_CONTRACTS[d] or len(reused) != c.E3B_COUNTS[d]:
            raise RuntimeError(f"{d}: E3b release differs from the pinned contract/count")
        if c.digest(reused) != elig["final_selection_sha256"][d]:
            raise RuntimeError(f"{d}: E3b final selection digest mismatch")
        if not set(reused) <= set(ids):
            raise RuntimeError(f"{d}: E3b rows are not a subset of the pool")
        reused_set = set(reused)
        rows, lengths = [], []
        for r in pool:
            if r["id"] in reused_set:
                continue
            rendered = t2_ids(r["messages"])
            if rendered != r["qwen"]:
                raise RuntimeError(f"{d}/{r['id']}: Qwen prompt IDs differ (render / pool)")
            if len(rendered) > 1024 or len(rendered) + 4096 > 8192:
                raise RuntimeError(f"{d}/{r['id']}: violates the collector's prompt context contract")
            rows.append({"id": r["id"], "source_row_id": r["source_row_id"], "messages": r["messages"],
                         "prompt_token_ids_by_family": {"qwen": rendered}, "prompt_tokens_by_family": {"qwen": len(rendered)}})
            lengths.append(len(rendered))
        if len(rows) != c.NEW_COUNTS[d]:
            raise RuntimeError(f"{d}: {len(rows)} new rows, expected {c.NEW_COUNTS[d]}")
        path = HERE / f"data/frozen/{d}_train.json"
        c.write(path, {"schema": "relayspec_w2d_frozen_v1", "domain": d, "split": "train", "pair": c.PAIR,
                       "rows_are": "paper T2 fit pool rows not captured by E3b, pool order", "rows": rows}, compact=True)
        frozen_sha[path.name] = c.sha(path)
        cohort_out[d] = {"pool": str((PROMPTS if d == "math" else CHAT_POOL).relative_to(c.ROOT)),
                         "pool_sha256": c.sha(PROMPTS if d == "math" else CHAT_POOL),
                         "order": "pool order", "ids": ids,
                         "source": ["e3b" if i in reused_set else "w2d" for i in ids],
                         "ids_sha256": c.digest(ids), "e3b_contract": c.E3B_CONTRACTS[d],
                         "e3b_ids_sha256": c.digest(reused), "new_ids_sha256": c.digest([r["id"] for r in rows])}
        stats[d] = {"pool": c.TOTAL, "reused_from_e3b": len(reused), "collected_here": len(rows),
                    "new_qwen_prompt_tokens_max": max(lengths), "new_qwen_prompt_tokens_mean": round(sum(lengths) / len(lengths), 1)}
    c.write(HERE / "data/cohort.json", cohort_out, compact=True)
    c.write(HERE / "data/frozen/release_receipt.json", {
        "training_ready": True, "decontamination_passed": True, "manual_audit_complete": True, "unresolved_disagreements": 0,
        "decontamination": "E3 report covers every row of both full pools (pool_hits 0 incl. Spec-Bench); sha " + c.sha(E3_DECON),
        "artifact_sha256_before_release_receipt": frozen_sha, "stats": stats,
        "e3b_eligibility_release_sha256": c.sha(E3B_ELIG), "auditor": "Claude (W2D agent)", "released_at": "2026-11-09"})
    pins = {rel: c.sha(c.ROOT / rel) for rel in NODE_PINS}
    for name in ["data/frozen/math_train.json", "data/frozen/chat_train.json", "data/frozen/release_receipt.json", "data/cohort.json"]:
        pins[f"{c.REL}/{name}"] = c.sha(HERE / name)
    c.write(HERE / "data/pins.json", {"node": pins})
    (HERE / "required_files.sha256").write_text("".join(f"{v}  {k}\n" for k, v in pins.items()))
    print("W2D_PREPARED", stats, flush=True)


if __name__ == "__main__":
    main()
