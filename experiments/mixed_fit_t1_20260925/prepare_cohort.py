#!/usr/bin/env python3
"""Freeze the mixed 16,384-trajectory T1 cohort and its decontamination report (CPU, local).

Launches nothing and touches no GPU. Inputs are the three EXISTING T1
target-generated (Qwen3-8B, greedy, thinking off, 4,096 cap) fitting cohorts:

  math        the 16,384 NuminaMath trajectories behind T1_mse25_n16384_e3_lr0.001
              (phase2_shared_audit/T1/cohort.json, same IDs/order as
              dflash_phase2_remaining_20260915/prompts.json)
  codealpaca  dflash_matched_domain_20260922/data/frozen/codealpaca_train.json (seed 20260922)
  chat        dflash_matched_domain_20260922/data/frozen/chat_train.json       (seed 20260922)

Every pool row is ranked by sha256("20260925-mixed:<domain>:<id>") (ascending
hex). Rows with ANY contamination hit against the evaluation cohorts below are
removed from the pool first; the first 5,462/5,461/5,461 remaining rows are
kept. Match levels: record ID; exact user text (sha256); matched-domain
normalization (NFKC + whitespace collapse, identical to
dflash_matched_domain_20260922/prepare_datasets.normalize_prompt); aggressive
normalization (NFKC, casefold, math answer-format suffix removed, all
non-alphanumerics removed); exact Qwen prompt token IDs; and, for Spec-Bench,
normalized substring containment in either direction (>= 40 aggressive chars).

Usage:
  python prepare_cohort.py                         # selection + decontamination report
  python prepare_cohort.py --tokens-sha256 FILE    # additionally pin sha256 of every
                                                   # selected math tokens file (sha256sum output)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_mixed import (COUNTS, DOMAINS, MATCHED, MATCHED_CONTRACTS, MATH_COHORT,  # noqa: E402
                          MATH_COHORT_SHA256, ROOT, SELECTION_SALT, TOTAL, rank, read, sha, stem, write)

SUFFIX = "Solve the problem and put your final answer within \\boxed{}."
PROMPTS = ROOT / "experiments/dflash_phase2_remaining_20260915/prompts.json"
COHORT_COPY = HERE / "data/sources/T1_cohort.json"
SPECBENCH = HERE / "data/sources/specbench_question.jsonl"

EVAL_FILES = {
    # Table 1 T1 workloads (MATH / GSM8K / LiveCodeBench / Chat): confirmation, development, warmup.
    **{f"phase2_qwen/{p.stem}": p for p in sorted((ROOT / "experiments/dflash_phase2_20260913/data/workloads/qwen").glob("*.json"))},
    **{f"phase2_llama/{p.stem}": p for p in sorted((ROOT / "experiments/dflash_phase2_20260913/data/workloads/llama").glob("*.json"))},
    # Matched-domain held-out cohorts (CodeAlpaca publisher-test cohort, UltraFeedback chat cohort).
    **{f"matched_frozen/{d}_{s}": MATCHED / f"data/frozen/{d}_{s}.json"
       for d in ("codealpaca", "chat") for s in ("confirmation", "development", "warmup")},
    **{f"matched_source/{d}_{s}": MATCHED / f"data/source_manifests/{d}_{s}.json"
       for d in ("codealpaca", "chat") for s in ("confirmation", "development", "warmup")},
    # Fresh confirmation cohorts and the LongBench native-only check.
    **{f"fresh/{p.stem}": p for p in sorted((ROOT / "experiments/fresh_cohort_20260925/data").glob("*_fresh*.json"))},
    "longbench/buckets": ROOT / "experiments/longbench_check_20260925/data/longbench_buckets.json",
    "longbench/warmup": ROOT / "experiments/longbench_check_20260925/data/warmup.json",
}


def norm1(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split())


def norm2(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace(SUFFIX, " ").casefold()
    return re.sub(r"[\W_]+", "", text)


def h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def user_texts(row: dict) -> list[str]:
    messages = row.get("messages")
    if isinstance(messages, list):
        texts = [m["content"] for m in messages if m.get("role") == "user"]
        return texts + (["\n".join(texts)] if len(texts) > 1 else [])
    if "turns" in row:
        return list(row["turns"]) + (["\n".join(row["turns"])] if len(row["turns"]) > 1 else [])
    raise ValueError(f"No prompt text in {sorted(row)}")


def eval_rows(path: Path) -> list[dict]:
    data = read(path)
    rows = data["rows"] if isinstance(data, dict) else data
    out = []
    for row in rows:
        ids = {str(row[k]) for k in ("id", "group_id", "source_row_id") if k in row}
        tokens = row.get("prompt_token_ids")
        out.append({"ids": ids, "texts": user_texts(row), "tokens": tuple(tokens) if tokens else None})
    return out


def keys(texts: list[str]) -> dict[str, set[str]]:
    return {"exact": {h(t) for t in texts}, "norm1": {h(norm1(t)) for t in texts},
            "norm2": {h(norm2(t)) for t in texts if norm2(t)}}


def load_pools() -> dict[str, list[dict]]:
    if sha(COHORT_COPY) != MATH_COHORT_SHA256:
        raise RuntimeError("Local T1 cohort copy differs from the pinned node cohort")
    cohort = read(COHORT_COPY)["rows"]
    prompts = read(PROMPTS)["rows"]
    if [r["id"] for r in cohort] != [r["id"] for r in prompts] or len(cohort) != TOTAL:
        raise RuntimeError("T1 cohort and prompt manifest disagree")
    pools = {"math": []}
    for c, p in zip(cohort, prompts):
        if len(p["messages"]) != 1 or p["messages"][0]["role"] != "user":
            raise RuntimeError("Unexpected math message structure")
        pools["math"].append({
            "id": c["id"], "source_row_id": c["source_row_id"], "token_hash": c["token_hash"],
            "tokens_file": c["tokens_file"], "length": c["length"], "response_length": c["response_length"],
            "prompt_length": len(p["original_qwen_prompt_ids"]), "messages": p["messages"],
            "prompt_token_ids": p["original_qwen_prompt_ids"],
        })
        if c["length"] - c["response_length"] != len(p["original_qwen_prompt_ids"]):
            raise RuntimeError(f"Prompt length disagreement for {c['id']}")
    for domain in ("codealpaca", "chat"):
        frozen = read(MATCHED / f"data/frozen/{domain}_train.json")
        if frozen["selection_seed"] != 20260922 or len(frozen["rows"]) != TOTAL:
            raise RuntimeError(f"{domain}: not the original 20260922 fitting subset")
        pools[domain] = []
        for r in frozen["rows"]:
            if h(norm1(r["messages"][0]["content"])) != r["normalized_prompt_sha256"]:
                raise RuntimeError("norm1 does not reproduce the matched-domain normalized hash")
            pools[domain].append({
                "id": r["id"], "source_row_id": r["source_row_id"], "messages": r["messages"],
                "prompt_token_ids": r["prompt_token_ids_by_family"]["qwen"],
            })
    return pools


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens-sha256", help="sha256sum output for the selected math tokens files")
    args = parser.parse_args()
    pools = load_pools()
    all_ids = [r["id"] for d in DOMAINS for r in pools[d]]
    if len(set(all_ids)) != len(all_ids):
        raise RuntimeError("Record IDs collide across domains")

    evals = {name: eval_rows(path) for name, path in EVAL_FILES.items()}
    spec = [json.loads(line) for line in SPECBENCH.read_text().splitlines() if line.strip()]
    evals["specbench/question"] = [{"ids": {f"specbench/{q['question_id']}"}, "texts": user_texts(q),
                                    "tokens": None, "category": q["category"]} for q in spec]
    spec_norm = sorted({norm2(t) for q in evals["specbench/question"] for t in q["texts"] if len(norm2(t)) >= 40})

    index = {}
    for name, rows in evals.items():
        k = {"ids": set(), "exact": set(), "norm1": set(), "norm2": set(), "tokens": set()}
        for row in rows:
            k["ids"] |= row["ids"]
            for level, values in keys(row["texts"]).items():
                k[level] |= values
            if row["tokens"]:
                k["tokens"].add(row["tokens"])
        index[name] = k

    report = {"eval_cohorts": {name: {"path": str(EVAL_FILES[name].relative_to(ROOT)) if name in EVAL_FILES
                                      else str(SPECBENCH.relative_to(ROOT)),
                                      "sha256": sha(EVAL_FILES[name]) if name in EVAL_FILES else sha(SPECBENCH),
                                      "rows": len(evals[name])} for name in evals},
              "specbench_source": "/tmp/claude-1000/-home-yashas-spec-decode/21fb1e72-e09d-480d-94b9-cfda34abfae5/scratchpad/specbench_question.jsonl (copied verbatim)",
              "levels": ["id", "exact", "norm1", "norm2", "tokens", "specbench_containment"],
              "pool_hits": {}, "hit_examples": [], "selected_hits": {}}
    contaminated = {d: set() for d in DOMAINS}
    for domain in DOMAINS:
        counts = {}
        for r in pools[domain]:
            texts = [m["content"] for m in r["messages"] if m["role"] == "user"]
            mine = keys(texts)
            n2 = [norm2(t) for t in texts]
            for name, k in index.items():
                levels = []
                if r["id"] in k["ids"] or str(r["source_row_id"]) in k["ids"]:
                    levels.append("id")
                levels += [lvl for lvl in ("exact", "norm1", "norm2") if mine[lvl] & k[lvl]]
                if tuple(r["prompt_token_ids"]) in k["tokens"]:
                    levels.append("tokens")
                if name == "specbench/question":
                    if any((s in t) or (len(t) >= 40 and t in s) for t in n2 for s in spec_norm):
                        levels.append("specbench_containment")
                for lvl in levels:
                    counts.setdefault(name, {}).setdefault(lvl, 0)
                    counts[name][lvl] += 1
                if levels:
                    contaminated[domain].add(r["id"])
                    if len(report["hit_examples"]) < 200:
                        report["hit_examples"].append({"domain": domain, "id": r["id"], "source_row_id": r["source_row_id"],
                                                       "eval": name, "levels": levels, "prompt": texts[0][:300]})
        report["pool_hits"][domain] = {"pool": len(pools[domain]), "contaminated_rows": len(contaminated[domain]),
                                       "by_eval_cohort": counts}

    selected = {}
    for domain in DOMAINS:
        ranked = sorted(pools[domain], key=lambda r: rank(domain, r["id"]))
        clean = [r for r in ranked if r["id"] not in contaminated[domain]]
        chosen = clean[:COUNTS[domain]]
        if len(chosen) != COUNTS[domain]:
            raise RuntimeError(f"{domain}: not enough clean rows")
        for r in chosen:
            r["rank"] = rank(domain, r["id"])
        selected[domain] = chosen
        report["selected_hits"][domain] = sum(r["id"] in contaminated[domain] for r in chosen)
        report["pool_hits"][domain]["skipped_in_rank_order_before_cut"] = sum(
            r["id"] in contaminated[domain] for r in ranked[:ranked.index(chosen[-1]) + 1])
    if any(report["selected_hits"].values()):
        raise RuntimeError("Contaminated row selected")

    # Positive controls: the same matcher must flag known duplicates.
    phase2_chat = evals["phase2_qwen/chat_confirmation"]
    matched_chat = index["matched_frozen/chat_confirmation"]
    detected = sum(bool(keys(r["texts"])["norm1"] & matched_chat["norm1"]) for r in phase2_chat)
    wrapped = [norm2("Please help with the following.\n" + t + "\nThanks!")
               for q in evals["specbench/question"] for t in q["texts"][:1] if len(norm2(t)) >= 40]
    contained = sum(any(s in t for s in spec_norm) for t in wrapped)
    math_suffix = sum(bool({h(norm2(r["texts"][0].replace(SUFFIX, "")))} & index["phase2_qwen/math_confirmation"]["norm2"])
                      for r in evals["phase2_qwen/math_confirmation"])
    report["positive_controls"] = {
        "phase2_chat_confirmation_vs_matched_chat_confirmation_norm1": [detected, len(phase2_chat)],
        "specbench_first_turn_wrapped_in_text_containment": [contained, len(wrapped)],
        "math_confirmation_suffix_stripped_norm2": [math_suffix, len(evals["phase2_qwen/math_confirmation"])],
    }
    if not (detected == len(phase2_chat) and contained == len(wrapped)
            and math_suffix == len(evals["phase2_qwen/math_confirmation"])):
        raise RuntimeError(f"Decontamination positive control failed: {report['positive_controls']}")
    report["passed"] = True

    pins = {}
    if args.tokens_sha256:
        for line in Path(args.tokens_sha256).read_text().splitlines():
            digest, path = line.split(maxsplit=1)
            pins[path.strip()] = digest
        missing = [r["tokens_file"] for r in selected["math"] if r["tokens_file"] not in pins]
        if missing:
            raise RuntimeError(f"{len(missing)} selected math tokens files lack a sha256 pin")
        for r in selected["math"]:
            r["tokens_file_sha256"] = pins[r["tokens_file"]]

    value = {
        "schema": "relayspec_mixed_t1_selection_v1",
        "pair": "T1",
        "selection_rule": f'ascending sha256("{SELECTION_SALT}:<domain>:<id>") over each original fitting pool, '
                          'contaminated rows removed first, first N kept',
        "selection_salt": SELECTION_SALT,
        "counts": COUNTS,
        "total": sum(COUNTS.values()),
        "domains": {
            "math": {"source": str(MATH_COHORT), "source_sha256": MATH_COHORT_SHA256,
                     "prompt_manifest": str(PROMPTS.relative_to(ROOT)), "prompt_manifest_sha256": sha(PROMPTS),
                     "original_fit": "experiments/dflash_phase2_20260913/runs/T1_mse25_n16384_e3_lr0.001",
                     "rollout_generator": "Qwen3-8B target, greedy, non-thinking template, response cap 4,096 (historical T1 cohort)",
                     "rows": selected["math"]},
            **{d: {"source": str((MATCHED / f"data/frozen/{d}_train.json").relative_to(ROOT)),
                   "source_sha256": sha(MATCHED / f"data/frozen/{d}_train.json"),
                   "collection_contract": MATCHED_CONTRACTS[d],
                   "original_fit": f"experiments/paper_expansion_20260919/fits/T1_subsetmatched_{d}_20260922_fivew",
                   "rollout_generator": "Qwen3-8B target, vLLM BF16 greedy, non-thinking template, response cap 4,096",
                   "rows": [{"id": r["id"], "source_row_id": r["source_row_id"], "rank": r["rank"],
                             "feature_stem": stem(r["id"])} for r in selected[d]]}
               for d in ("codealpaca", "chat")},
        },
    }
    for r in value["domains"]["math"]["rows"]:
        r["feature_stem"] = stem(r["id"])
    out = HERE / "data/selection.json"
    write(out, value)
    write(HERE / "data/decontamination_report.json", report)
    write(HERE / "data/selection_receipt.json", {
        "selection_sha256": sha(out),
        "decontamination_report_sha256": sha(HERE / "data/decontamination_report.json"),
        "math_tokens_files_pinned": bool(pins),
        "counts": COUNTS,
        "note": "Written by prepare_cohort.py; common_mixed.selection() refuses a changed selection.json",
    })
    (HERE / "data/math_tokens_files.txt").write_text("".join(r["tokens_file"] + "\n" for r in selected["math"]))
    print(json.dumps({d: report["pool_hits"][d] for d in DOMAINS}, indent=1))


if __name__ == "__main__":
    main()
