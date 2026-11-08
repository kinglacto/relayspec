#!/usr/bin/env python3
"""E3: freeze the mixed 16,384-prompt T4 fitting cohort and its decontamination report (CPU, local; launches nothing).

Same composition, pools, ranking and decontamination code as experiments/mixed_fit_t1_20260925/prepare_cohort.py:

  math        the 16,384 original NuminaMath prompts behind T1_mse25_n16384_e3_lr0.001, which are ALSO the exact
              prompt set of the paper's original T4 NuminaMath fit (dflash_phase2_remaining_20260915/prompts.json:
              "Original T1 16384 IDs in original order; exact saved user content; re-render target-specific template";
              rollout_vllm/runner.py --pair T4 and rollout_vllm/reuse_llama.py consume exactly these rows)
  codealpaca  dflash_matched_domain_20260922/data/frozen/codealpaca_train.json (the paper's T4 CodeAlpaca fit cohort)
  chat        dflash_matched_domain_20260922/data/frozen/chat_train.json       (the paper's T4 Chat fit cohort)

Rule (identical salt and code to the T1 mixed fit): rank every pool row by ascending
sha256("20260925-mixed:<domain>:<id>"), drop rows with any contamination hit, keep the first 5,462/5,461/5,461.
E3 additionally freezes the next RESERVE=16 clean rows per domain (role "reserve"). They are generated but used
only to replace selected rows that the canonical T4 capture cannot use (no eligible shared-prefix prompt AND response
endpoint, or a canonical alignment error); see README "Pre-registered handling of unusable rollouts".

Decontamination: the T1 package's matcher functions (norm1/norm2/h/user_texts imported unchanged from
experiments/mixed_fit_t1_20260925/prepare_cohort.py) against the T1 package's 44 evaluation files + Spec-Bench, plus
every evaluation cohort created since (E2a fresh cohorts, Qwen and Llama renderings, and the E2a matched copies),
plus exact Llama-3.1 prompt-token matching (T4 renders prompts with the Llama template).

Llama prompt rendering (= the paper's T4 single-domain fits, exactly):
  math        tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True,
              enable_thinking=False)   (no date_string, as collect_missing.py / runner.py; template default
              "26 Jul 2024"; checked identical to date_string="26 Jul 2024", which is how run_pair_collection
              re-renders it on the node with LLAMA_DATE rebound)
  codealpaca/chat  the stored prompt_token_ids_by_family["llama"] (date_string "22 Sep 2026"), re-rendered here.

Outputs: data/selection.json, data/decontamination_report.json, data/selection_receipt.json,
         data/frozen/{math,codealpaca,chat}_train.json + data/frozen/release_receipt.json (the BASE layout that
         run_pair_collection.build_contract hashes), data/paper_reference.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

sys.path.insert(0, str(e3.T1MIX))
import common_mixed as t1c  # noqa: E402  (experiments/mixed_fit_t1_20260925/common_mixed.py)
import prepare_cohort as t1  # noqa: E402  (experiments/mixed_fit_t1_20260925/prepare_cohort.py; matcher reused unchanged)

ROOT = e3.ROOT
PROMPTS = ROOT / "experiments/dflash_phase2_remaining_20260915/prompts.json"
T1_COHORT = e3.T1MIX / "data/sources/T1_cohort.json"
T1_SELECTION = e3.T1MIX / "data/selection.json"
SPECBENCH = ROOT / "experiments/specbench_t1_20260925/data/specbench_question.jsonl"
SPECBENCH_SHA256 = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"
LLAMA_TOKENIZER = HERE / "sources/llama_tokenizer"
LLAMA_TOKENIZER_SHA256 = {  # = rebuttal/runs/node_stage_20261106/expected_model_hashes.json phase2_llama/llama8-source/*
    "chat_template.jinja": "e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65",
    "config.json": "ad98082c6bc4ea7078915219241814762be259de16d6ca5f170ba02820b3928b",
    "special_tokens_map.json": "94e708c3f5e64acf85bbe5ad01467a1248faadb73e83b41793087ecced586e8f",
    "tokenizer_config.json": "671ecdff1a4241f7d3e0ad21d347ada7d90f673810906727c124972e3ce03465",
    "tokenizer.json": "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b",
}
E2A = ROOT / "rebuttal/runs/e2a_fresh_transfer_20261106"

EVAL_FILES = dict(t1.EVAL_FILES)  # the T1 package's 44 evaluation files, unchanged
EVAL_FILES.update({f"e2a_{p.parent.name}/{p.stem}": p for p in sorted((E2A / "data").glob("*/*_fresh.json"))})
EVAL_FILES.update({f"e2a_matched/{p.stem}": p for p in sorted((E2A / "matched/data/frozen").glob("*.json"))})


def token_family(name: str) -> tuple[str, ...]:
    """Which tokenizer family the stored prompt_token_ids of an evaluation file use."""
    if name.startswith(("phase2_llama/", "e2a_llama/")):
        return ("llama",)
    if name.startswith(("matched_frozen/", "matched_source/", "e2a_matched/")):
        return ("qwen", "llama")  # prompt_token_ids_by_family
    return ("qwen",)               # phase2_qwen, T1 fresh cohorts, LongBench, e2a_qwen


def eval_rows(name: str, path: Path) -> list[dict]:
    data = t1.read(path)
    rows = data["rows"] if isinstance(data, dict) else data
    out = []
    for row in rows:
        ids = {str(row[k]) for k in ("id", "group_id", "source_row_id") if k in row}
        tokens = {}
        if "prompt_token_ids_by_family" in row:
            tokens = {f: tuple(row["prompt_token_ids_by_family"][f]) for f in ("qwen", "llama")
                      if f in row["prompt_token_ids_by_family"]}
        elif row.get("prompt_token_ids"):
            (family,) = token_family(name)
            tokens = {family: tuple(row["prompt_token_ids"])}
        out.append({"ids": ids, "texts": t1.user_texts(row), "tokens": tokens})
    return out


def llama_tokenizer():
    from transformers import AutoTokenizer
    for name, want in LLAMA_TOKENIZER_SHA256.items():
        if e3.sha(LLAMA_TOKENIZER / name) != want:
            raise RuntimeError(f"Local Llama tokenizer copy {name} differs from the staged node file")
    tok = AutoTokenizer.from_pretrained(str(LLAMA_TOKENIZER), local_files_only=True)
    if tok.chat_template != (LLAMA_TOKENIZER / "chat_template.jinja").read_text():
        raise RuntimeError("Loaded chat template is not the pinned chat_template.jinja")
    return tok


def load_pools(tok) -> dict[str, list[dict]]:
    if e3.sha(T1_COHORT) != t1c.MATH_COHORT_SHA256:
        raise RuntimeError("Local T1 cohort copy differs from the pinned node cohort")
    cohort = t1.read(T1_COHORT)["rows"]
    prompts = t1.read(PROMPTS)["rows"]
    if [r["id"] for r in cohort] != [r["id"] for r in prompts] or len(prompts) != e3.TOTAL:
        raise RuntimeError("T1/T4 NuminaMath cohort and prompt manifest disagree")
    pools = {"math": []}
    for c, p in zip(cohort, prompts):
        if len(p["messages"]) != 1 or p["messages"][0]["role"] != "user":
            raise RuntimeError("Unexpected math message structure")
        llama = tok.apply_chat_template(p["messages"], tokenize=True, return_dict=False, add_generation_prompt=True,
                                        enable_thinking=False)
        pinned = tok.apply_chat_template(p["messages"], tokenize=True, return_dict=False, add_generation_prompt=True,
                                         date_string=e3.LLAMA_DATE["math"])
        if llama != pinned:
            raise RuntimeError(f"Default-date and pinned-date Llama renderings differ for {p['id']}")
        pools["math"].append({"id": p["id"], "source_row_id": c["source_row_id"], "messages": p["messages"],
                              "tokens": {"qwen": p["original_qwen_prompt_ids"], "llama": llama}})
    for domain in ("codealpaca", "chat"):
        frozen = t1.read(e3.MATCHED / f"data/frozen/{domain}_train.json")
        if frozen["selection_seed"] != 20260922 or len(frozen["rows"]) != e3.TOTAL:
            raise RuntimeError(f"{domain}: not the original 20260922 fitting cohort")
        pools[domain] = []
        for r in frozen["rows"]:
            if t1.h(t1.norm1(r["messages"][0]["content"])) != r["normalized_prompt_sha256"]:
                raise RuntimeError("norm1 does not reproduce the matched-domain normalized hash")
            llama = tok.apply_chat_template(r["messages"], tokenize=True, return_dict=False, add_generation_prompt=True,
                                            date_string=e3.LLAMA_DATE[domain])
            if llama != r["prompt_token_ids_by_family"]["llama"]:
                raise RuntimeError(f"Stored Llama prompt IDs disagree with the pinned template for {r['id']}")
            pools[domain].append({"id": r["id"], "source_row_id": r["source_row_id"], "messages": r["messages"],
                                  "tokens": {"qwen": r["prompt_token_ids_by_family"]["qwen"], "llama": llama}})
    for domain, rows in pools.items():
        for r in rows:
            if len(r["tokens"]["llama"]) > 1024 or len(r["tokens"]["llama"]) + 4096 > 8192:
                raise RuntimeError(f"{domain}/{r['id']}: violates run_pair_collection's prompt context contract")
    return pools


def main() -> None:
    tok = llama_tokenizer()
    pools = load_pools(tok)
    all_ids = [r["id"] for d in e3.DOMAINS for r in pools[d]]
    if len(set(all_ids)) != len(all_ids):
        raise RuntimeError("Record IDs collide across domains")

    evals = {name: eval_rows(name, path) for name, path in EVAL_FILES.items()}
    if e3.sha(SPECBENCH) != SPECBENCH_SHA256:
        raise RuntimeError("Spec-Bench question file changed")
    spec = [json.loads(line) for line in SPECBENCH.read_text().splitlines() if line.strip()]
    evals["specbench/question"] = [{"ids": {f"specbench/{q['question_id']}"}, "texts": t1.user_texts(q), "tokens": {}}
                                   for q in spec]
    spec_norm = sorted({t1.norm2(t) for q in evals["specbench/question"] for t in q["texts"] if len(t1.norm2(t)) >= 40})

    index = {}
    for name, rows in evals.items():
        k = {"ids": set(), "exact": set(), "norm1": set(), "norm2": set(), "tokens_qwen": set(), "tokens_llama": set()}
        for row in rows:
            k["ids"] |= row["ids"]
            for level, values in t1.keys(row["texts"]).items():
                k[level] |= values
            for family, tokens in row["tokens"].items():
                k[f"tokens_{family}"].add(tokens)
        index[name] = k

    report = {"eval_cohorts": {name: {"path": str((EVAL_FILES[name] if name in EVAL_FILES else SPECBENCH).relative_to(ROOT)),
                                      "sha256": e3.sha(EVAL_FILES[name] if name in EVAL_FILES else SPECBENCH),
                                      "rows": len(evals[name]),
                                      "token_families": list(token_family(name)) if name in EVAL_FILES else []}
                               for name in evals},
              "matcher": "experiments/mixed_fit_t1_20260925/prepare_cohort.py (norm1, norm2, h, keys, user_texts), sha256 "
                         + e3.sha(e3.T1MIX / "prepare_cohort.py"),
              "levels": ["id", "exact", "norm1", "norm2", "tokens_qwen", "tokens_llama", "specbench_containment"],
              "pool_hits": {}, "hit_examples": [], "selected_hits": {}}
    contaminated = {d: set() for d in e3.DOMAINS}
    for domain in e3.DOMAINS:
        counts = {}
        for r in pools[domain]:
            texts = [m["content"] for m in r["messages"] if m["role"] == "user"]
            mine = t1.keys(texts)
            n2 = [t1.norm2(t) for t in texts]
            for name, k in index.items():
                levels = []
                if r["id"] in k["ids"] or str(r["source_row_id"]) in k["ids"]:
                    levels.append("id")
                levels += [lvl for lvl in ("exact", "norm1", "norm2") if mine[lvl] & k[lvl]]
                levels += [f"tokens_{f}" for f in ("qwen", "llama") if tuple(r["tokens"][f]) in k[f"tokens_{f}"]]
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

    chosen = {}
    for domain in e3.DOMAINS:
        ranked = sorted(pools[domain], key=lambda r: e3.rank(domain, r["id"]))
        clean = [r for r in ranked if r["id"] not in contaminated[domain]]
        need = e3.COUNTS[domain] + e3.RESERVE
        if len(clean) < need:
            raise RuntimeError(f"{domain}: not enough clean rows")
        chosen[domain] = clean[:need]
        report["selected_hits"][domain] = sum(r["id"] in contaminated[domain] for r in chosen[domain])
        report["pool_hits"][domain]["skipped_in_rank_order_before_cut"] = sum(
            r["id"] in contaminated[domain] for r in ranked[:ranked.index(chosen[domain][-1]) + 1])
    if any(report["selected_hits"].values()):
        raise RuntimeError("Contaminated row selected")

    # Positive controls: the T1 package's three, plus exact Llama-token matching of a Llama-rendered cohort.
    phase2_chat = evals["phase2_qwen/chat_confirmation"]
    matched_chat = index["matched_frozen/chat_confirmation"]
    detected = sum(bool(t1.keys(r["texts"])["norm1"] & matched_chat["norm1"]) for r in phase2_chat)
    wrapped = [t1.norm2("Please help with the following.\n" + t + "\nThanks!")
               for q in evals["specbench/question"] for t in q["texts"][:1] if len(t1.norm2(t)) >= 40]
    contained = sum(any(s in t for s in spec_norm) for t in wrapped)
    math_suffix = sum(bool({t1.h(t1.norm2(r["texts"][0].replace(t1.SUFFIX, "")))} & index["phase2_qwen/math_confirmation"]["norm2"])
                      for r in evals["phase2_qwen/math_confirmation"])
    llama_conf = t1.read(e3.MATCHED / "data/frozen/chat_confirmation.json")["rows"]
    llama_tokens = sum(tuple(tok.apply_chat_template(r["messages"], tokenize=True, return_dict=False, add_generation_prompt=True,
                                                     date_string=e3.LLAMA_DATE["chat"])) in matched_chat["tokens_llama"]
                       for r in llama_conf)
    report["positive_controls"] = {
        "phase2_chat_confirmation_vs_matched_chat_confirmation_norm1": [detected, len(phase2_chat)],
        "specbench_first_turn_wrapped_in_text_containment": [contained, len(wrapped)],
        "math_confirmation_suffix_stripped_norm2": [math_suffix, len(evals["phase2_qwen/math_confirmation"])],
        "matched_chat_confirmation_rerendered_llama_tokens": [llama_tokens, len(llama_conf)],
    }
    if not (detected == len(phase2_chat) and contained == len(wrapped) and llama_tokens == len(llama_conf)
            and math_suffix == len(evals["phase2_qwen/math_confirmation"])):
        raise RuntimeError(f"Decontamination positive control failed: {report['positive_controls']}")
    report["passed"] = True

    # Identity with the T1 mixed fit's selection ("the same data").
    t1sel = t1.read(T1_SELECTION)
    same = {d: [r["id"] for r in chosen[d][:e3.COUNTS[d]]] == [r["id"] for r in t1sel["domains"][d]["rows"]]
            for d in e3.DOMAINS}

    frozen_dir = HERE / "data/frozen"
    frozen_sha = {}
    for d in e3.DOMAINS:
        rows = []
        for i, r in enumerate(chosen[d]):
            rows.append({"id": r["id"], "source_row_id": r["source_row_id"], "messages": r["messages"],
                         "prompt_token_ids_by_family": {"llama": r["tokens"]["llama"], "qwen": r["tokens"]["qwen"]},
                         "prompt_tokens_by_family": {"llama": len(r["tokens"]["llama"]), "qwen": len(r["tokens"]["qwen"])},
                         "rank": e3.rank(d, r["id"]), "role": "selected" if i < e3.COUNTS[d] else "reserve"})
        path = frozen_dir / f"{d}_train.json"
        e3.write(path, {"schema": "relayspec_e3_frozen_v1", "domain": d, "split": "train", "pair": e3.PAIR,
                        "selection_seed": e3.SELECTION_SALT, "llama_template_date": e3.LLAMA_DATE[d], "rows": rows})
        frozen_sha[path.name] = e3.sha(path)

    value = {
        "schema": "relayspec_e3_t4_mixed_selection_v1",
        "pair": e3.PAIR,
        "selection_rule": f'ascending sha256("{e3.SELECTION_SALT}:<domain>:<id>") over each original fitting pool, '
                          f"contaminated rows removed first, first N kept as 'selected' and the next {e3.RESERVE} as 'reserve'",
        "selection_salt": e3.SELECTION_SALT,
        "counts": e3.COUNTS, "reserve_per_domain": e3.RESERVE, "total": e3.TOTAL,
        "identical_to_t1_mixed_selected_ids": same,
        "t1_mixed_selection_sha256": e3.sha(T1_SELECTION),
        "domains": {
            "math": {"source": str(PROMPTS.relative_to(ROOT)), "source_sha256": e3.sha(PROMPTS),
                     "id_order_check": str(T1_COHORT.relative_to(ROOT)) + " (sha256 " + t1c.MATH_COHORT_SHA256 + ")",
                     "paper_t4_fits_on_this_pool": ["experiments/dflash_phase2_remaining_20260915/artifacts/T4/fit (original T4 NuminaMath fit; all 16,384 prompts)"],
                     "paper_t4_fits_note": "E2 subsets 43/44 (paper_expansion_20260919 cross_shared_subset{43,44}) draw 16,384 rows each from the 153,019-row NuminaMath-derived pool that contains this cohort; Tables 3/4 average all three NuminaMath fits",
                     "llama_template_date": e3.LLAMA_DATE["math"],
                     "llama_render_call": "apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)"},
            **{d: {"source": str((e3.MATCHED / f"data/frozen/{d}_train.json").relative_to(ROOT)),
                   "source_sha256": e3.sha(e3.MATCHED / f"data/frozen/{d}_train.json"),
                   "paper_t4_fits_on_this_pool": [f"experiments/dflash_matched_domain_t2_t4_20260923 (T4_subsetmatched_{d}_20260922_fivew; all 16,384 rows)"],
                   "llama_template_date": e3.LLAMA_DATE[d],
                   "llama_render_call": f"apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True, date_string='{e3.LLAMA_DATE[d]}')"}
               for d in ("codealpaca", "chat")},
        },
    }
    for d in e3.DOMAINS:
        value["domains"][d]["rows"] = [
            {"id": r["id"], "source_row_id": r["source_row_id"], "rank": e3.rank(d, r["id"]),
             "role": "selected" if i < e3.COUNTS[d] else "reserve", "feature_stem": e3.stem(r["id"]),
             "llama_prompt_tokens": len(r["tokens"]["llama"]), "llama_prompt_sha256": e3.digest(r["tokens"]["llama"])}
            for i, r in enumerate(chosen[d])]
    sel_path = HERE / "data/selection.json"
    e3.write(sel_path, value)
    e3.write(HERE / "data/decontamination_report.json", report)
    e3.write(frozen_dir / "release_receipt.json", {
        "training_ready": True, "decontamination_passed": True, "unresolved_disagreements": 0,
        "manual_audit_complete": False,
        "manual_release": "validation/selection_release.json (release.py --stage selection) must reference this file's sha256",
        "artifact_sha256_before_release_receipt": frozen_sha,
        "selection_sha256": e3.sha(sel_path),
        "decontamination_report_sha256": e3.sha(HERE / "data/decontamination_report.json"),
        "counts": {d: e3.COUNTS[d] + e3.RESERVE for d in e3.DOMAINS},
    })
    e3.write(HERE / "data/selection_receipt.json", {
        "selection_sha256": e3.sha(sel_path),
        "decontamination_report_sha256": e3.sha(HERE / "data/decontamination_report.json"),
        "frozen_release_receipt_sha256": e3.sha(frozen_dir / "release_receipt.json"),
        "frozen_sha256": frozen_sha,
        "counts": e3.COUNTS, "reserve_per_domain": e3.RESERVE,
        "identical_to_t1_mixed_selected_ids": same,
        "note": "Written by prepare_selection.py; common_e3.selection()/frozen_rows() refuse changed files",
    })
    print(json.dumps({"pool_hits": {d: {k: v for k, v in report["pool_hits"][d].items() if k != "by_eval_cohort"}
                                    for d in e3.DOMAINS},
                      "eval_cohorts": len(evals), "eval_rows": sum(len(v) for v in evals.values()),
                      "positive_controls": report["positive_controls"],
                      "identical_to_t1_mixed_selected_ids": same}, indent=1))


if __name__ == "__main__":
    main()
