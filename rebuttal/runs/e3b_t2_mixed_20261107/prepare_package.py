#!/usr/bin/env python3
"""E3b: freeze every CPU-side input of the package (local, CPU only; launches nothing, never contacts Turing).

  python3 prepare_package.py           # write data/, fresh/, cohort_selection.json, pins, required_files.sha256
  python3 prepare_package.py --check   # recompute everything in memory and require byte identity with the files

1. Training rows = E3's frozen rows, unchanged in identity and order. E3 (T4 mixed fit) froze, with the T1 mixed fit's
   rule and code (rank by sha256("20260925-mixed:<domain>:<id>") over the three original fitting pools, contaminated
   rows dropped first, first N kept), the T1 mixed fit's exact 5,462/5,461/5,461 selected IDs plus the next 16 clean
   rows per domain as reserve. This script re-derives that ranking from the pools themselves, requires the selected IDs
   to equal experiments/mixed_fit_t1_20260925/data/selection.json and the 16 reserves to be the next-ranked rows, and
   writes the same rows with the Qwen rendering only (T2 targets Qwen3-4B; prompt_token_ids_by_family['qwen']).
   Qwen rendering = the paper's T2 rendering: apply_chat_template(add_generation_prompt=True, enable_thinking=False)
   (run_pair_collection.chat_ids for T2; rollout_vllm/runner.py asserted ids == original_qwen_prompt_ids for T2).
   Every stored list is checked against (a) the pool's stored Qwen IDs, (b) E3's stored Qwen IDs, (c) a fresh render
   with the pinned Qwen3-4B tokenizer (byte-identical to the staged node files, = the Qwen3-8B tokenizer files).
2. Decontamination: E3's report (58 cohorts, zero hits for all 49,152 pool rows) covers every E3b evaluation file
   (checked by sha256); an independent exact re-check of the 16,432 E3b rows against exactly the E3b evaluation files.
3. Fresh cohorts: byte copies of E2a's frozen Qwen files (sha256 = E2a cohort_provenance.json).
4. Spec-Bench: the paper's T1 shards are used IN PLACE (experiments/specbench_t1_20260925/data/shards); every shard row
   is re-rendered with the pinned Qwen3-4B tokenizer on the T1 builder path and the evaluator fallback path.
5. Paper reference values (Tables 3/4 T2 rows, Table 5 T1, E2b) cross-checked against the generated LaTeX rows.
6. data/pins.json + required_files.sha256 (every node-side file the jobs read).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402

sys.path.insert(0, str(c.T1MIX))
import prepare_cohort as t1  # noqa: E402  (T1 mixed fit matcher: norm1, norm2, h, keys, user_texts; unchanged)

ROOT = c.ROOT
PROMPTS = ROOT / "experiments/dflash_phase2_remaining_20260915/prompts.json"
E3_FROZEN = c.E3 / "data/frozen"
E3_RECEIPT = c.E3 / "data/selection_receipt.json"
E3_DECON = c.E3 / "data/decontamination_report.json"
T1_SELECTION = c.T1MIX / "data/selection.json"
SPECBENCH_SRC = c.T1SB / "data/specbench_question.jsonl"
SPECBENCH_SRC_SHA = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"
FRESH = ("math", "gsm", "chat", "code", "codealpaca")
ICLR = ROOT / "ICLR_v2"
OUT: dict[str, str] = {}   # relative path -> text (written or compared at the end)


def emit(rel: str, value, compact: bool = False) -> None:
    text = json.dumps(value, separators=(",", ":"), ensure_ascii=False) if compact else \
        json.dumps(value, indent=1, ensure_ascii=False)
    OUT[rel] = text + "\n"


def sha_text(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def tokenizer():
    from transformers import AutoTokenizer
    path = ROOT / c.QWEN_TOKENIZER
    for name, want in c.QWEN_TOKENIZER_SHA256.items():
        if c.sha(path / name) != want:
            raise RuntimeError(f"local {c.QWEN_TOKENIZER}/{name} differs from the staged node file")
    staged = c.read(c.STAGING_HASHES)
    for name, want in c.QWEN_TOKENIZER_SHA256.items():
        if staged[f"dflash_qwen3_4b/target/{name}"] != want or staged[f"dflash_qwen3_8b/target/{name}"] != want:
            raise RuntimeError("Qwen3-4B / Qwen3-8B tokenizer files are not identical in the staging record")
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True)


def t2_ids(tok, messages) -> list[int]:
    """run_pair_collection.chat_ids(tokenizer, messages, 'T2'), copied verbatim in behaviour."""
    return tok.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True,
                                   enable_thinking=False)


# ------------------------------------------------------------------------------------------------ 1 training rows
def training_rows(tok) -> tuple[dict, dict]:
    receipt = c.read(E3_RECEIPT)
    e3 = {}
    for d in c.DOMAINS:
        path = E3_FROZEN / f"{d}_train.json"
        if c.sha(path) != receipt["frozen_sha256"][path.name]:
            raise RuntimeError(f"E3 frozen {d} changed since E3's receipt")
        e3[d] = c.read(path)["rows"]
    if not all(receipt["identical_to_t1_mixed_selected_ids"].values()):
        raise RuntimeError("E3 receipt does not certify identity with the T1 mixed selection")
    t1sel = c.read(T1_SELECTION)
    prompts = c.read(PROMPTS)["rows"][:c.TOTAL]
    pools = {"math": {r["id"]: (r["messages"], r["original_qwen_prompt_ids"]) for r in prompts}}
    for d in ("codealpaca", "chat"):
        frozen = c.read(c.MATCHED / f"data/frozen/{d}_train.json")
        if frozen["selection_seed"] != 20260922 or len(frozen["rows"]) != c.TOTAL:
            raise RuntimeError(f"{d}: not the original 20260922 fitting pool")
        pools[d] = {r["id"]: (r["messages"], r["prompt_token_ids_by_family"]["qwen"]) for r in frozen["rows"]}
    decon = c.read(E3_DECON)
    if not decon.get("passed") or any(decon["selected_hits"].values()) or \
            any(decon["pool_hits"][d]["contaminated_rows"] for d in c.DOMAINS):
        raise RuntimeError("E3 decontamination report is not a clean pass over the full pools")
    frozen_files, selection, stats = {}, {}, {}
    for d in c.DOMAINS:
        ranked = sorted(pools[d], key=lambda i: c.rank(d, i))          # zero contaminated rows in every pool (E3 report)
        need = c.COUNTS[d] + c.RESERVE
        if [r["id"] for r in e3[d]] != ranked[:need]:
            raise RuntimeError(f"{d}: E3 rows are not the first {need} rows of the re-derived ranking")
        if [r["id"] for r in e3[d][:c.COUNTS[d]]] != [r["id"] for r in t1sel["domains"][d]["rows"]]:
            raise RuntimeError(f"{d}: selected IDs differ from the T1 mixed fit's selection")
        rows, lengths = [], []
        for i, r in enumerate(e3[d]):
            messages, pool_ids = pools[d][r["id"]]
            if messages != r["messages"]:
                raise RuntimeError(f"{d}/{r['id']}: messages differ from the pool")
            rendered = t2_ids(tok, messages)
            if not (rendered == pool_ids == r["prompt_token_ids_by_family"]["qwen"]):
                raise RuntimeError(f"{d}/{r['id']}: Qwen prompt IDs differ (render / pool / E3)")
            if len(rendered) > 1024 or len(rendered) + 4096 > 8192:
                raise RuntimeError(f"{d}/{r['id']}: violates run_pair_collection's prompt context contract")
            role = "selected" if i < c.COUNTS[d] else "reserve"
            if r["role"] != role or r["rank"] != c.rank(d, r["id"]):
                raise RuntimeError(f"{d}/{r['id']}: role/rank differ from E3")
            rows.append({"id": r["id"], "source_row_id": r["source_row_id"], "messages": messages,
                         "prompt_token_ids_by_family": {"qwen": rendered},
                         "prompt_tokens_by_family": {"qwen": len(rendered)}, "rank": r["rank"], "role": role})
            lengths.append(len(rendered))
        frozen_files[d] = {"schema": "relayspec_e3b_frozen_v1", "domain": d, "split": "train", "pair": c.PAIR,
                           "selection_seed": c.SELECTION_SALT, "rows_identical_to": f"rebuttal/runs/e3_t4_mixed_20261107/data/frozen/{d}_train.json",
                           "rows": rows}
        selection[d] = [{"id": r["id"], "source_row_id": r["source_row_id"], "rank": r["rank"], "role": r["role"],
                         "feature_stem": c.stem(r["id"]), "qwen_prompt_tokens": len(r["prompt_token_ids_by_family"]["qwen"]),
                         "qwen_prompt_sha256": c.digest(r["prompt_token_ids_by_family"]["qwen"])} for r in rows]
        stats[d] = {"rows": len(rows), "selected": c.COUNTS[d], "reserve": c.RESERVE, "qwen_prompt_tokens_max": max(lengths),
                    "qwen_prompt_tokens_mean": round(sum(lengths) / len(lengths), 1),
                    "selected_ids_sha256": c.digest([r["id"] for r in rows]),
                    "selected_ids_sha256_note": "digest of the N+16 row IDs in rank order = run_pair_collection's selected_ids_sha256 "
                                                "for this domain; identical to E3's T4 collection contract field"}
    return frozen_files, {"selection": selection, "stats": stats}


# ------------------------------------------------------------------------------------------------ 2-4 eval cohorts
def eval_files() -> dict[str, Path]:
    files = {f"fresh/{x}": HERE / f"fresh/qwen/{x}_fresh.json" for x in FRESH}
    files.update({f"original/{t}": ROOT / c.WORKLOAD.format(task=t) for t in ("math", "gsm", "code", "chat")})
    files["original/warmup"] = ROOT / c.CANONICAL_WARMUP
    files.update({f"specbench/shard{k}": ROOT / p for k, p in enumerate(c.SPECBENCH_SHARDS)})
    return files


def source_files() -> dict[str, Path]:
    """eval_files() with the fresh cohorts read from their E2a originals (the package copies are byte-identical)."""
    return {k: (c.E2A / f"data/qwen/{k.split('/')[1]}_fresh.json" if k.startswith("fresh/") else v)
            for k, v in eval_files().items()}


def fresh_copies(tok) -> dict:
    prov = c.read(c.E2A / "data/cohort_provenance.json")
    out = {}
    for x in FRESH:
        src = c.E2A / f"data/qwen/{x}_fresh.json"
        want = prov["workloads"][x]["files"]["qwen"]["sha256"]
        if c.sha(src) != want:
            raise RuntimeError(f"E2a fresh {x} differs from its provenance record")
        dst = HERE / f"fresh/qwen/{x}_fresh.json"
        OUT[f"fresh/qwen/{x}_fresh.json"] = src.read_text()
        rows = c.read(src)
        bad = [r["id"] for r in rows if t2_ids(tok, r["messages"]) != r["prompt_token_ids"]]
        if len(rows) != 128 or bad:
            raise RuntimeError(f"fresh {x}: {len(rows)} rows, {len(bad)} re-render mismatches")
        out[x] = {"source": str(src.relative_to(ROOT)), "sha256": want, "rows": len(rows), "rerender_mismatches": 0,
                  "copy": str(dst.relative_to(ROOT))}
    # the fresh CodeAlpaca / Chat prompts are token-identical to E2a's matched-format copies (used by E2b's matched cell)
    for x in ("codealpaca", "chat"):
        canon = {r["id"]: r["prompt_token_ids"] for r in c.read(c.E2A / f"data/qwen/{x}_fresh.json")}
        matched = {r["id"]: r["prompt_token_ids_by_family"]["qwen"] for r in c.read(c.E2A / f"matched/data/frozen/{x}_confirmation.json")["rows"]}
        out[x]["token_identical_to_e2a_matched_copy"] = canon == matched
        if canon != matched:
            raise RuntimeError(f"fresh {x}: canonical and matched-format Qwen prompts differ")
    e2b_copy = c.E2B / "fresh/qwen/code_fresh.json"
    out["code"]["identical_to_e2b_copy"] = c.sha(e2b_copy) == out["code"]["sha256"]
    return out


def specbench_check(tok) -> dict:
    if c.sha(SPECBENCH_SRC) != SPECBENCH_SRC_SHA:
        raise RuntimeError("Spec-Bench source changed")
    sel = c.read(c.T1SB / "cohort_selection.json")
    if sel["shards"] != c.SPECBENCH_SHARDS or sel["preflight_shard"] != c.SPECBENCH_PREFLIGHT_SHARD:
        raise RuntimeError("T1 Spec-Bench shard list changed")
    checked, real, bad = 0, set(), []
    for p in c.SPECBENCH_SHARDS:
        rows = c.read(ROOT / p)
        assert len(rows) == 128
        for r in rows:
            text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            if tok.encode(text, add_special_tokens=False) != r["prompt_token_ids"] or t2_ids(tok, r["messages"]) != r["prompt_token_ids"]:
                bad.append(r["id"])
            if len(r["prompt_token_ids"]) + 2048 > 8192:
                bad.append(r["id"] + ":context")
            checked += 1
            if "#pad" not in r["id"]:
                real.add(r["id"])
    hist = 0
    for t in ("math", "gsm", "code", "chat"):
        for r in c.read(ROOT / c.WORKLOAD.format(task=t)) + ([] if t != "chat" else c.read(ROOT / c.CANONICAL_WARMUP)):
            if t2_ids(tok, r["messages"]) != r["prompt_token_ids"]:
                bad.append(f"workload/{t}/{r['id']}")
            hist += 1
    if bad or len(real) != 480:
        raise RuntimeError(f"Spec-Bench / workload re-render: {len(real)} real rows, mismatches {bad[:5]}")
    selection = {"pair": c.PAIR, "task_placeholder": "chat", "shards": c.SPECBENCH_SHARDS,
                 "preflight_shard": c.SPECBENCH_PREFLIGHT_SHARD, "cohort": c.SPECBENCH_COHORT,
                 "source": "the paper's Table 5 shards, used in place (T2 renders identically: Qwen3-4B and Qwen3-8B "
                           "tokenizer files are byte-identical; workloads/qwen/* are shared by configs/T1.json and T2.json)",
                 "shard_sha256": [c.sha(ROOT / p) for p in c.SPECBENCH_SHARDS]}
    emit("cohort_selection.json", selection)
    return {"shard_rows_checked": checked, "real_questions": len(real), "mismatches": 0,
            "historical_qwen_workload_rows_rerendered": hist,
            "paths": "T1 builder path (template text -> encode(add_special_tokens=False)) and evaluator fallback "
                     "(apply_chat_template tokenize=True, enable_thinking=False), Qwen3-4B tokenizer"}


def decontamination(frozen_files) -> dict:
    e3 = c.read(E3_DECON)
    by_sha = {v["sha256"]: k for k, v in e3["eval_cohorts"].items()}
    coverage = {}
    for name, path in source_files().items():
        s = c.sha(path)
        if name.startswith("specbench/"):
            coverage[name] = "derived from Spec-Bench question.jsonl (E3 entry 'specbench/question': ids, all text levels, " \
                             "substring containment)" if "specbench/question" in e3["eval_cohorts"] else None
        else:
            coverage[name] = by_sha.get(s)
    if not all(coverage.values()):
        raise RuntimeError(f"E3 decontamination does not cover {[k for k, v in coverage.items() if not v]}")
    # independent exact re-check: E3b rows x E3b evaluation files (+ Spec-Bench containment)
    index = {"ids": set(), "exact": set(), "norm1": set(), "norm2": set(), "tokens": set()}
    for name, path in source_files().items():
        data = c.read(path)
        for row in (data["rows"] if isinstance(data, dict) else data):
            index["ids"] |= {str(row[k]).replace("#pad", "") for k in ("id", "group_id", "source_row_id") if k in row}
            for level, values in t1.keys(t1.user_texts(row)).items():
                index[level] |= values
            index["tokens"].add(tuple(row["prompt_token_ids"]))
    spec = [json.loads(line) for line in SPECBENCH_SRC.read_text().splitlines() if line.strip()]
    spec_norm = sorted({t1.norm2(t) for q in spec for t in t1.user_texts(q) if len(t1.norm2(t)) >= 40})
    hits = {}
    for d, f in frozen_files.items():
        n = 0
        for r in f["rows"]:
            texts = [m["content"] for m in r["messages"] if m["role"] == "user"]
            k = t1.keys(texts)
            hit = (r["id"] in index["ids"] or str(r["source_row_id"]) in index["ids"]
                   or any(k[lvl] & index[lvl] for lvl in ("exact", "norm1", "norm2"))
                   or tuple(r["prompt_token_ids_by_family"]["qwen"]) in index["tokens"]
                   or any((s in t) or (len(t) >= 40 and t in s) for t in map(t1.norm2, texts) for s in spec_norm))
            n += bool(hit)
        hits[d] = n
    # positive control: an evaluation row checked against the same index must hit at every level
    probe = c.read(c.E2A / "data/qwen/chat_fresh.json")[0]
    control = {"ids": probe["id"] in index["ids"], "norm1": bool(t1.keys(t1.user_texts(probe))["norm1"] & index["norm1"]),
               "tokens": tuple(probe["prompt_token_ids"]) in index["tokens"],
               "specbench_containment": any(s in t1.norm2("Please answer.\n" + spec[5]["turns"][0]) for s in spec_norm)}
    if any(hits.values()) or not all(control.values()):
        raise RuntimeError(f"decontamination re-check: hits {hits}, controls {control}")
    return {"passed": True, "e3_report": {"path": str(E3_DECON.relative_to(ROOT)), "sha256": c.sha(E3_DECON),
                                          "pool_rows_checked": sum(e3["pool_hits"][d]["pool"] for d in c.DOMAINS),
                                          "cohorts": len(e3["eval_cohorts"]), "selected_hits": e3["selected_hits"]},
            "coverage_of_e3b_eval_files": coverage,
            "independent_recheck": {"rows": {d: len(f["rows"]) for d, f in frozen_files.items()}, "hits": hits,
                                    "levels": ["id", "exact", "norm1", "norm2", "tokens_qwen", "specbench_containment"],
                                    "eval_files": {k: str(v.relative_to(ROOT)) for k, v in eval_files().items()},
                                    "positive_control": control},
            "matcher": "experiments/mixed_fit_t1_20260925/prepare_cohort.py (norm1, norm2, h, keys, user_texts), sha256 "
                       + c.sha(c.T1MIX / "prepare_cohort.py")}


# ------------------------------------------------------------------------------------------------ 5 paper reference
def t2_row(path: Path) -> list[tuple[float, float]]:
    text = path.read_text().split("Temperature = 1")[0]
    line = next(l for l in text.splitlines() if l.startswith("Qwen3-4B $\\leftarrow$ Qwen3-8B"))
    nums = [float(x) for x in re.findall(r"(?<![\w.])(\d+\.\d+)", line.split("&", 1)[1])]
    return list(zip(nums[0::2], nums[1::2]))


def paper_reference() -> dict:
    d = c.read(ICLR / "audit/expansion_data.json")
    p1 = c.read(ICLR / "audit/sources/p1_summary.json")["T2"]
    t1 = {r["task"]: r for r in d["table1"] if r.get("kind") == "cross" and r.get("pair") == "T2"}
    chat, ca = d["domain"]["T2/chat"], d["domain"]["T2/codealpaca"]
    same, cross = t2_row(ICLR / "generated/samedomain_rows.tex"), t2_row(ICLR / "generated/crossdomain_rows.tex")
    cells = [
        dict(cohort="chat", table="Table 3 same dataset (Chat -> Chat)", fit="Chat (3 fits)", harness="matched (T2/T4 evaluate_matched.py)",
             x_native=chat["fit_ratio"], sd=chat["fit_sd"], tau=chat["fit_tau"], native_tps=chat["native_tps"], native_tau=chat["native_tau"],
             printed=same[0]),
        dict(cohort="codealpaca", table="Table 3 same dataset (CodeAlpaca -> CodeAlpaca)", fit="CodeAlpaca (3 fits)",
             harness="matched (T2/T4 evaluate_matched.py)", x_native=ca["fit_ratio"], sd=ca["fit_sd"], tau=ca["fit_tau"],
             native_tps=ca["native_tps"], native_tau=ca["native_tau"], printed=same[1]),
        dict(cohort="math", table="Table 3 other dataset (NuminaMath -> MATH)", fit="NuminaMath (3 fits)", harness="canonical",
             x_native=t1["math"]["ratio"], sd=t1["math"]["ratio_sd"], tau=t1["math"]["mapped_tau"], native_tps=t1["math"]["ref_tps"],
             native_tau=t1["math"]["ref_tau"], printed=same[2]),
        dict(cohort="gsm", table="Table 3 other dataset (NuminaMath -> GSM8K)", fit="NuminaMath (3 fits)", harness="canonical",
             x_native=t1["gsm"]["ratio"], sd=t1["gsm"]["ratio_sd"], tau=t1["gsm"]["mapped_tau"], native_tps=t1["gsm"]["ref_tps"],
             native_tau=t1["gsm"]["ref_tau"], printed=same[3]),
        dict(cohort="code", table="Table 3 other dataset (CodeAlpaca -> LiveCodeBench)", fit="CodeAlpaca (3 fits)", harness="canonical",
             x_native=p1["lcb_indomain"]["ratio"], sd=p1["lcb_indomain"]["ratio_sd"],
             tau=sum(x["acceptance"] for x in p1["lcb_indomain"]["fits"]) / len(p1["lcb_indomain"]["fits"]),
             native_tps=p1["lcb_indomain"]["native_tps"], printed=same[4]),
        dict(cohort="code", table="Table 4 (NuminaMath -> LiveCodeBench)", fit="NuminaMath (3 fits)", harness="canonical",
             x_native=t1["code"]["ratio"], sd=t1["code"]["ratio_sd"], tau=t1["code"]["mapped_tau"], native_tps=t1["code"]["ref_tps"],
             native_tau=t1["code"]["ref_tau"], printed=cross[0]),
        dict(cohort="chat", table="Table 4 (NuminaMath -> Chat)", fit="NuminaMath (3 fits)", harness="canonical",
             x_native=t1["chat"]["ratio"], sd=t1["chat"]["ratio_sd"], tau=t1["chat"]["mapped_tau"], native_tps=t1["chat"]["ref_tps"],
             native_tau=t1["chat"]["ref_tau"], printed=cross[1]),
        dict(cohort="codealpaca", table="Table 4 (NuminaMath -> CodeAlpaca)", fit="NuminaMath (3 fits)",
             harness="p1_code_pairing eval_codealpaca.py (documented copy of the matched harness)",
             x_native=p1["codealpaca"]["numina_ratio"], sd=p1["codealpaca"]["numina_sd"],
             tau=sum(x["acceptance"] for x in p1["codealpaca"]["numina_fits"]) / 3, native_tps=p1["codealpaca"]["native_tps"],
             native_tau=p1["codealpaca"]["native_acceptance"], printed=cross[2]),
    ]
    for cell in cells:
        if round(cell["x_native"], 3) != cell["printed"][0]:
            raise RuntimeError(f"{cell['table']}: {cell['x_native']} does not print as {cell['printed'][0]}")
        cell["tau_printed"] = cell["printed"][1]
        del cell["printed"]
        if cell["tau"] is None:
            cell["tau"] = cell["tau_printed"]
    e2b = c.read(c.E2B / "summary.json")
    t1sb = c.read(c.T1SB / "summary.json")
    spec = {k: t1sb["arms"][k]["scopes"]["overall"] for k in ("ar", "native", "mapped_mixed")}
    spec_tex = (ICLR / "generated/x_specbench.tex").read_text()
    if f"{spec['mapped_mixed']['x_native']:.3f}" not in spec_tex:
        raise RuntimeError("T1 Spec-Bench summary does not match the printed Table 5")
    return {"source": {"expansion_data": c.sha(ICLR / "audit/expansion_data.json"), "p1_summary": c.sha(ICLR / "audit/sources/p1_summary.json"),
                       "samedomain_rows.tex": c.sha(ICLR / "generated/samedomain_rows.tex"),
                       "crossdomain_rows.tex": c.sha(ICLR / "generated/crossdomain_rows.tex"),
                       "t1_specbench_summary": c.sha(c.T1SB / "summary.json"), "e2b_summary": c.sha(c.E2B / "summary.json")},
            "t2_cells": cells,
            "t1_table5_specbench": {"overall": spec, "categories": {k: {g: t1sb["arms"][k]["scopes"][g]["x_native"]
                                                                        for g in t1sb["arms"][k]["scopes"] if g != "overall"}
                                                                    for k in ("mapped_mixed",)}},
            "e2b": e2b.get("cells", e2b)}


# ------------------------------------------------------------------------------------------------ 6 pins
NODE_CODE = [
    "experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py",
    "experiments/dflash_matched_domain_t2_t4_20260923/audit_preflight.py",
    "experiments/paper_expansion_20260919/collect_missing.py",
    "experiments/paper_expansion_20260919/fit_cross.py",
    "experiments/paper_expansion_20260919/cross_data.py",
    "experiments/paper_expansion_20260919/common.py",
    "experiments/paper_expansion_20260919/evaluate.py",
    "experiments/paper_expansion_20260919/bridge_profile.py",
    "experiments/dflash_mse25_20260914/sampling.py",
    "experiments/dflash_mse50_20260914/sampling.py",
    "experiments/dflash_phase2_20260913/common.py",
    "experiments/dflash_phase2_20260913/interfaces.py",
    "experiments/dflash_phase2_20260913/runtime.py",
    "experiments/dflash_phase2_20260913/assets.py",
    "experiments/dflash_phase2_20260913/configs/T2.json",
    "experiments/dflash_transformers_20260912/upstream/dflash/model.py",
    "experiments/dflash_transformers_20260912/upstream/dflash/benchmark.py",
    "experiments/dflash_transformers_20260912/upstream/dflash/__init__.py",
    "rebuttal/runs/node_stage_20261106/expected_model_hashes.json",
    c.CANONICAL_WARMUP,
    *[c.WORKLOAD.format(task=t) for t in ("math", "gsm", "code", "chat")],
    *c.SPECBENCH_SHARDS,
]
PACKAGE_DATA = [*(f"data/frozen/{d}_train.json" for d in c.DOMAINS), "data/frozen/release_receipt.json",
                "data/selection.json", "data/selection_receipt.json", *(f"fresh/qwen/{x}_fresh.json" for x in FRESH),
                "cohort_selection.json"]
PAPER_HASHES = {  # values the paper's records carry (E3 / E2b pins)
    "experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py": "597ef943172c558a61bd9e7b69aebe630f18108fb6d1171cb36652cef5d281d7",
    "experiments/dflash_matched_domain_t2_t4_20260923/audit_preflight.py": "11681776f5c6b10152fd65ec227d9ba55b6b52bed224c2981c8ecff72a276aa6",
    "experiments/paper_expansion_20260919/collect_missing.py": "b4284de45e9d9b37778ec49e3438e5c64103fa9e3995805fe70f26e2e71127d5",
    "experiments/paper_expansion_20260919/fit_cross.py": "14d87939e4aef9e366de0a17d60fa1f4a4f1a836e44780fb7205c481b4671881",
    "experiments/paper_expansion_20260919/cross_data.py": "bbf190941848e8ac7ed75ce3548947750925681077ea5148d2ccdfdf9d412148",
    "experiments/paper_expansion_20260919/common.py": "65187d9d9a3777ed43e17f92b115c3e461e0a79e1781f205b3a58ccdf42aca20",
    "experiments/paper_expansion_20260919/evaluate.py": "ddc05c57591967afa4ae5e38a8746997a2e0c4305cdf4bf59464b717630c5c0f",
    "experiments/dflash_mse25_20260914/sampling.py": "49f079cb1393bc498e52ef415faefc46dd29f3e778221a2c82bf897c6ff6d049",
    "experiments/dflash_mse50_20260914/sampling.py": "33bebd6328c96a94af79337b5657a51004f6fff2150538b705c3279dfa48941b",
    "experiments/dflash_phase2_20260913/common.py": "1f9e3d858df9aca82e170d87bf0d44b867d6d359d6fb63c8c0cf3dce7b56f719",
    "experiments/dflash_phase2_20260913/interfaces.py": "92a297ad646f2e9ab76d17032229787ae2a6970c66b2a01b67ac841f29d54e4e",
    "experiments/dflash_phase2_20260913/configs/T2.json": "be19ce9f2bd1b2b8065638a09affaf4ee432759bc2734e6db0882d2cee1f3bfb",
    "experiments/dflash_transformers_20260912/upstream/dflash/model.py": "f55b7fe0a4c0b3073e0f9cdce547cce29f4b8e2168c4d2818760007c43b7651e",
    "experiments/dflash_transformers_20260912/upstream/dflash/benchmark.py": "d19d3c1688768e13783150ce23178fcf2ed4c94d9ad7960e96f50c99d8a9d48f",
    c.CANONICAL_WARMUP: "0ac2272b43dd89238c02a4fffc2e4837098d3cc60a14b0e517fe7fcfb9327401",
}
LOCAL_ONLY = [
    "rebuttal/runs/e3_t4_mixed_20261107/data/selection_receipt.json",
    "rebuttal/runs/e3_t4_mixed_20261107/data/decontamination_report.json",
    *(f"rebuttal/runs/e3_t4_mixed_20261107/data/frozen/{d}_train.json" for d in c.DOMAINS),
    "experiments/mixed_fit_t1_20260925/data/selection.json",
    "experiments/mixed_fit_t1_20260925/prepare_cohort.py",
    "experiments/dflash_phase2_remaining_20260915/prompts.json",
    *(f"experiments/dflash_matched_domain_20260922/data/frozen/{d}_train.json" for d in ("codealpaca", "chat")),
    "experiments/specbench_t1_20260925/data/specbench_t1_cohort.json",
    "experiments/specbench_t1_20260925/summary.json",
    "experiments/specbench_t1_20260925/cohort_selection.json",
    "rebuttal/runs/e2a_fresh_transfer_20261106/data/cohort_provenance.json",
    "rebuttal/runs/e2b_t2_refit_20261107/reference/paper_collection_contract.json",
    "rebuttal/runs/e2b_t2_refit_20261107/reference/paper_fit_reference.json",
    "rebuttal/runs/e2b_t2_refit_20261107/summary.json",
]


def pins() -> tuple[dict, str]:
    node = {rel: c.sha(ROOT / rel) for rel in NODE_CODE}
    bad = {k: v for k, v in PAPER_HASHES.items() if node[k] != v}
    if bad:
        raise RuntimeError(f"reused files differ from the paper's recorded hashes: {bad}")
    for rel in PACKAGE_DATA:
        node[f"{c.REL}/{rel}"] = sha_text(OUT[rel]) if rel in OUT else c.sha(HERE / rel)
    local = {rel: c.sha(ROOT / rel) for rel in LOCAL_ONLY}
    lines = "".join(f"{h}  {rel}\n" for rel, h in sorted(node.items()))
    return {"node": node, "local_only": local,
            "note": "node: verified by every job (sha256sum -c required_files.sha256 under the extraction lock) and by "
                    "common_e3b.verify_pins/lock_shared inside every wrapper; local_only: inputs of this preparation"}, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    tok = tokenizer()
    frozen_files, sel = training_rows(tok)
    for d in c.DOMAINS:
        emit(f"data/frozen/{d}_train.json", frozen_files[d], compact=True)
    fresh = fresh_copies(tok)
    spec = specbench_check(tok)
    decon = decontamination(frozen_files)
    emit("data/decontamination_report.json", decon)
    frozen_sha = {f"{d}_train.json": sha_text(OUT[f"data/frozen/{d}_train.json"]) for d in c.DOMAINS}
    selection = {"schema": "relayspec_e3b_t2_mixed_selection_v1", "pair": c.PAIR,
                 "rule": "the E3 / T1-mixed rule unchanged: ascending sha256('20260925-mixed:<domain>:<id>') over each original "
                         "fitting pool, contaminated rows removed first (none), first N 'selected' + next 16 'reserve'",
                 "counts": c.COUNTS, "reserve_per_domain": c.RESERVE, "total": c.TOTAL,
                 "identical_to": {"t1_mixed_selected_ids": True, "e3_rows_including_reserve": True},
                 "t1_mixed_selection_sha256": c.sha(T1_SELECTION), "e3_selection_receipt_sha256": c.sha(E3_RECEIPT),
                 "stats": sel["stats"], "fresh_cohorts": fresh, "specbench_check": spec,
                 "domains": {d: {"rows": sel["selection"][d]} for d in c.DOMAINS}}
    emit("data/selection.json", selection, compact=True)
    sel_sha = sha_text(OUT["data/selection.json"])
    emit("data/frozen/release_receipt.json", {
        "training_ready": True, "decontamination_passed": True, "unresolved_disagreements": 0, "manual_audit_complete": False,
        "manual_release": "validation/selection_release.json (release.py --stage selection) must reference this file's sha256",
        "artifact_sha256_before_release_receipt": frozen_sha, "selection_sha256": sel_sha,
        "decontamination_report_sha256": sha_text(OUT["data/decontamination_report.json"]),
        "counts": {d: c.COUNTS[d] + c.RESERVE for d in c.DOMAINS}})
    emit("data/selection_receipt.json", {
        "selection_sha256": sel_sha, "decontamination_report_sha256": sha_text(OUT["data/decontamination_report.json"]),
        "frozen_release_receipt_sha256": sha_text(OUT["data/frozen/release_receipt.json"]), "frozen_sha256": frozen_sha,
        "counts": c.COUNTS, "reserve_per_domain": c.RESERVE})
    emit("data/paper_reference.json", paper_reference())
    pin, lines = pins()
    emit("data/pins.json", pin)
    OUT["required_files.sha256"] = lines
    if a.check:
        diff = [rel for rel, text in OUT.items() if not (HERE / rel).is_file() or (HERE / rel).read_text() != text]
        print("CHECK", "OK: every frozen file reproduces byte for byte" if not diff else f"DIFFERS: {diff}")
        raise SystemExit(1 if diff else 0)
    for rel, text in OUT.items():
        path = HERE / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    print(json.dumps({"written": sorted(OUT), "stats": sel["stats"], "decontamination_hits": decon["independent_recheck"]["hits"],
                      "specbench": spec}, indent=1))


if __name__ == "__main__":
    main()
