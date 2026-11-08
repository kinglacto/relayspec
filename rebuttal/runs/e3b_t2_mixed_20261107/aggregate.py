#!/usr/bin/env python3
"""E3b stage C2: metrics and comparison tables (CPU, local).

Usage: aggregate.py <node copy>   (needs <copy>/evaluations/*/part0.json) -> results/summary.json, results/comparison.md

Metric (pre-registered, README 2.6). Per run (one arm, one pass, one eval file of 128 rows):
  mean_tps   mean over prompts of output tokens / synchronized request seconds (per-request TPS; the paper's metric)
  pooled_tps sum tokens / sum seconds;  tau  pooled acceptance = sum(acceptance_lengths) / verification steps (incl. bonus)
Fresh / original cells: x_native = mean mapped mean_tps over its 3 passes / mean native mean_tps over its 3 passes (same
cell, same campaign, same node); tau mapped / native = mean over passes; SD over passes; greedy output equality mapped vs
native on pass 0; secondary (original cells only): mapped mean_tps / the paper's native denominator of that cell.
Spec-Bench: the paper's Table 5 aggregation (experiments/specbench_t1_20260925/aggregate.py, as transposed by E3),
unchanged in definition: a pass counts only when all 4 shards are complete; '#pad' rows are excluded from every metric
(determinism check only); per arm mean_tps / tau averaged over passes, overall and per category group; x_native and
x_AR = pass-averaged mean_tps over the pass-averaged native / AR mean_tps in the same scope.
Every run is reported; none is dropped or repeated except a documented infrastructure failure (identical resubmission).
"""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402

GROUPS = ["mt_bench", "translation", "summarization", "qa", "math_reasoning", "rag"]
CATS = [("mt_bench", "MT-Bench"), ("translation", "Translation"), ("summarization", "Summarization"), ("qa", "QA"),
        ("math_reasoning", "Math"), ("rag", "RAG")]


def metrics(rows: list[dict]) -> dict:
    acc = [a for x in rows for a in (x["acceptance_lengths"] or [])]
    return dict(n=len(rows), mean_tps=statistics.mean(len(x["output_ids"]) / x["seconds"] for x in rows),
                pooled_tps=sum(len(x["output_ids"]) for x in rows) / sum(x["seconds"] for x in rows),
                tau=(sum(acc) / len(acc)) if acc else None, output_tokens=sum(len(x["output_ids"]) for x in rows),
                mean_output_tokens=statistics.mean(len(x["output_ids"]) for x in rows),
                hit_cap=sum(x["finish_reason"] == "length" for x in rows), seconds=sum(x["seconds"] for x in rows))


def ms(v):
    v = [x for x in v if x is not None]
    return (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0) if v else (None, None)


def cell_of(k: dict) -> str:
    case = k["case"]
    if case.get("fresh_cohort"):
        return f"fresh_{case['fresh_cohort']}"
    if case["eval"] in c.SPECBENCH_SHARDS:
        return "specbench"
    return "original_" + Path(case["eval"]).name.split("_")[0]


# ------------------------------------------------------------------------------------------------ Spec-Bench (Table 5)
def specbench_collect(files, arm_of, shards):
    """arm_of(contract) -> arm or None. Returns raw[(arm, pass)][shard], runs[(arm, pass)] and pads[(arm, pass)]."""
    shard_of = {p: i for i, p in enumerate(shards)}
    raw = collections.defaultdict(dict)
    for f in files:
        j = json.loads(Path(f).read_text())
        k = j["contract"]
        if not j.get("complete") or len(j["rows"]) != 128 or j.get("preflight") or k["case"]["eval"] not in shard_of:
            continue
        arm = arm_of(k)
        if arm is not None:
            raw[(arm, k["timing_pass"])][shard_of[k["case"]["eval"]]] = dict(rows=j["rows"], job_id=j.get("job_id"), gpu=j.get("gpu_name"))
    runs, pads = {}, {}
    for key, by_shard in raw.items():
        if len(by_shard) != len(shards):
            continue
        rows = [x for s in by_shard.values() for x in s["rows"]]
        runs[key] = {x["id"]: x for x in rows if "#pad" not in x["id"]}
        pads[key] = {x["id"]: x for x in rows if "#pad" in x["id"]}
    return raw, runs, pads


def specbench_summarize(runs, pads, arms: list[dict], cohort: dict) -> dict:
    for key, rows in runs.items():
        assert set(rows) == set(cohort), f"{key}: rows differ from the cohort"

    def by_cat(rows_by_id):
        out = {"overall": metrics(list(rows_by_id.values()))}
        for g in GROUPS:
            out[g] = metrics([x for i, x in rows_by_id.items() if cohort[i]["category"] == g])
        return out

    per_pass = {k: by_cat(v) for k, v in runs.items()}
    out = {}
    for p in arms:
        passes = sorted(r for (a, r) in runs if a == p["arm"])
        cell = dict(arm=p["arm"], family=p.get("family", p["arm"]), passes_complete=passes, passes_expected=p["passes"], scopes={})
        for scope in ["overall"] + GROUPS:
            vals = [per_pass[(p["arm"], r)][scope] for r in passes]
            m, sd = ms([v["mean_tps"] for v in vals])
            t, tsd = ms([v["tau"] for v in vals])
            pt, _ = ms([v["pooled_tps"] for v in vals])
            cell["scopes"][scope] = dict(mean_tps=m, mean_tps_sd_passes=sd, pooled_tps=pt, tau=t, tau_sd_passes=tsd,
                                         mean_output_tokens=vals[0]["mean_output_tokens"] if vals else None,
                                         hit_cap=vals[0]["hit_cap"] if vals else None)
        out[p["arm"]] = cell
    for cell in out.values():
        for scope, s in cell["scopes"].items():
            nat = out.get("native", {}).get("scopes", {}).get(scope, {}).get("mean_tps")
            ar = out.get("ar", {}).get("scopes", {}).get(scope, {}).get("mean_tps")
            s["x_native"] = s["mean_tps"] / nat if s["mean_tps"] and nat else None
            s["x_ar"] = s["mean_tps"] / ar if s["mean_tps"] and ar else None

    def equality(arm, ref, r=0):
        A, B = runs.get((arm, r)), runs.get((ref, r))
        if not A or not B:
            return None
        res = {}
        for scope in ["overall"] + GROUPS:
            ids = [i for i in cohort if scope == "overall" or cohort[i]["category"] == scope]
            res[scope] = dict(n=len(ids), exact=sum(A[i]["output_ids"] == B[i]["output_ids"] for i in ids),
                              prefix=sum(A[i]["output_ids"][:len(B[i]["output_ids"])] == B[i]["output_ids"][:len(A[i]["output_ids"])] for i in ids))
        return res

    eq = {p["arm"]: equality(p["arm"], "native") for p in arms if p["arm"] not in ("native", "ar")}
    eq["native_vs_ar"] = equality("native", "ar")
    det = {}
    for (arm, r), P in pads.items():
        R = runs[(arm, r)]
        det.setdefault(arm, {})[r] = dict(pads=len(P), pad_equal=sum(x["output_ids"] == R[x["id"].replace("#pad", "")]["output_ids"] for x in P.values()))
    for p in arms:
        passes = sorted(r for (a, r) in runs if a == p["arm"])
        if len(passes) > 1:
            base = runs[(p["arm"], passes[0])]
            det.setdefault(p["arm"], {})["cross_pass_equal"] = {r: sum(runs[(p["arm"], r)][i]["output_ids"] == base[i]["output_ids"]
                                                                        for i in cohort) for r in passes[1:]}
    return dict(arms=out, output_equality_pass0=eq, determinism=det,
                per_pass={f"{a}/p{r}": v for (a, r), v in per_pass.items()})


# ------------------------------------------------------------------------------------------------ fresh / original cells
def cells_summarize(files, export_sha: str, paper: dict) -> dict:
    runs = collections.defaultdict(dict)        # (cell, method) -> pass -> run metrics + rows
    for f in files:
        j = json.loads(Path(f).read_text())
        k = j["contract"]
        cell = cell_of(k)
        if cell == "specbench" or not j.get("complete") or j.get("preflight") or len(j["rows"]) != 128:
            continue
        if k["method"] == "mapped" and k["checkpoint_sha"] != export_sha:
            continue
        runs[(cell, k["method"])][k["timing_pass"]] = dict(metrics(j["rows"]), job_id=j.get("job_id"), gpu=j.get("gpu_name"),
                                                           rows={r["id"]: r["output_ids"] for r in j["rows"]})
    out = {}
    for cell in [x["cell"] for x in c.CELLS if x["kind"] != "specbench"]:
        m, n = runs.get((cell, "mapped"), {}), runs.get((cell, "native"), {})
        if not m and not n:
            continue
        mt, msd = ms([v["mean_tps"] for v in m.values()])
        nt, nsd = ms([v["mean_tps"] for v in n.values()])
        cohort = cell.split("_", 1)[1]
        res = dict(passes=dict(mapped=sorted(m), native=sorted(n)),
                   mapped_mean_tps=mt, mapped_sd_passes=msd, native_mean_tps=nt, native_sd_passes=nsd,
                   x_native=mt / nt if mt and nt else None,
                   tau_mapped=ms([v["tau"] for v in m.values()])[0], tau_native=ms([v["tau"] for v in n.values()])[0],
                   pooled_x_native=(ms([v["pooled_tps"] for v in m.values()])[0] / ms([v["pooled_tps"] for v in n.values()])[0]) if m and n else None,
                   output_tokens=dict(mapped=m.get(0, {}).get("output_tokens"), native=n.get(0, {}).get("output_tokens")),
                   cap_hits=dict(mapped=m.get(0, {}).get("hit_cap"), native=n.get(0, {}).get("hit_cap")),
                   outputs_equal_native_pass0=(sum(m[0]["rows"][i] == n[0]["rows"].get(i) for i in m[0]["rows"]) if 0 in m and 0 in n else None),
                   jobs={f"{meth}/p{r}": v["job_id"] for meth, d in (("mapped", m), ("native", n)) for r, v in d.items()})
        if cell.startswith("original_"):
            refs = [x for x in paper["t2_cells"] if x["cohort"] == cohort and x["harness"] == "canonical"]
            if refs and mt:
                res["secondary_mapped_over_paper_native"] = mt / refs[0]["native_tps"]
        out[cell] = res
    return out


def fmt(v, d=3):
    return "-" if v is None else f"{v:.{d}f}"


def comparison(summary: dict, paper: dict, e3sb: dict | None) -> str:
    A = summary["specbench"]["arms"]
    t1 = paper["t1_table5_specbench"]["overall"]
    g = lambda arm, k, scope="overall": ((A.get(arm) or {}).get("scopes", {}).get(scope) or {}).get(k)
    L = ["# E3b — T2 (Qwen3-4B <- Qwen3-8B DFlash), one mixed-domain fit (Table 5 recipe)", "",
         "## Spec-Bench, all 480 prompts (Table 5 protocol; T1 = the paper's Table 5)", "",
         "| Method | T2 TPS | T2 tau | T2 x native | T2 x AR | T1 TPS | T1 x native | T1 x AR |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, name in (("ar", "Autoregressive"), ("native", "Native drafter"), ("mapped", "RelaySpec, mixed fit")):
        t1arm = {"mapped": "mapped_mixed"}.get(arm, arm)
        L.append(f"| {name} | {fmt(g(arm, 'mean_tps'), 2)} | {fmt(g(arm, 'tau'), 2)} | {fmt(g(arm, 'x_native'))} | {fmt(g(arm, 'x_ar'), 2)} | "
                 f"{fmt(t1[t1arm]['mean_tps'], 2)} | {fmt(t1[t1arm]['x_native'])} | {fmt(t1[t1arm]['x_ar'], 2)} |")
    L += ["", "Per category, mixed fit x native (T2; T1 Table 5 mixed fit in parentheses) and tau mapped / native (T2):", "",
          "| | " + " | ".join(n for _, n in CATS) + " |", "|---|" + "---:|" * len(CATS),
          "| x native | " + " | ".join(f"{fmt(g('mapped', 'x_native', k))} ({fmt(paper['t1_table5_specbench']['categories']['mapped_mixed'].get(k))})" for k, _ in CATS) + " |",
          "| tau | " + " | ".join(f"{fmt(g('mapped', 'tau', k), 2)} / {fmt(g('native', 'tau', k), 2)}" for k, _ in CATS) + " |",
          "| x AR (mixed) | " + " | ".join(fmt(g("mapped", "x_ar", k), 2) for k, _ in CATS) + " |"]
    if e3sb:
        e = (e3sb.get("arms", {}).get("mapped_mixed") or {}).get("scopes", {}).get("overall") or {}
        L += ["", f"E3 (T4 Llama-3.1-8B <- Qwen3-4B) mixed fit on the same benchmark: x native {fmt(e.get('x_native'))}, x AR {fmt(e.get('x_ar'), 2)}."]
    C = summary["cells"]
    e2b = {"fresh_code": (0.912, "E2b fresh LCB, CodeAlpaca refit"), "fresh_codealpaca": (0.929, "E2b fresh CodeAlpaca, CodeAlpaca refit (matched harness)")}
    L += ["", "## Fresh cohorts (E2a, never used anywhere; canonical evaluator)", "",
          "| Cohort | E3b x native | tau mapped / native | outputs = native | Comparators (other fits / prompts) |", "|---|---:|---:|---:|---|"]
    for cell in ("fresh_math", "fresh_gsm", "fresh_chat", "fresh_code", "fresh_codealpaca"):
        if cell not in C:
            continue
        x = C[cell]
        cohort = cell.split("_", 1)[1]
        comp = [f"paper {r['table'].split(' (')[0]} {r['fit']}: {r['x_native']:.3f}" for r in paper["t2_cells"] if r["cohort"] == cohort]
        if cell in e2b:
            comp.insert(0, f"{e2b[cell][1]}: {e2b[cell][0]:.3f}")
        L.append(f"| {cohort} | **{fmt(x['x_native'])}** | {fmt(x['tau_mapped'], 2)} / {fmt(x['tau_native'], 2)} | "
                 f"{x['outputs_equal_native_pass0']}/128 | {'; '.join(comp)} |")
    L += ["", "## Original T2 cohorts (configs/T2.json workloads; canonical evaluator, as the paper's Table 3/4 T2 cells)", "",
          "| Cohort | E3b x native | tau mapped / native | Paper cell (fit, harness): x native, tau | E3b mapped / paper native |", "|---|---:|---:|---|---:|"]
    for cell in ("original_math", "original_gsm", "original_code", "original_chat"):
        if cell not in C:
            continue
        x = C[cell]
        cohort = cell.split("_", 1)[1]
        comp = [f"{r['table']} ({r['fit']}, {r['harness'].split(' ')[0]}): {r['x_native']:.3f}, {r['tau']:.2f}" for r in paper["t2_cells"] if r["cohort"] == cohort]
        L.append(f"| {cohort} | **{fmt(x['x_native'])}** | {fmt(x['tau_mapped'], 2)} / {fmt(x['tau_native'], 2)} | {'<br>'.join(comp)} | "
                 f"{fmt(x.get('secondary_mapped_over_paper_native'))} |")
    L += ["", "Qualifications: one fit (no across-fit SD; the paper's T2 cells average three fits, SD <= 0.035); natives are fresh "
              "same-campaign passes on the same node; Table 3 Chat/CodeAlpaca cells were measured with the matched harness (for T2 "
              "the Table 3 and Table 4 Chat cells use the same 128 prompts with identical Qwen token IDs); fresh CodeAlpaca/LCB "
              "comparators are E2b's single CodeAlpaca refit."]
    return "\n".join(L) + "\n"


def main() -> None:
    src = Path(sys.argv[1]) / "evaluations"
    files = sorted(src.glob("*/part0.json"))
    plan = c.read(HERE / "plan.json")
    paper = c.read(HERE / "data/paper_reference.json")
    export_sha = c.export_release()["export_sha256"]

    def arm_of(k):
        if k["case"].get("pair") != c.PAIR:
            return None
        if k["method"] == "mapped":
            return "mapped" if k["checkpoint_sha"] == export_sha else None
        return k["method"]

    cohort = {r["id"]: r for r in c.read(c.ROOT / c.SPECBENCH_COHORT)}
    raw, runs, pads = specbench_collect(files, arm_of, c.SPECBENCH_SHARDS)
    arms = [dict(arm=p["method"], passes=p["passes"]) for p in plan if p["kind"] == "specbench"]
    summary = {"specbench": specbench_summarize(runs, pads, arms, cohort),
               "specbench_jobs": {f"{a}/p{r}": {k: v["job_id"] for k, v in d.items()} for (a, r), d in raw.items()},
               "cells": cells_summarize(files, export_sha, paper), "export_sha256": export_sha,
               "missing": [f"{p['cell']}/{p['arm']}" for p in plan if p["kind"] != "specbench"]}
    summary["missing"] = [m for m in summary["missing"] if m.split("/")[0] not in summary["cells"]] + \
        [f"specbench/{p['arm']}/p{r}" for p in arms for r in p["passes"] if (p["arm"], r) not in runs]
    e3sb_path = c.E3 / "specbench/results/summary.json"
    e3sb = c.read(e3sb_path) if e3sb_path.is_file() else None
    c.write(HERE / "results/summary.json", summary)
    (HERE / "results/comparison.md").write_text(comparison(summary, paper, e3sb))
    print((HERE / "results/comparison.md").read_text())
    print("missing:", summary["missing"])


if __name__ == "__main__":
    main()
