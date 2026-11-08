#!/usr/bin/env python3
"""Summarize the Spec-Bench T4 full runs (CPU only, local).

Usage: aggregate.py <node copy of this folder>   (needs <copy>/evaluations/*/part0.json)
Metrics are experiments/specbench_t1_20260925/aggregate.py's (the paper's Table 5 source), unchanged:
each <key>/part0.json (one 128-row shard of one arm and pass) is matched to its arm by method + checkpoint sha, to its
shard by case.eval and to its pass by timing_pass; a pass counts only when all four shards are complete; pad rows
('#pad') are excluded from every metric and used only for the determinism check.
  mean_tps    mean over the 480 questions of returned tokens / request seconds (per-request TPS)
  pooled_tps  sum tokens / sum seconds
  tau         pooled acceptance length = sum(acceptance_lengths) / number of verification steps (incl. bonus)
per pass, then mean and sample SD over passes; overall and per category group. x_native / x_ar = pass-averaged mean_tps
over the pass-averaged native / AR mean_tps (same scope); for mapped arms x_native is the mapped/native ratio. Fit families
(numina_fits: 2 fits, chat_fits: 3 fits): mean and sample SD across fits of each fit's pass-averaged value. Output equality
(pass 0 vs native, native vs AR), cross-pass and pad determinism. Writes results/summary.json and results/comparison.md
(T4 next to the paper's T1 Table 5 values from experiments/specbench_t1_20260925/summary.json).
"""
import collections
import json
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_sb as sb  # noqa: E402

GROUPS = sb.GROUPS
CATS = [("mt_bench", "MT-Bench"), ("translation", "Translation"), ("summarization", "Summarization"), ("qa", "QA"),
        ("math_reasoning", "Math"), ("rag", "RAG")]


def collect(src, plan, sel, cohort):
    shard_of = {p: i for i, p in enumerate(sel["shards"])}
    raw = collections.defaultdict(dict)  # (arm, pass) -> shard -> rows
    for f in sorted(Path(src).glob("*/part0.json")):
        j = json.loads(f.read_text())
        c = j["contract"]
        if not j.get("complete") or len(j["rows"]) != 128 or j.get("preflight"):
            continue
        shard = shard_of.get(c["case"]["eval"])
        if shard is None:
            continue
        arm = next((p["arm"] for p in plan if p["method"] == c["method"] and
                    (p["method"] != "mapped" or c["checkpoint_sha"] == p["checkpoint_sha256"])), None)
        if arm is None:
            continue
        raw[(arm, c["timing_pass"])][shard] = dict(rows=j["rows"], job_id=j.get("job_id"), gpu=j.get("gpu_name"))
    runs, pads = {}, {}
    for (arm, r), shards in raw.items():
        if len(shards) != len(sel["shards"]):
            continue
        rows = [x for s in shards.values() for x in s["rows"]]
        runs[(arm, r)] = {x["id"]: x for x in rows if "#pad" not in x["id"]}
        pads[(arm, r)] = {x["id"]: x for x in rows if "#pad" in x["id"]}
        assert set(runs[(arm, r)]) == set(cohort), f"{arm} pass {r}: rows differ from the cohort"
    return raw, runs, pads


def metrics(rows):
    acc = [a for x in rows for a in (x["acceptance_lengths"] or [])]
    return dict(n=len(rows), mean_tps=statistics.mean(len(x["output_ids"]) / x["seconds"] for x in rows),
                pooled_tps=sum(len(x["output_ids"]) for x in rows) / sum(x["seconds"] for x in rows),
                tau=(sum(acc) / len(acc)) if acc else None, output_tokens=sum(len(x["output_ids"]) for x in rows),
                mean_output_tokens=statistics.mean(len(x["output_ids"]) for x in rows),
                hit_cap=sum(x["finish_reason"] == "length" for x in rows), seconds=sum(x["seconds"] for x in rows))


def ms(v):
    v = [x for x in v if x is not None]
    return (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0) if v else (None, None)


def summarize(raw, runs, pads, plan, cohort):
    def by_cat(rows_by_id):
        out = {"overall": metrics(list(rows_by_id.values()))}
        for g in GROUPS:
            out[g] = metrics([x for i, x in rows_by_id.items() if cohort[i]["category"] == g])
        return out

    per_pass = {k: by_cat(v) for k, v in runs.items()}
    arms = {}
    for p in plan:
        passes = sorted(r for (a, r) in runs if a == p["arm"])
        cell = dict(arm=p["arm"], family=p["family"], passes_complete=passes, passes_expected=p["passes"], scopes={})
        for scope in ["overall"] + GROUPS:
            vals = [per_pass[(p["arm"], r)][scope] for r in passes]
            m, sd = ms([v["mean_tps"] for v in vals])
            t, tsd = ms([v["tau"] for v in vals])
            pt, _ = ms([v["pooled_tps"] for v in vals])
            cell["scopes"][scope] = dict(mean_tps=m, mean_tps_sd_passes=sd, pooled_tps=pt, tau=t, tau_sd_passes=tsd,
                                         mean_output_tokens=vals[0]["mean_output_tokens"] if vals else None,
                                         hit_cap=vals[0]["hit_cap"] if vals else None)
        arms[p["arm"]] = cell
    for cell in arms.values():
        for scope, s in cell["scopes"].items():
            nat = arms.get("native", {}).get("scopes", {}).get(scope, {}).get("mean_tps")
            ar = arms.get("ar", {}).get("scopes", {}).get(scope, {}).get("mean_tps")
            s["x_native"] = s["mean_tps"] / nat if s["mean_tps"] and nat else None
            s["x_ar"] = s["mean_tps"] / ar if s["mean_tps"] and ar else None
    families = {}
    counts = collections.Counter(p["family"] for p in plan)
    for fam in [f for f, n in counts.items() if n >= 2]:
        members = [p["arm"] for p in plan if p["family"] == fam]
        complete = [m for m in members if arms[m]["scopes"]["overall"]["mean_tps"] is not None]
        families[fam] = dict(members=members, complete=complete, scopes={})
        for scope in ["overall"] + GROUPS:
            d = {}
            for k in ["mean_tps", "tau", "x_native", "x_ar"]:
                m, sd = ms([arms[a]["scopes"][scope][k] for a in complete])
                d[k] = m
                d[k + "_sd_fits"] = sd
            families[fam]["scopes"][scope] = d

    def equality(arm, ref, r=0):
        A, B = runs.get((arm, r)), runs.get((ref, r))
        if not A or not B:
            return None
        out = {}
        for scope in ["overall"] + GROUPS:
            ids = [i for i in cohort if scope == "overall" or cohort[i]["category"] == scope]
            ex = sum(A[i]["output_ids"] == B[i]["output_ids"] for i in ids)
            pre = sum(A[i]["output_ids"][:len(B[i]["output_ids"])] == B[i]["output_ids"][:len(A[i]["output_ids"])] for i in ids)
            out[scope] = dict(n=len(ids), exact=ex, prefix=pre)
        return out

    eq = {p["arm"]: equality(p["arm"], "native") for p in plan if p["arm"] not in ("native", "ar")}
    eq["native_vs_ar"] = equality("native", "ar")
    determinism = {}
    for (arm, r), P in pads.items():
        R = runs[(arm, r)]
        determinism.setdefault(arm, {})[r] = dict(pads=len(P), pad_equal=sum(x["output_ids"] == R[x["id"].replace("#pad", "")]["output_ids"]
                                                                              for x in P.values()))
    for p in plan:
        passes = sorted(r for (a, r) in runs if a == p["arm"])
        if len(passes) > 1:
            base = runs[(p["arm"], passes[0])]
            determinism.setdefault(p["arm"], {})["cross_pass_equal"] = {
                r: sum(runs[(p["arm"], r)][i]["output_ids"] == base[i]["output_ids"] for i in cohort) for r in passes[1:]}
    return dict(arms=arms, families=families, output_equality_pass0=eq, determinism=determinism,
                per_pass={f"{a}/p{r}": v for (a, r), v in per_pass.items()},
                jobs={f"{a}/p{r}": {k: dict(job_id=v["job_id"], gpu=v["gpu"]) for k, v in raw[(a, r)].items()} for (a, r) in raw})


def fmt(v, d=3):
    return "-" if v is None else f"{v:.{d}f}"


def comparison(summary, t1):
    """Markdown: T4 (this stage) next to the paper's T1 Table 5 (tab:x-specbench) values."""
    A, F = summary["arms"], summary["families"]
    TA, TF = t1["arms"], t1["families"]

    def row(name, s, n_fits, t1s, t1name):
        sd = lambda k: f"±{s[k + '_sd_fits']:.3f}" if s and s.get(k + "_sd_fits") is not None and n_fits > 1 else ""
        return (f"| {name} | {n_fits if n_fits else '--'} | {fmt(s and s['mean_tps'], 2)} | {fmt(s and s['tau'], 2)} | {fmt(s and s['x_native'])}{sd('x_native')} | "
                f"{fmt(s and s['x_ar'], 2)} | {t1name} | {fmt(t1s and t1s['mean_tps'], 2)} | {fmt(t1s and t1s['x_native'])} | {fmt(t1s and t1s['x_ar'], 2)} |")
    get = lambda d, k: (d.get(k) or {}).get("scopes", {}).get("overall")
    lines = ["# E3 Spec-Bench (T4: Llama-3.1-8B-Instruct <- Qwen3-4B), all 480 prompts, Table 5 protocol", "",
             "| T4 method | Fits | TPS | tau | x native | x AR | T1 (paper Table 5) | T1 TPS | T1 x native | T1 x AR |",
             "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
             row("Autoregressive", get(A, "ar"), 0, get(TA, "ar"), "Autoregressive"),
             row("Native Llama-3.1-8B drafter", get(A, "native"), 0, get(TA, "native"), "Native Qwen3-8B drafter"),
             row("RelaySpec, NuminaMath fits", get(F, "numina_fits"), len((F.get("numina_fits") or {}).get("complete", [])),
                 get(TF, "math_fits"), "RelaySpec, math fits (3)"),
             row("RelaySpec, Chat fits", get(F, "chat_fits"), len((F.get("chat_fits") or {}).get("complete", [])),
                 get(TF, "chat_fits"), "RelaySpec, chat fits (3)"),
             row("RelaySpec, mixed fit (E3)", get(A, "mapped_mixed"), 1, get(TA, "mapped_mixed"), "RelaySpec, mixed fit"),
             "", "Per category, throughput / native (T4; T1 paper value in parentheses):", "",
             "| Fit | " + " | ".join(c for _, c in CATS) + " |", "|---|" + "---:|" * len(CATS)]
    for name, src, key, t1src, t1key in [("NuminaMath fits", F, "numina_fits", TF, "math_fits"), ("Chat fits", F, "chat_fits", TF, "chat_fits"),
                                         ("Mixed fit", A, "mapped_mixed", TA, "mapped_mixed")]:
        cells = []
        for c, _ in CATS:
            v = ((src.get(key) or {}).get("scopes", {}).get(c) or {}).get("x_native")
            w = ((t1src.get(t1key) or {}).get("scopes", {}).get(c) or {}).get("x_native")
            cells.append(f"{fmt(v)} ({fmt(w)})")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "Per category, speedup over AR (x AR), T4:", "", "| Method | " + " | ".join(c for _, c in CATS) + " |",
              "|---|" + "---:|" * len(CATS)]
    for name, src, key in [("Native", A, "native"), ("NuminaMath fits", F, "numina_fits"), ("Chat fits", F, "chat_fits"),
                           ("Mixed fit", A, "mapped_mixed")]:
        lines.append(f"| {name} | " + " | ".join(fmt(((src.get(key) or {}).get("scopes", {}).get(c) or {}).get("x_ar"), 2) for c, _ in CATS) + " |")
    lines += ["", "Qualifications: T4 NuminaMath fits are 2 (subsets 43/44; the paper's T1 math row averages 3); the mixed fit is one "
                  "fit (no across-fit SD); single-pass reference fits; AR one pass. T1 and T4 differ in target, drafter and prompt "
                  "rendering, so only the within-pair ratios are comparable."]
    return "\n".join(lines) + "\n"


def main():
    src = Path(sys.argv[1]) / "evaluations"
    plan = sb.read(HERE / "plan.json")
    sel = sb.read(HERE / "cohort_selection.json")
    cohort = {r["id"]: r for r in sb.read(sb.ROOT / sel["cohort"])}
    raw, runs, pads = collect(src, plan, sel, cohort)
    summary = summarize(raw, runs, pads, plan, cohort)
    t1_path = sb.T1SB / "summary.json"
    paper_src = sb.ROOT / "ICLR_v2/audit/sources/specbench_summary.json"
    summary["t1_reference"] = dict(path=str(t1_path.relative_to(sb.ROOT)), sha256=sb.sha(t1_path),
                                   identical_to_paper_source=paper_src.is_file() and sb.sha(paper_src) == sb.sha(t1_path))
    sb.write(HERE / "results/summary.json", summary)
    (HERE / "results/comparison.md").write_text(comparison(summary, sb.read(t1_path)))
    arms, families, eq = summary["arms"], summary["families"], summary["output_equality_pass0"]
    f = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"
    print(f"{'arm':<24}{'passes':>7}  {'TPS':>14}  {'tau':>6}  {'xNative':>8}  {'xAR':>6}  eq/native(pass0)")
    for a, c in arms.items():
        s = c["scopes"]["overall"]
        e = (eq.get(a) or {}).get("overall")
        print(f"{a:<24}{len(c['passes_complete'])}/{len(c['passes_expected']):<5}  {f(s['mean_tps'])}±{f(s['mean_tps_sd_passes'])}"
              f"  {f(s['tau'])}  {f(s['x_native'], 4)}  {f(s['x_ar'], 3)}  {'' if not e else str(e['exact']) + '/' + str(e['n'])}")
    for fam, d in families.items():
        s = d["scopes"]["overall"]
        print(f"{fam} ({len(d['complete'])}/{len(d['members'])} fits): x_native {f(s['x_native'], 4)}±{f(s['x_native_sd_fits'], 4)}, "
              f"x_AR {f(s['x_ar'], 3)}, tau {f(s['tau'])}")
    print("determinism:", json.dumps(summary["determinism"]))
    print("wrote results/summary.json, results/comparison.md")


if __name__ == "__main__":
    main()
