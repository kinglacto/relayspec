#!/usr/bin/env python3
"""E3 stage C: summarize the 36 full evaluation runs and compare with the paper's T4 single-domain fits (CPU, local).

Metric definitions are the paper's (expansion_results.md "Metric definitions"; E2a aggregate.py):
  request TPS  = mean over the 128 prompts of output tokens / CUDA-synchronized generation seconds (one run)
  tau          = pooled acceptance: sum of acceptance lengths / number of verification steps (incl. bonus token)
Pre-registered (README): per cell, mapped = mean request TPS over its three timing passes; native = mean over its
three fresh passes on the same node in the same campaign; x-native = mapped / native; tau = mean over passes.
Secondary (reported, not primary): x-native against the paper's native denominator for the same cell.
Every planned run must be present, complete and 128 rows; missing runs are reported, never imputed.

Usage: aggregate.py <node package dir copy>   (needs evaluations/*/part0.json and matched/evaluations/*/pass*.json)
Writes results/summary.json and results/comparison.md.
"""

from __future__ import annotations

import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

LABEL = {"canonical_math": "MATH", "canonical_gsm": "GSM8K", "canonical_code": "LiveCodeBench",
         "canonical_chat": "Chat (Table 4 cohort)", "matched_chat": "Chat (UltraFeedback, Table 3 cohort)",
         "matched_codealpaca": "CodeAlpaca"}


def run_metrics(value: dict) -> dict:
    rows = value["rows"]
    acc = [x for r in rows for x in r["acceptance_lengths"]]
    return dict(request_tps=st.mean(len(r["output_ids"]) / r["seconds"] for r in rows),
                pooled_tps=sum(len(r["output_ids"]) for r in rows) / sum(r["seconds"] for r in rows),
                tau=sum(acc) / len(acc), output_tokens=sum(len(r["output_ids"]) for r in rows),
                cap_hits=sum(r["finish_reason"] == "length" for r in rows), job_id=value.get("job_id"),
                gpu=value.get("gpu_name"), outputs={r["id"]: r["output_ids"] for r in rows})


def main() -> None:
    src = Path(sys.argv[1])
    plan = e3.read(HERE / "plan.json")
    export_sha = e3.require_release(HERE / "validation/export_release.json")["export_sha256"]
    paper = e3.read(HERE / "data/paper_reference.json")["cells"]
    runs = {}
    for f in sorted((src / "evaluations").glob("*/part0.json")):
        v = e3.read(f)
        c = v["contract"]
        if v.get("preflight") or not v.get("complete") or len(v["rows"]) != 128 or c["case"].get("pair") != e3.PAIR:
            continue
        cell = next((p for p in plan if p["harness"] == "canonical" and p["eval_file"] == c["case"]["eval"]
                     and p["method"] == c["method"] and (p["method"] != "mapped" or c["checkpoint_sha"] == export_sha)), None)
        if cell:
            runs.setdefault(cell["tag"], {})[c["timing_pass"]] = run_metrics(v)
    for f in sorted((src / "matched/evaluations").glob("*/pass*.json")):
        v = e3.read(f)
        c = v["contract"]
        if v.get("preflight") or not v.get("complete") or len(v["rows"]) != 128:
            continue
        cell = next((p for p in plan if p["harness"] == "matched" and p["cohort"] == c["domain"] and p["method"] == c["method"]
                     and (p["method"] != "mapped" or c["checkpoint_sha256"] == export_sha)), None)
        if cell:
            runs.setdefault(cell["tag"], {})[int(re.match(r"pass(\d)\.json", f.name).group(1))] = run_metrics(v)
    missing = [f"{p['tag']} pass {r}" for p in plan for r in p["passes"] if r not in runs.get(p["tag"], {})]
    cells = []
    for key in dict.fromkeys(f"{p['harness']}_{p['cohort']}" for p in plan):
        m, n = runs.get(f"{key}_mapped", {}), runs.get(f"{key}_native", {})
        cell = dict(cell=key, label=LABEL[key], mapped_passes=len(m), native_passes=len(n))
        if m and n:
            mt = [x["request_tps"] for x in m.values()]
            nt = [x["request_tps"] for x in n.values()]
            cell.update(mapped_tps=st.mean(mt), mapped_tps_sd=st.stdev(mt) if len(mt) > 1 else None,
                        native_tps=st.mean(nt), native_tps_sd=st.stdev(nt) if len(nt) > 1 else None,
                        x_native=st.mean(mt) / st.mean(nt), mapped_tau=st.mean(x["tau"] for x in m.values()),
                        native_tau=st.mean(x["tau"] for x in n.values()),
                        mapped_pooled_tps=st.mean(x["pooled_tps"] for x in m.values()),
                        native_pooled_tps=st.mean(x["pooled_tps"] for x in n.values()),
                        cap_hits_mapped=[x["cap_hits"] for x in m.values()],
                        info_outputs_equal_native=sum(m[min(m)]["outputs"][i] == n[min(n)]["outputs"].get(i)
                                                      for i in m[min(m)]["outputs"]))
            refs = [p for p in paper if p["cell"] == key]
            cell["paper"] = [dict(table=r["table"], fit=r["fit"], x_native=r["x_native"], sd=r["sd"], tau=r["tau"],
                                  paper_native_tps=r["native_tps"],
                                  e3_x_paper_native=cell["mapped_tps"] / r["native_tps"],
                                  delta_x_native=cell["x_native"] - r["x_native"]) for r in refs]
        cells.append(cell)
    # Descriptive gap closure for the Table 4 cells (README 2.5): (E3 - NuminaMath fit) / (in-domain fit - NuminaMath fit).
    by = {c["cell"]: c for c in cells}
    for key, low_cell, high_cell, note in (("canonical_code", "canonical_code", "canonical_code", "same cohort"),
                                           ("matched_codealpaca", "matched_codealpaca", "matched_codealpaca", "same cohort"),
                                           ("canonical_chat", "canonical_chat", "matched_chat",
                                            "informational: in-domain reference is the Table 3 cohort (matched harness, other date)")):
        c = by.get(key, {})
        low = next((r for r in paper if r["cell"] == low_cell and r["fit"].startswith("NuminaMath")), None)
        high = next((r for r in paper if r["cell"] == high_cell and not r["fit"].startswith("NuminaMath")), None)
        if "x_native" in c and low and high:
            c["gap_closed"] = dict(value=(c["x_native"] - low["x_native"]) / (high["x_native"] - low["x_native"]),
                                   numina=low["x_native"], in_domain=high["x_native"], note=note)
    summary = dict(complete=not missing, missing_runs=missing, export_sha256=export_sha, cells=cells,
                   runs={t: {r: {k: v for k, v in x.items() if k != "outputs"} for r, x in d.items()} for t, d in runs.items()})
    e3.write(HERE / "results/summary.json", summary)
    lines = ["| Evaluation cohort | Paper fit (table) | Paper x-native | Paper tau | E3 mixed x-native | E3 tau | Delta | E3 vs paper native |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in cells:
        for r in c.get("paper", []):
            lines.append(f"| {c['label']} | {r['fit']} ({r['table'].split(' (')[0]}) | {r['x_native']:.3f} | {r['tau']:.2f} | "
                         f"{c['x_native']:.3f} | {c['mapped_tau']:.2f} | {r['delta_x_native']:+.3f} | {r['e3_x_paper_native']:.3f} |")
    note = ("\nE3 x-native uses three fresh native passes from the same campaign/node; 'E3 vs paper native' divides the same "
            "E3 mapped mean by the paper's native mean for that cell (secondary).\n")
    for c in cells:
        if "gap_closed" in c:
            g = c["gap_closed"]
            note += (f"\nGap closed ({c['label']}): (E3 - NuminaMath {g['numina']:.3f}) / (in-domain {g['in_domain']:.3f} - "
                     f"NuminaMath) = {g['value']:.2f} [{g['note']}]")
    note += "\n"
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/comparison.md").write_text("\n".join(lines) + "\n" + note + ("" if not missing else f"\nMISSING: {missing}\n"))
    print("\n".join(lines))
    print("COMPLETE" if not missing else f"INCOMPLETE: {missing}")


if __name__ == "__main__":
    main()
