#!/usr/bin/env python3
"""Aggregate the E3b Modal runs (2026-11-09). CPU, local.

  python3 modal_setup/e3b_modal_aggregate.py [results dir, default modal_setup/results_e3b_original_numina]
  -> <results dir>/summary_modal.json and prints the tables.

Inputs: <results dir>/<run name>/e3b/evaluations/<key>/part0.json (canonical evaluator) or pass<R>.json (matched harness),
as copied from the relayspec-work volume. Metrics are E3b's (rebuttal/runs/e3b_t2_mixed_20261107/aggregate.py, imported:
metrics(), cells_summarize()) and E2b's for the matched cell (same definitions): request TPS = mean over prompts of output
tokens / synchronized seconds; tau = pooled acceptance (sum of acceptance lengths / verification steps, incl. bonus);
x native = mean mapped request TPS over its passes / mean native request TPS over its passes; outputs equal = greedy mapped
vs native output_ids on pass 0. Added (Modal-specific): per-pass same-container ratios (mapped and native of one pass ran
back to back in one container, the Modal analogue of Turing's same node).
"""

from __future__ import annotations

import collections
import json
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "rebuttal/runs/e3b_t2_mixed_20261107"
sys.path.insert(0, str(PKG))
import common_e3b as c  # noqa: E402
import aggregate as agg  # noqa: E402  (E3b's aggregate; main() not run)

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "modal_setup/results_e3b_original_numina"
TURING_CHAT = {"mapped": REPO / "modal_setup/e3b_inputs/turing_chat/87997d9428dcbcce00a819c4743020020044fd3dc60aafccb4771811c8df0f45/part0.json",
               "native": REPO / "modal_setup/e3b_inputs/turing_chat/3533b403509263b609f929348f1b93c54c720e08e557db142772a9fefdbe2a55/part0.json"}
TURING_CODEALPACA = {"native": REPO / "modal_setup/e3b_inputs/turing_e2b_codealpaca/ce945d8b67d8cf5cdc6054f4386526e9dd8658e8eb9b478e6d08eae4b45d8e85/pass0.json",
                     "mapped_e2b_refit": REPO / "modal_setup/e3b_inputs/turing_e2b_codealpaca/948726f71ad6d3f02e5445c375990ead5de760293b84dde0855bf16519032676/pass0.json"}
EXPORT_SHA = c.read(PKG / "validation/export_release.json")["export_sha256"]


def load_runs():
    runs = []
    for f in sorted(RES.glob("*/e3b/evaluations/*/*.json")):
        j = json.loads(f.read_text())
        if not j.get("complete") or j.get("preflight") or len(j["rows"]) != 128:
            print("SKIP incomplete", f)
            continue
        k = j["contract"]
        matched = f.name.startswith("pass")
        cell = "original_codealpaca_matched" if matched else agg.cell_of(k)
        rpass = j["timing_pass"] if matched else k["timing_pass"]
        ck = k.get("checkpoint_sha256") if matched else k.get("checkpoint_sha")
        if k["method"] == "mapped" and ck != EXPORT_SHA:
            raise SystemExit(f"{f}: mapped checkpoint is not the E3b export")
        runs.append(dict(file=str(f.relative_to(RES)), run=f.parts[len(RES.parts)], cell=cell, method=k["method"],
                         timing_pass=rpass, job_id=j.get("job_id"), gpu=j.get("gpu_name"), key=j["key"], j=j,
                         m=agg.metrics(j["rows"])))
    return runs


def eq(a_rows, b_rows):
    A = {r["id"]: r["output_ids"] for r in a_rows}
    B = {r["id"]: r["output_ids"] for r in b_rows}
    assert set(A) == set(B)
    return sum(A[i] == B[i] for i in A)


def summarize_cell(cell_runs):
    by = collections.defaultdict(dict)
    for r in cell_runs:
        if r["timing_pass"] in by[r["method"]]:
            raise SystemExit(f"duplicate {r['cell']} {r['method']} pass {r['timing_pass']}")
        by[r["method"]][r["timing_pass"]] = r
    m, n = by.get("mapped", {}), by.get("native", {})
    mt = st.mean(v["m"]["mean_tps"] for v in m.values()) if m else None
    nt = st.mean(v["m"]["mean_tps"] for v in n.values()) if n else None
    same = {}
    for p in sorted(set(m) & set(n)):
        same[p] = dict(ratio=m[p]["m"]["mean_tps"] / n[p]["m"]["mean_tps"], same_container=m[p]["job_id"] == n[p]["job_id"],
                       job_id=m[p]["job_id"], mapped_tps=m[p]["m"]["mean_tps"], native_tps=n[p]["m"]["mean_tps"])
    return dict(passes=dict(mapped=sorted(m), native=sorted(n)), mapped_mean_tps=mt, native_mean_tps=nt,
                mapped_sd_passes=st.stdev([v["m"]["mean_tps"] for v in m.values()]) if len(m) > 1 else None,
                native_sd_passes=st.stdev([v["m"]["mean_tps"] for v in n.values()]) if len(n) > 1 else None,
                x_native=mt / nt if mt and nt else None,
                tau_mapped=st.mean(v["m"]["tau"] for v in m.values()) if m else None,
                tau_native=st.mean(v["m"]["tau"] for v in n.values()) if n else None,
                tau_identical_across_passes=dict(mapped=len({round(v["m"]["tau"], 12) for v in m.values()}) <= 1,
                                                 native=len({round(v["m"]["tau"], 12) for v in n.values()}) <= 1),
                outputs_equal_native_pass0=eq(m[0]["j"]["rows"], n[0]["j"]["rows"]) if 0 in m and 0 in n else None,
                cross_pass_outputs_equal=dict(mapped={p: eq(m[p]["j"]["rows"], m[0]["j"]["rows"]) for p in m if p and 0 in m},
                                              native={p: eq(n[p]["j"]["rows"], n[0]["j"]["rows"]) for p in n if p and 0 in n}),
                cap_hits=dict(mapped=m[0]["m"]["hit_cap"] if 0 in m else None, native=n[0]["m"]["hit_cap"] if 0 in n else None),
                output_tokens=dict(mapped=m[0]["m"]["output_tokens"] if 0 in m else None, native=n[0]["m"]["output_tokens"] if 0 in n else None),
                per_pass_same_container=same,
                mean_of_same_container_ratios=st.mean(v["ratio"] for v in same.values()) if same else None,
                runs={f"{meth}/p{p}": dict(run=v["run"], job_id=v["job_id"], key=v["key"], mean_tps=v["m"]["mean_tps"],
                                           tau=v["m"]["tau"], seconds=v["m"]["seconds"], file=v["file"])
                      for meth, d in (("mapped", m), ("native", n)) for p, v in sorted(d.items())})


def parity(runs):
    T = {meth: json.loads(p.read_text()) for meth, p in TURING_CHAT.items()}
    tm = {meth: agg.metrics(T[meth]["rows"]) for meth in T}
    out = dict(turing=dict(mapped_p0=dict(mean_tps=tm["mapped"]["mean_tps"], tau=tm["mapped"]["tau"], job=T["mapped"]["job_id"]),
                           native_p0=dict(mean_tps=tm["native"]["mean_tps"], tau=tm["native"]["tau"], job=T["native"]["job_id"]),
                           x_native_p0=tm["mapped"]["mean_tps"] / tm["native"]["mean_tps"],
                           x_native_3pass=c.read(PKG / "results/summary.json")["cells"]["original_chat"]["x_native"],
                           mapped_equal_native=eq(T["mapped"]["rows"], T["native"]["rows"])),
               modal=[])
    for r in runs:
        if r["cell"] != "original_chat":
            continue
        out["modal"].append(dict(run=r["run"], method=r["method"], timing_pass=r["timing_pass"], job_id=r["job_id"],
                                 mean_tps=r["m"]["mean_tps"], tau=r["m"]["tau"],
                                 tau_minus_turing=r["m"]["tau"] - tm[r["method"]]["tau"],
                                 tps_over_turing=r["m"]["mean_tps"] / tm[r["method"]]["mean_tps"],
                                 outputs_identical_to_turing=eq(r["j"]["rows"], T[r["method"]]["rows"]),
                                 output_tokens=r["m"]["output_tokens"], turing_output_tokens=tm[r["method"]]["output_tokens"]))
    by_job = collections.defaultdict(dict)
    for r in runs:
        if r["cell"] == "original_chat":
            by_job[r["job_id"]][r["method"]] = r
    out["modal_x_native_p0"] = {}
    for job, d in by_job.items():
        if {"mapped", "native"} <= set(d):
            out["modal_x_native_p0"][f"same container {job}"] = d["mapped"]["m"]["mean_tps"] / d["native"]["m"]["mean_tps"]
            out["modal_mapped_equal_native_same_container"] = eq(d["mapped"]["j"]["rows"], d["native"]["j"]["rows"])
    singles = {r["method"]: r for r in runs if r["cell"] == "original_chat" and len(by_job[r["job_id"]]) == 1}
    if {"mapped", "native"} <= set(singles):
        out["modal_x_native_p0"]["separate containers"] = singles["mapped"]["m"]["mean_tps"] / singles["native"]["m"]["mean_tps"]
    return out


def codealpaca_parity(runs):
    T = {k: json.loads(p.read_text()) for k, p in TURING_CODEALPACA.items()}
    out = dict(turing_native_tau=agg.metrics(T["native"]["rows"])["tau"],
               turing_e2b_refit_mapped_tau=agg.metrics(T["mapped_e2b_refit"]["rows"])["tau"], modal=[])
    for r in runs:
        if r["cell"] == "original_codealpaca_matched":
            d = dict(method=r["method"], timing_pass=r["timing_pass"], tau=r["m"]["tau"], job_id=r["job_id"])
            if r["method"] == "native":
                d.update(tau_minus_turing=r["m"]["tau"] - out["turing_native_tau"],
                         outputs_identical_to_turing=eq(r["j"]["rows"], T["native"]["rows"]))
            out["modal"].append(d)
    return out


def main():
    runs = load_runs()
    cells = collections.defaultdict(list)
    for r in runs:
        cells[r["cell"]].append(r)
    summary = dict(results_dir=str(RES), export_sha256=EXPORT_SHA, n_runs=len(runs),
                   parity_original_chat=parity(runs) if "original_chat" in cells else None,
                   parity_codealpaca=codealpaca_parity(runs) if "original_codealpaca_matched" in cells else None,
                   cells={cell: summarize_cell(rs) for cell, rs in cells.items() if cell != "original_chat"})
    paper = c.read(PKG / "data/paper_reference.json")
    for cell, s in summary["cells"].items():
        cohort = cell.split("_")[1]
        refs = [x for x in paper["t2_cells"] if x["cohort"] == cohort and (x["harness"] == "canonical" or cohort == "codealpaca")]
        if refs and s["mapped_mean_tps"]:
            s["paper_reference"] = refs[0]
            s["secondary_mapped_over_paper_native"] = s["mapped_mean_tps"] / refs[0]["native_tps"]
    out = RES / "summary_modal.json"
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "cells"}, indent=1))
    print("| cohort | x native | tau mapped / native | outputs identical to native (p0) | mean same-container ratio | passes |")
    for cell, s in summary["cells"].items():
        f = lambda v, d=3: "-" if v is None else f"{v:.{d}f}"
        print(f"| {cell} | {f(s['x_native'])} | {f(s['tau_mapped'], 2)} / {f(s['tau_native'], 2)} | "
              f"{s['outputs_equal_native_pass0']}/128 | {f(s['mean_of_same_container_ratios'])} | {s['passes']} |")
    print("wrote", out)


if __name__ == "__main__":
    main()
