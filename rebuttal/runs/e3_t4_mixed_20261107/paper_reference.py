#!/usr/bin/env python3
"""E3: freeze the paper's T4 (Llama3.1-8B <- Qwen3-4B) single-domain-fit cells that E3 is compared against
(CPU, local; launches nothing) -> data/paper_reference.json.

Sources (read-only): ICLR_v2/audit/expansion_data.json (the data behind generated/samedomain_rows.tex and
generated/crossdomain_rows.tex, written by ICLR_v2/build_expansion.py) and ICLR_v2/audit/sources/p1_summary.json.
Every x-native value is cross-checked against the 3-decimal value printed in the generated LaTeX rows (Tables 3, 4).
"""

from __future__ import annotations

import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

ICLR = e3.ROOT / "ICLR_v2"
DATA = ICLR / "audit/expansion_data.json"
P1 = ICLR / "audit/sources/p1_summary.json"
SAME = ICLR / "generated/samedomain_rows.tex"
CROSS = ICLR / "generated/crossdomain_rows.tex"


def t4_row(path: Path) -> list[tuple[float, float]]:
    """(x-native, tau) pairs of the T4 row in the Temperature = 0 block."""
    text = path.read_text().split("Temperature = 1")[0]
    line = next(l for l in text.splitlines() if l.startswith("Llama3.1-8B"))
    nums = [float(x) for x in re.findall(r"(?<![\w.])(\d+\.\d+)", line.split("&", 1)[1])]
    return list(zip(nums[0::2], nums[1::2]))


def main() -> None:
    d = e3.read(DATA)
    p1 = e3.read(P1)["T4"]
    t1 = {r["task"]: r for r in d["table1"] if r.get("kind") == "cross" and r.get("pair") == "T4"}
    chat, ca = d["domain"]["T4/chat"], d["domain"]["T4/codealpaca"]
    numina_ca_tau = st.mean(x["acceptance"] for x in p1["codealpaca"]["numina_fits"])
    lcb_codefit_tau = st.mean(x["acceptance"] for x in p1["lcb_indomain"]["fits"])
    cells = [
        # cohort key, harness, paper table/column, fit family, x-native, sd, tau, mapped tps, native tps, native source
        dict(cell="canonical_math", table="Table 3 (other dataset: NuminaMath -> MATH)", fit="NuminaMath (3 fits)",
             x_native=t1["math"]["ratio"], sd=t1["math"]["ratio_sd"], tau=t1["math"]["mapped_tau"],
             mapped_tps=t1["math"]["mapped_tps"], native_tps=t1["math"]["ref_tps"], native_tau=t1["math"]["ref_tau"]),
        dict(cell="canonical_gsm", table="Table 3 (other dataset: NuminaMath -> GSM8K)", fit="NuminaMath (3 fits)",
             x_native=t1["gsm"]["ratio"], sd=t1["gsm"]["ratio_sd"], tau=t1["gsm"]["mapped_tau"],
             mapped_tps=t1["gsm"]["mapped_tps"], native_tps=t1["gsm"]["ref_tps"], native_tau=t1["gsm"]["ref_tau"]),
        dict(cell="canonical_code", table="Table 4 (NuminaMath -> LiveCodeBench)", fit="NuminaMath (3 fits)",
             x_native=t1["code"]["ratio"], sd=t1["code"]["ratio_sd"], tau=t1["code"]["mapped_tau"],
             mapped_tps=t1["code"]["mapped_tps"], native_tps=t1["code"]["ref_tps"], native_tau=t1["code"]["ref_tau"]),
        dict(cell="canonical_code", table="Table 3 (other dataset: CodeAlpaca -> LiveCodeBench)", fit="CodeAlpaca (3 fits)",
             x_native=p1["lcb_indomain"]["ratio"], sd=p1["lcb_indomain"]["ratio_sd"], tau=lcb_codefit_tau,
             mapped_tps=st.mean(x["request_tps"] for x in p1["lcb_indomain"]["fits"]), native_tps=p1["lcb_indomain"]["native_tps"]),
        dict(cell="canonical_chat", table="Table 4 (NuminaMath -> Chat)", fit="NuminaMath (3 fits)",
             x_native=t1["chat"]["ratio"], sd=t1["chat"]["ratio_sd"], tau=t1["chat"]["mapped_tau"],
             mapped_tps=t1["chat"]["mapped_tps"], native_tps=t1["chat"]["ref_tps"], native_tau=t1["chat"]["ref_tau"]),
        dict(cell="matched_chat", table="Table 3 (same dataset: Chat -> Chat)", fit="Chat (3 fits)",
             x_native=chat["fit_ratio"], sd=chat["fit_sd"], tau=chat["fit_tau"], mapped_tps=chat["fit_tps"],
             native_tps=chat["native_tps"], native_tau=chat["native_tau"], native_source=chat["native_source"]),
        dict(cell="matched_codealpaca", table="Table 3 (same dataset: CodeAlpaca -> CodeAlpaca)", fit="CodeAlpaca (3 fits)",
             x_native=ca["fit_ratio"], sd=ca["fit_sd"], tau=ca["fit_tau"], mapped_tps=ca["fit_tps"],
             native_tps=ca["native_tps"], native_tau=ca["native_tau"], native_source=ca["native_source"]),
        dict(cell="matched_codealpaca", table="Table 4 (NuminaMath -> CodeAlpaca)", fit="NuminaMath (3 fits)",
             x_native=p1["codealpaca"]["numina_ratio"], sd=p1["codealpaca"]["numina_sd"], tau=numina_ca_tau,
             mapped_tps=st.mean(x["request_tps"] for x in p1["codealpaca"]["numina_fits"]),
             native_tps=p1["codealpaca"]["native_tps"], native_tau=p1["codealpaca"]["native_acceptance"],
             native_source="three fresh passes (P1)"),
    ]
    same, cross = t4_row(SAME), t4_row(CROSS)
    printed = {("Table 3 (same dataset: Chat -> Chat)"): same[0], "Table 3 (same dataset: CodeAlpaca -> CodeAlpaca)": same[1],
               "Table 3 (other dataset: NuminaMath -> MATH)": same[2], "Table 3 (other dataset: NuminaMath -> GSM8K)": same[3],
               "Table 3 (other dataset: CodeAlpaca -> LiveCodeBench)": same[4], "Table 4 (NuminaMath -> LiveCodeBench)": cross[0],
               "Table 4 (NuminaMath -> Chat)": cross[1], "Table 4 (NuminaMath -> CodeAlpaca)": cross[2]}
    for c in cells:
        x, tau = printed[c["table"]]
        if f"{c['x_native']:.3f}" != f"{x:.3f}" or f"{c['tau']:.2f}" != f"{tau:.2f}":
            raise SystemExit(f"{c['table']}: data {c['x_native']:.3f}/{c['tau']:.2f} != printed {x:.3f}/{tau:.2f}")
        c["printed"] = {"x_native": x, "tau": tau}
    e3.write(HERE / "data/paper_reference.json", {
        "note": "Paper T4 cells at temperature 0 (x-native = mean mapped request TPS over fits / native mean request TPS; "
                "tau = pooled acceptance incl. bonus token). Cross-checked against the printed LaTeX rows.",
        "sources": {str(p.relative_to(e3.ROOT)): e3.sha(p) for p in (DATA, P1, SAME, CROSS)},
        "cells": cells})
    for c in cells:
        print(f"{c['cell']:<20} {c['table']:<52} {c['x_native']:.3f} tau {c['tau']:.2f}")


if __name__ == "__main__":
    main()
