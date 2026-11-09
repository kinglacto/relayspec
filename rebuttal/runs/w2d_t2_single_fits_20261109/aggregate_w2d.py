#!/usr/bin/env python3
"""W2D Spec-Bench metrics (CPU, local): E3b's aggregate.py Spec-Bench functions (specbench_collect / specbench_summarize,
the paper's Table 5 aggregation), imported unchanged.

  aggregate_w2d.py <node copy> [--out DIR] [--map arm=checkpoint_sha ...]
      (needs <copy>/evaluations/*/part0.json) -> results/summary.json, results/comparison.md
  --map/--out are for testing the aggregation on other packages' outputs only (never used for reported numbers).
A pass counts only with all 4 shards; with fewer than 3 complete passes per arm the result is labelled preliminary.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_w2d as c  # noqa: E402

sys.path.insert(0, str(c.E3B))
import aggregate as e3b_agg  # noqa: E402  (E3b's aggregate.py; import has no side effects)

CATS = e3b_agg.CATS


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("copy")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--map", nargs="*", default=[])
    a = ap.parse_args()
    out_dir = Path(a.out)
    src = Path(a.copy) / "evaluations"
    files = sorted(src.glob("*/part0.json"))
    ck = {}
    for f in (HERE / "validation").glob("eval_*_release.json"):
        r = c.read(f)
        if r["arm"] != "native":
            ck.setdefault(r["arm"], set()).add(r["checkpoint_sha"])
    for m in a.map:
        arm, s = m.split("=")
        ck[arm] = {s}
    if any(len(v) != 1 for v in ck.values()):
        raise SystemExit(f"ambiguous checkpoints {ck}")
    by_sha = {next(iter(v)): arm for arm, v in ck.items()}

    def arm_of(k):
        if k["case"].get("pair") != c.PAIR:
            return None
        if k["method"] == "mapped":
            return by_sha.get(k["checkpoint_sha"])
        return k["method"] if k["method"] == "native" else None

    cohort = {r["id"]: r for r in c.read(c.ROOT / "experiments/specbench_t1_20260925/data/specbench_t1_cohort.json")}
    raw, runs, pads = e3b_agg.specbench_collect(files, arm_of, c.SPECBENCH_SHARDS)
    arms = [dict(arm=a, passes=[0, 1, 2]) for a in ("native", "math", "chat")]
    sb = e3b_agg.specbench_summarize(runs, pads, arms, cohort)
    e3b = c.read(c.E3B / "results/summary.json")["specbench"]["arms"]
    e3b_native_overall = e3b["native"]["scopes"]["overall"]["mean_tps"]
    summary = {"specbench": sb, "jobs": {f"{a}/p{r}": {s: v["job_id"] for s, v in d.items()} for (a, r), d in raw.items()},
               "checkpoint_sha256": {a: s for s, a in by_sha.items()},
               "final": all(len(sb["arms"].get(a, {}).get("passes_complete", [])) == 3 for a in ("native", "math", "chat")),
               "e3b_reference": {"mixed_x_native": {s: e3b["mapped"]["scopes"][s]["x_native"] for s in ["overall"] + e3b_agg.GROUPS},
                                 "native_mean_tps_node09": {s: e3b["native"]["scopes"][s]["mean_tps"] for s in ["overall"] + e3b_agg.GROUPS},
                                 "ar_mean_tps_node09": {s: e3b["ar"]["scopes"][s]["mean_tps"] for s in ["overall"] + e3b_agg.GROUPS}}}
    c.write(out_dir / "summary.json", summary)
    lines = [f"# W2D Spec-Bench, T2 (Qwen3-4B <- Qwen3-8B DFlash), node08 — {'FINAL (3 passes)' if summary['final'] else 'PRELIMINARY (passes listed)'}", "",
             "| Arm | passes | TPS | tau | x native (node08) | x native vs E3b node09 native (drift check) | x AR (E3b node09 AR) |", "|---|---|---:|---:|---:|---:|---:|"]
    for a in ("native", "math", "chat"):
        s = sb["arms"].get(a)
        if not s or not s["passes_complete"]:
            lines.append(f"| {a} | none | | | | | |")
            continue
        o = s["scopes"]["overall"]
        lines.append(f"| {a} | {s['passes_complete']} | {o['mean_tps']:.2f} (SD {o['mean_tps_sd_passes']:.2f}) | {o['tau']:.3f} | "
                     f"{e3b_agg.fmt(o['x_native'])} | {o['mean_tps'] / e3b_native_overall:.3f} | "
                     f"{o['mean_tps'] / summary['e3b_reference']['ar_mean_tps_node09']['overall']:.2f} |")
    lines.append(f"| E3b mixed (node09, 3 passes) | | | | {summary['e3b_reference']['mixed_x_native']['overall']:.3f} | | |")
    lines += ["", "Per category, x native (node08 native, same passes):", "",
              "| Category | math fit | chat fit | E3b mixed | native TPS node08 |", "|---|---:|---:|---:|---:|"]
    for g, name in [("overall", "Overall")] + CATS:
        m = sb["arms"].get("math", {}).get("scopes", {}).get(g, {}).get("x_native")
        ch = sb["arms"].get("chat", {}).get("scopes", {}).get(g, {}).get("x_native")
        nt = sb["arms"].get("native", {}).get("scopes", {}).get(g, {}).get("mean_tps")
        lines.append(f"| {name} | {e3b_agg.fmt(m)} | {e3b_agg.fmt(ch)} | {summary['e3b_reference']['mixed_x_native'][g]:.3f} | {e3b_agg.fmt(nt, 2)} |")
    eq = sb.get("output_equality_pass0", {})
    lines += ["", f"Greedy output equality vs native (pass 0, overall): " +
              ", ".join(f"{a}: {v['overall']['exact']}/{v['overall']['n']}" for a, v in eq.items() if v)]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
