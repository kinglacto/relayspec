"""Refresh the root report from completed small-scaling artifacts on Turing."""
import argparse
import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "small_scaling.md"
HOST = (ROOT / "username").read_text().strip() + "@turing.iiit.ac.in"
BEGIN = "<!-- small-scaling-live-begin -->"
END = "<!-- small-scaling-live-end -->"

REMOTE = r'''
import json
from pathlib import Path

SIZES = (16, 128, 512, 1024, 2048)
TASKS = ("math", "gsm", "code", "chat")
ROOT = "yashas.kotre/spec_decode/experiments/dflash_small_scaling_20260916"

def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None

def metrics(rows, lengths):
    return {
        "tps": sum(len(row["output_ids"]) / row["seconds"] for row in rows) / len(rows),
        "accepted": sum(sum(row[key]) for row, key in lengths) / sum(len(row[key]) for row, key in lengths),
        "mean_tokens": sum(len(row["output_ids"]) for row in rows) / len(rows),
    }

out = []
for domain, node in (("math", "node08"), ("kicad", "node09"), ("nanocoder", "node09")):
    base = Path(f"/scratch/{node}/{ROOT}")
    for size in SIZES:
        fit = read(base / f"p1/modules/{domain}_n{size}_a32/maps_full/summary.json")
        pieces = [read(base / f"p1/measurements/{domain}_bfloat16_full_small_n{size}_part{i}.json") for i in (0, 1)]
        method = f"small_n{size}"
        rows = sum((piece.get("methods", {}).get(method, []) for piece in pieces if piece), [])
        complete = all(piece and piece.get("complete") and len(piece.get("methods", {}).get(method, [])) == 64 for piece in pieces)
        result = dict(phase="Phase 1", domain=domain, size=size, fit_seconds=fit.get("training_seconds") if fit else None,
                      evaluated=len(rows), complete=complete)
        if complete and len(rows) == 128 and len({row["group_id"] for row in rows}) == 128:
            result.update(metrics(rows, [(row, "acceptance_lengths") for row in rows]))
        out.append(result)

base = Path(f"/scratch/node08/{ROOT}")
for size in SIZES:
    fit = read(base / f"p2/runs/T1_small_mse25_n{size}_e3/summary.json")
    for task in TASKS:
        item = read(base / f"p2/measurements/T1_small_mse25_n{size}_e3_{task}_part0.json")
        rows = item.get("rows", []) if item else []
        complete = bool(item and item.get("complete") and len(rows) == 128 and len({row["id"] for row in rows}) == 128)
        result = dict(phase="Phase 2", domain=task, size=size, fit_seconds=fit.get("training_seconds") if fit else None,
                      evaluated=len(rows), complete=complete)
        if complete:
            result.update(metrics(rows, [(row, "emitted_lengths") for row in rows]))
        out.append(result)
print(json.dumps(out))
'''

# Existing matched native-DFlash controls, in mean per-request TPS.  These are
# reconstructed from the preserved 4,096-example AUF32 reports and are the
# controls reused by the small-scaling benchmark.
P1_NATIVE_TPS = {
    "math": 127.129861,
    "kicad": 163.340163,
    "nanocoder": 150.205162,
}


def collect():
    result = subprocess.run(["ssh", HOST, "python3", "-"], input=REMOTE, text=True,
                            capture_output=True, check=True, timeout=90)
    return json.loads(result.stdout)


def render(rows):
    complete = sum(bool(row["complete"]) for row in rows)
    lines = [BEGIN, "", f"### Live results ({complete}/{len(rows)} complete evaluation cohorts)", "",
             "A result is shown only after its full 128-prompt cohort completes. Fit time excludes feature collection and evaluation. TPS is the arithmetic mean of each request's generated tokens divided by its decode seconds. Mean accepted length pools all verifier steps, including the bonus token. Phase1 gain uses its preserved matched native-DFlash control: 127.13 TPS for GSM8K, 163.34 for KiCad and 150.21 for NanoCoder. These are Transformers single-request measurements; the same existing native/AR controls are reused.", ""]
    for phase, title in (("Phase 1", "LoRA target adapters, AUF"), ("Phase 2", "T1 cross-size transfer, MSE")):
        headers = "| Domain/task | Examples | Fit time (s) | Evaluated | TPS | Gain vs native | Mean accepted length | Mean output tokens |" if phase == "Phase 1" else "| Domain/task | Examples | Fit time (s) | Evaluated | TPS | Mean accepted length | Mean output tokens |"
        divider = "|---|---:|---:|---:|---:|---:|---:|---:|" if phase == "Phase 1" else "|---|---:|---:|---:|---:|---:|---:|"
        lines.extend([f"**{title}**", "", headers, divider])
        for row in (r for r in rows if r["phase"] == phase):
            fit = f'{row["fit_seconds"]:.1f}' if row["fit_seconds"] is not None else "—"
            fields = [f'{row[key]:.2f}' for key in ("tps", "accepted", "mean_tokens")] if row["complete"] else ["—", "—", "—"]
            if phase == "Phase 1":
                gain = f'{100 * (row["tps"] / P1_NATIVE_TPS[row["domain"]] - 1):+.2f}%' if row["complete"] else "—"
                lines.append(f'| {row["domain"]} | {row["size"]:,} | {fit} | {row["evaluated"]}/128 | {fields[0]} | {gain} | {fields[1]} | {fields[2]} |')
            else:
                lines.append(f'| {row["domain"]} | {row["size"]:,} | {fit} | {row["evaluated"]}/128 | ' + " | ".join(fields) + " |")
        lines.append("")
    lines.extend(["Pending rows remain blank until complete; the raw per-request measurements and fit summaries are retained in the experiment directory on Turing.", END])
    return "\n".join(lines)


def update():
    rows = collect()
    assert len(rows) == 35
    old = REPORT.read_text()
    section = render(rows)
    if BEGIN in old:
        start = old.index(BEGIN)
        stop = old.index(END, start) + len(END)
        new = old[:start] + section + old[stop:]
    else:
        new = old.rstrip() + "\n\n" + section + "\n"
    if new != old:
        temporary = REPORT.with_suffix(".md.tmp")
        temporary.write_text(new)
        temporary.replace(REPORT)
    return sum(row["complete"] for row in rows)


parser = argparse.ArgumentParser()
parser.add_argument("--watch", action="store_true")
parser.add_argument("--interval", type=int, default=90)
args = parser.parse_args()
while True:
    try:
        count = update()
        print(f"completed cohorts: {count}/35", flush=True)
        if not args.watch or count == 35:
            break
    except Exception as exc:
        print(f"refresh failed: {exc}", flush=True)
        if not args.watch:
            raise
    time.sleep(args.interval)
