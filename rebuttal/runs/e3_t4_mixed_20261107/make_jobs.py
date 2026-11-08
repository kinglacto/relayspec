#!/usr/bin/env python3
"""E3: render every Slurm script, the evaluation plan, lane schedules, budget and per-stage submit scripts.
Launches nothing (CPU, local).

Resources copy the paper's jobs for the same code paths:
  collection/capture GPU jobs   1 GPU, 16 CPUs, 128G  (dflash_matched_domain_t2_t4_20260923/jobs/*.sbatch)
  fit                           2 GPUs, 16 CPUs, 128G (dflash_matched_domain_t2_t4_20260923/fit_eval_jobs/*_fit.sbatch)
  matched-harness evaluation    1 GPU, 16 CPUs, 128G  (same fit_eval_jobs; E2a amendment A1)
  canonical evaluator           1 GPU, 8 CPUs, 64G    (p1_code_pairing_20260925, E2a)
  CPU-only (audits, alignment)  2 CPUs, no --gres line; --mem <= 15G so Slurm keeps 2 CPUs (u22 MaxMemPerCPU=8000M;
                                more than 2 CPUs on a CPU-only job gets a GPU attached). Alignment shards 8G as the
                                paper's expansion T4 cache builds (jobs 36119-36126: cpu=2, mem=8G).
Concurrency: <= 4 GPUs in every stage (generation/capture 3, fit 2, evaluation lanes <= 4). node08 has 64 CPUs, so
at most three 16-CPU jobs (Slurm allocates 18) run at once; the scheduler simply holds a fourth.

  python3 make_jobs.py [--node node08] [--lanes 4]
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3 as e3  # noqa: E402

PKG = e3.REL
BUNDLE = "/home/yashas.kotre/spec_decode/rebuttal/code_bundle.tar"
LOGS = "/home/yashas.kotre/spec_decode/rebuttal/logs/e3"  # fixed (common_e3.LOGS may be overridden by tests)
NODE_ROOT = "/tmp/yashas.kotre/spec_decode"
PY = "/home/yashas.kotre/.venv/bin/python"  # relocated from opsd/.venv on 2026-10-06 (ENVIRONMENT.md)
MANIFEST = f"{PKG}/manifests/{e3.PAIR}_mixed_20261107.json"
SHARDS = 8

RES = {
    "gpu16": "#SBATCH --gres=gpu:1\n#SBATCH --cpus-per-task=16\n#SBATCH --mem=128G\n",
    "gpu8": "#SBATCH --gres=gpu:1\n#SBATCH --cpus-per-task=8\n#SBATCH --mem=64G\n",
    "fit": "#SBATCH --gres=gpu:2\n#SBATCH --cpus-per-task=16\n#SBATCH --mem=128G\n",
    "cpu": "#SBATCH --cpus-per-task=2\n#SBATCH --mem=15G\n",
    "cpu_align": "#SBATCH --cpus-per-task=2\n#SBATCH --mem=8G\n",
}
GPUS = {"gpu16": 1, "gpu8": 1, "fit": 2, "cpu": 0, "cpu_align": 0}
ENV = "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1\n"
ENV_ALIGN = ("export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false "
             "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1\n")

# Expected minutes per job (README "Budget"; from the paper's recorded wall times, see data/budget.json) and limits.
GEN_MIN = {"math": 125, "codealpaca": 50, "chat": 80}       # 1.26 / 0.47 / 0.77 s per rollout x 5,478 + load/hash
CAPTURE_MIN = {"math": 40, "codealpaca": 15, "chat": 22}     # 0.324 / 0.113 / 0.168 s per record + load/hash
ALIGN_SHARD_MIN = {"math": 60, "codealpaca": 4, "chat": 10}   # CPU only, 2 workers per shard, 8 shards
EVAL_MIN = {("canonical", "math", "mapped"): 14, ("canonical", "math", "native"): 13,
            ("canonical", "gsm", "mapped"): 8, ("canonical", "gsm", "native"): 7,
            ("canonical", "code", "mapped"): 14, ("canonical", "code", "native"): 10,
            ("canonical", "chat", "mapped"): 22, ("canonical", "chat", "native"): 13,
            ("matched", "chat", "mapped"): 22, ("matched", "chat", "native"): 13,
            ("matched", "codealpaca", "mapped"): 13, ("matched", "codealpaca", "native"): 8}
EVAL_PF_MIN, EVAL_PF_LIMIT = 4, 30
PASSES = (0, 1, 2)  # mapped: three timing passes (new checkpoint convention); native: three fresh passes


NODE = "node08"  # set from --node in main()


def script(name: str, res: str, minutes: int, body: str, align: bool = False) -> str:
    return (f"#!/bin/bash\n#SBATCH --job-name=e3-{name}\n#SBATCH --account=priyesh.shukla\n#SBATCH --partition=u22\n"
            f"#SBATCH --qos=high\n#SBATCH --nodelist={NODE}\n{RES[res]}#SBATCH --time={minutes}\n"
            f"#SBATCH --output={LOGS}/%x-%j.out\n#SBATCH --error={LOGS}/%x-%j.err\n"
            f"set -euo pipefail\ncd {NODE_ROOT}\nmkdir -p {LOGS}\n"
            f"flock {NODE_ROOT}/.rebuttal-extract.lock tar -xf {BUNDLE} -C {NODE_ROOT}\n"
            f"test -f {NODE_ROOT}/model_staging/rebuttal_stage_receipt.json\n"
            + (ENV_ALIGN if align else ENV) + body)


def py(args: list[str], minutes: int | None) -> str:
    cmd = shlex.join([PY, *args])
    return f"exec timeout --signal=TERM {minutes * 60 - 60} {cmd}\n" if minutes else f"exec {cmd}\n"


def eval_cells() -> list[dict]:
    cells = []
    for task in ("math", "gsm", "code", "chat"):
        for method in ("mapped", "native"):
            cells.append(dict(harness="canonical", cohort=task, method=method,
                              eval_file=f"experiments/dflash_phase2_20260913/data/workloads/llama/{task}_confirmation.json"))
    for domain in ("codealpaca", "chat"):
        for method in ("mapped", "native"):
            cells.append(dict(harness="matched", cohort=domain, method=method,
                              eval_file=f"experiments/dflash_matched_domain_20260922/data/frozen/{domain}_confirmation.json"))
    for c in cells:
        c["tag"] = f"{c['harness']}_{c['cohort']}_{c['method']}"
        c["passes"] = list(PASSES)
        c["est_min"] = EVAL_MIN[(c["harness"], c["cohort"], c["method"])]
    return cells


def eval_args(c: dict, timing_pass: int, preflight: bool) -> list[str]:
    if c["harness"] == "canonical":
        a = [f"{PKG}/e3_eval.py", "--pair", e3.PAIR, "--task", c["cohort"], "--method", c["method"],
             "--temperature", "0", "--timing-pass", str(timing_pass)]
        a += ["--checkpoint", e3.EXPORT_REL] if c["method"] == "mapped" else []
    else:
        a = [f"{PKG}/e3_eval_matched.py", "--pair", e3.PAIR, "--domain", c["cohort"], "--method", c["method"],
             "--timing-pass", str(timing_pass)]
    return a + (["--preflight"] if preflight else [])


def jobs() -> dict[str, dict]:
    """tag -> {res, minutes, est, body, stage, deps: [(type, tag)]}"""
    J = {}

    def add(tag, stage, res, minutes, est, body, deps=(), align=False):
        J[tag] = dict(stage=stage, res=res, minutes=minutes, est=est, deps=list(deps),
                      text=script(tag.replace("_", "-"), res, minutes, body, align))

    add("a0_node_check", "a1_preflight", "cpu", 30, 5, py([f"{PKG}/e3_node_check.py"], None))
    for d in e3.DOMAINS:
        add(f"a1_{d}_generate_pf", "a1_preflight", "gpu16", 30, 6,
            py([f"{PKG}/e3_collect.py", "--domain", d, "--stage", "generate", "--preflight"], 30),
            [("afterok", "a0_node_check")])
        add(f"a1_{d}_capture_pf", "a1_preflight", "gpu16", 30, 4,
            py([f"{PKG}/e3_collect.py", "--domain", d, "--stage", "capture", "--preflight"], 30),
            [("afterok", f"a1_{d}_generate_pf")])
    add("a1_audit_collection_pf", "a1_preflight", "cpu", 30, 3, py([f"{PKG}/audit_collection_preflight.py"], None),
        [("afterok", f"a1_{d}_capture_pf") for d in e3.DOMAINS])
    for d in e3.DOMAINS:
        add(f"a2_{d}_generate_w1", "a2_generate", "gpu16", 240, GEN_MIN[d],
            py([f"{PKG}/e3_collect.py", "--domain", d, "--stage", "generate"], 240))
        add(f"a2_{d}_generate_w2", "a2_generate", "gpu16", 240, 3,  # resumable second wave (T2/T4 package pattern)
            py([f"{PKG}/e3_collect.py", "--domain", d, "--stage", "generate"], 240), [("afterany", f"a2_{d}_generate_w1")])
        add(f"a3_{d}_align_pf", "a3_align_preflight", "cpu_align", 30, 2,
            py([f"{PKG}/e3_align.py", "--domain", d, "--stage", "preflight", "--workers", "2"], None),
            [("afterok", f"a2_{d}_generate_w2")], align=True)
        add(f"a3_{d}_align_pf_audit", "a3_align_preflight", "cpu", 20, 2,
            py([f"{PKG}/audit_alignment.py", "--domain", d, "--stage", "preflight"], None), [("afterok", f"a3_{d}_align_pf")])
        for k in range(SHARDS):
            add(f"a4_{d}_align_s{k}", "a4_align_full", "cpu_align", 240, ALIGN_SHARD_MIN[d],
                py([f"{PKG}/e3_align.py", "--domain", d, "--stage", "full", "--workers", "2",
                    "--shard-index", str(k), "--shard-count", str(SHARDS)], None), align=True)
        add(f"a4_{d}_align_audit", "a4_align_full", "cpu", 60, 15,
            py([f"{PKG}/audit_alignment.py", "--domain", d, "--stage", "full"], None),
            [("afterok", f"a4_{d}_align_s{k}") for k in range(SHARDS)])
        add(f"a5_{d}_capture", "a5_capture", "gpu16", 240, CAPTURE_MIN[d],
            py([f"{PKG}/e3_collect.py", "--domain", d, "--stage", "capture"], 240))
    add("a5_audit_collection", "a5_capture", "cpu", 180, 60, py([f"{PKG}/audit_collection_full.py"], None),
        [("afterok", f"a5_{d}_capture") for d in e3.DOMAINS])
    for pre, stage, minutes, est in ((True, "b1_fit_preflight", 30, 4), (False, "b2_fit", 120, 15)):
        body = (f"{PY} {PKG}/build_manifest.py\n"
                f"exec {PY} -m torch.distributed.run --standalone --nproc_per_node=2 {PKG}/e3_fit.py "
                f"--manifest {MANIFEST}{' --preflight' if pre else ''}\n")
        tag = "b1_fit_pf" if pre else "b2_fit"
        add(tag, stage, "fit", minutes, est, body)
        add(f"{tag}_audit", stage, "cpu", 30, 3,
            py([f"{PKG}/audit_fit.py", "--stage", "preflight" if pre else "full"], None), [("afterok", tag)])
    for c in eval_cells():
        res = "gpu8" if c["harness"] == "canonical" else "gpu16"
        add(f"c1_{c['tag']}_pf", "c1_eval_preflight", res, EVAL_PF_LIMIT, EVAL_PF_MIN, py(eval_args(c, 0, True), EVAL_PF_LIMIT))
        for r in c["passes"]:
            limit = max(45, 2 * c["est_min"])
            add(f"c2_{c['tag']}_p{r}", "c2_eval_full", res, limit, c["est_min"], py(eval_args(c, r, False), limit))
    return J


def lanes(items: list[tuple[str, int]], n: int) -> tuple[list[list[str]], list[int]]:
    out, load = [[] for _ in range(n)], [0] * n
    for tag, m in sorted(items, key=lambda x: (-x[1], x[0])):
        i = load.index(min(load))
        out[i].append(tag)
        load[i] += m
    return out, load


SUBMIT_HEAD = """#!/bin/bash
# {doc}
# Run on the Turing login node from this package directory (inside the extracted bundle on shared home or a copy of
# jobs/), ONLY after the stage flag in execution_policy.json is true in the bundle and the previous gate's release
# receipt is in validation/. Appends "<tag> <jobid>" to submitted_{stage}.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p {logs}
OUT=submitted_{stage}.txt; : >> "$OUT"
sub() {{ local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }}
prior() {{ {{ cat submitted_*.txt 2>/dev/null || true; }} | awk -v t="$1" '$1==t{{print $2}}' | tail -1; }}
"""


def submit_dag(stage: str, doc: str, tags: list[str], J: dict) -> str:
    """Within-stage dependencies are always applied. A dependency on a job of an EARLIER stage is applied only when
    CHAIN=1 and that job's ID is recorded in a submitted_*.txt file (otherwise the manual gate orders the stages)."""
    lines = [SUBMIT_HEAD.format(doc=doc, logs=LOGS, stage=stage)]
    var = {t: "J_" + t for t in tags}
    for t in tags:
        inner = [(kind, d) for kind, d in J[t]["deps"] if d in var]
        outer = [(kind, d) for kind, d in J[t]["deps"] if d not in var]
        spec = ",".join(f"{kind}:${{{var[d]}}}" for kind, d in inner)
        if outer:
            lines.append(f'X=""; if [ -n "${{CHAIN:-}}" ]; then ' + " ".join(
                f'i=$(prior {d}); [ -n "$i" ] && X="$X${{X:+,}}{kind}:$i";' for kind, d in outer) + " fi")
            spec = (spec + "${X:+,}$X") if spec else "$X"
        lines.append(f'D="{spec}"; {var[t]}=$(sub {t} ${{D:+--dependency=$D}})')
    return "\n".join(lines) + "\n"


def submit_lanes(stage: str, doc: str, schedule: list[list[str]]) -> str:
    lines = [SUBMIT_HEAD.format(doc=doc, logs=LOGS, stage=stage),
             "# Dependency lanes: at most one running job per lane. AFTER=<jobid> makes every lane wait (afterok)."]
    for i, lane in enumerate(schedule):
        lines.append(f'prev=""  # lane {i}')
        for j, tag in enumerate(lane):
            if j == 0:
                lines.append(f'if [ -n "${{AFTER:-}}" ]; then prev=$(sub {tag} --dependency=afterok:$AFTER); else prev=$(sub {tag}); fi')
            else:
                lines.append(f"prev=$(sub {tag} --dependency=afterany:$prev)")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", default="node08")
    ap.add_argument("--lanes", type=int, default=4)
    a = ap.parse_args()
    assert 1 <= a.lanes <= 4
    global NODE
    NODE = a.node
    J = jobs()
    out = HERE / "jobs"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.sbatch"):
        old.unlink()
    for tag, j in J.items():
        (out / f"{tag}.sbatch").write_text(j["text"])
    by_stage = {}
    for tag, j in J.items():
        by_stage.setdefault(j["stage"], []).append(tag)
    docs = {
        "a1_preflight": "A1: node check, bounded generation+capture (6 rollouts/domain), machine audit. Flag: collection_preflight_authorized",
        "a2_generate": "A2: full generation (5,478 rollouts/domain; wave 2 resumes). Flag: generation_authorized",
        "a3_align_preflight": "A3: 4-record alignment preflight + audit per domain. Flag: alignment_preflight_authorized. "
                              "CHAIN=1 chains each domain on its A2 wave-2 job (IDs from submitted_a2_generate.txt).",
        "a4_align_full": "A4: 8 CPU alignment shards per domain + full alignment/eligibility audit. Flag: alignment_authorized",
        "a5_capture": "A5: cached paired feature capture of the released final selections + full collection audit. Flag: capture_authorized",
        "b1_fit_preflight": "B1: manifest + 2-update fit preflight + audit. Flag: fit_preflight_authorized",
        "b2_fit": "B2: manifest + 6,144-update fit + audit. Flag: fit_authorized",
    }
    for stage, tags in by_stage.items():
        if stage.startswith("c"):
            continue
        text = submit_dag(stage, docs[stage], tags, J)
        p = HERE / f"submit_{stage}.sh"
        p.write_text(text)
        p.chmod(0o755)
    cells = eval_cells()
    pf = [(f"c1_{c['tag']}_pf", EVAL_PF_MIN) for c in cells]
    full = [(f"c2_{c['tag']}_p{r}", c["est_min"]) for c in cells for r in c["passes"]]
    pf_l, pf_load = lanes(pf, a.lanes)
    full_l, full_load = lanes(full, a.lanes)
    for stage, sched, doc in (("c1_eval_preflight", pf_l, "C1: 12 bounded 8-prompt evaluation preflights. Flag: evaluation_preflight_authorized"),
                              ("c2_eval_full", full_l, "C2: 36 full evaluation runs (mapped 3 passes, native 3 passes x 6 cells). Flag: evaluation_authorized")):
        p = HERE / f"submit_{stage}.sh"
        p.write_text(submit_lanes(stage, doc, sched))
        p.chmod(0o755)
    plan = [dict(c, commands={r: eval_args(c, r, False) for r in c["passes"]}, preflight=eval_args(c, 0, True)) for c in cells]
    e3.write(HERE / "plan.json", plan)
    gpu_h = {}
    cap_h = {}
    for tag, j in J.items():
        gpu_h[j["stage"]] = gpu_h.get(j["stage"], 0) + GPUS[j["res"]] * j["est"] / 60
        cap_h[j["stage"]] = cap_h.get(j["stage"], 0) + GPUS[j["res"]] * j["minutes"] / 60
    cpu_h = {s: sum(2 * j["est"] / 60 for j in J.values() if j["stage"] == s and GPUS[j["res"]] == 0) for s in by_stage}
    e3.write(HERE / "schedule.json", dict(
        node=a.node, lanes=a.lanes, eval_preflight=pf_l, eval_full=full_l, jobs=len(J),
        jobs_by_stage={s: len(t) for s, t in by_stage.items()},
        expected_gpu_hours_by_stage={s: round(v, 2) for s, v in gpu_h.items()},
        walltime_cap_gpu_hours_by_stage={s: round(v, 2) for s, v in cap_h.items()},
        expected_cpu_core_hours_by_stage={s: round(v, 2) for s, v in cpu_h.items() if v},
        expected_gpu_hours_total=round(sum(gpu_h.values()), 2), walltime_cap_gpu_hours_total=round(sum(cap_h.values()), 2),
        eval_wall_hours=dict(preflight=round(max(pf_load) / 60, 2), full=round(max(full_load) / 60, 2))))
    print(json.dumps({"jobs": len(J), "expected_gpu_hours": round(sum(gpu_h.values()), 2),
                      "cap_gpu_hours": round(sum(cap_h.values()), 2),
                      "by_stage": {s: round(v, 2) for s, v in gpu_h.items()}}, indent=1))


if __name__ == "__main__":
    main()
