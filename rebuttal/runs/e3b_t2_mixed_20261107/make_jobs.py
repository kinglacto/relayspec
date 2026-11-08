#!/usr/bin/env python3
"""E3b: render every Slurm script, the evaluation plan, lane schedules, the budget and per-stage submit scripts.
Launches nothing (CPU, local).

  python3 make_jobs.py --node {node08,node09} [--lanes N] [--after JOBID[:JOBID...]] [--tiers core,code,original] [--out DIR]

Node and GPU cap. Every job runs on ONE node (--node): stage C reads the fit export and stage B the features that stage A
wrote to that node's scratch, so all stages must use the same node. The lane cap N is the number of our GPUs this
package may hold at once: node08 <= 4, node09 <= 2 (enforced here; node09 physically has 4 GPUs but our share there is 2,
including other packages' jobs, so pass --after / AFTER= with their last job IDs). Within every stage each GPU job is
placed on a lane; a lane is a dependency chain (afterany on the previous job of the lane), so at most N of our GPUs run.
The two-GPU fit occupies two lanes (it waits for the last job of both). CPU-only audits occupy no lane. The first job of
every lane waits for AFTER (default --after; override at submit time: AFTER=<id[:id...]> AFTER_KIND=afterany|afterok).

Resources copy the paper's jobs for the same code paths (as E2b/E3):
  collection/capture   1 GPU, 16 CPUs, 128G (dflash_matched_domain_t2_t4_20260923/jobs/*.sbatch)
  fit                  2 GPUs, 16 CPUs, 128G (…/fit_eval_jobs/*_fit.sbatch; the fitter asserts WORLD_SIZE == 2)
  canonical evaluator  1 GPU, 8 CPUs, 64G   (p1_code_pairing_20260925, specbench_t1_20260925, E2a/E2b/E3)
  CPU-only             2 CPUs, 15G, no --gres (u22: more than 2 CPUs on a CPU-only job is billed a GPU)
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e3b as c  # noqa: E402

PKG = c.REL
NODE_ROOT = "/tmp/yashas.kotre/spec_decode"                       # node-local scratch root on node08 and node09
BUNDLE = "/home/yashas.kotre/spec_decode/rebuttal/e3b_code_bundle.tar"
LOGS = "/home/yashas.kotre/spec_decode/rebuttal/logs/e3b"
PY = "/home/yashas.kotre/.venv/bin/python"
MAX_LANES = {"node08": 4, "node09": 2}

RES = {"gpu16": "#SBATCH --gres=gpu:1\n#SBATCH --cpus-per-task=16\n#SBATCH --mem=128G\n",
       "gpu8": "#SBATCH --gres=gpu:1\n#SBATCH --cpus-per-task=8\n#SBATCH --mem=64G\n",
       "fit": "#SBATCH --gres=gpu:2\n#SBATCH --cpus-per-task=16\n#SBATCH --mem=128G\n",
       "cpu": "#SBATCH --cpus-per-task=2\n#SBATCH --mem=15G\n"}
GPUS = {"gpu16": 1, "gpu8": 1, "fit": 2, "cpu": 0}
ENV = "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1\n"

# Expected minutes per job (README 5; recorded wall times: sacct of the paper's T2 jobs and E2a/E2b/E3/T1 Spec-Bench jobs)
GEN_MIN = {"math": 75, "codealpaca": 25, "chat": 55}        # 0.78 / 0.232 / 0.54 s per T2 rollout x 5,478 + load
CAPTURE_MIN = {"math": 28, "codealpaca": 12, "chat": 21}    # T1 mixed math capture 25:01; T2 0.098 / 0.200 s per record
GEN_LIMIT = {"math": 180, "codealpaca": 60, "chat": 135}     # ~2.4x expected; wave 2 (limit 120) resumes a cut wave 1
CAPTURE_LIMIT = {"math": 75, "codealpaca": 30, "chat": 60}   # resumable per feature file
EVAL_MIN = {("specbench", "ar"): 60, ("specbench", "native"): 25, ("specbench", "mapped"): 27,
            ("fresh_math", "mapped"): 10, ("fresh_math", "native"): 9.5,
            ("fresh_gsm", "mapped"): 4.5, ("fresh_gsm", "native"): 4.5,
            ("fresh_chat", "mapped"): 27, ("fresh_chat", "native"): 25,
            ("fresh_code", "mapped"): 10, ("fresh_code", "native"): 9,
            ("fresh_codealpaca", "mapped"): 5.5, ("fresh_codealpaca", "native"): 5,
            ("original_math", "mapped"): 8.5, ("original_math", "native"): 8,
            ("original_gsm", "mapped"): 5, ("original_gsm", "native"): 5,
            ("original_code", "mapped"): 8.5, ("original_code", "native"): 7.5,
            ("original_chat", "mapped"): 19.5, ("original_chat", "native"): 16.5}
EVAL_PF_MIN, EVAL_PF_LIMIT = 1.5, 30
SHARD_LIMIT = {"ar": 55, "native": 30, "mapped": 30}          # per Spec-Bench shard (E3 / T1 package); job = 4 x + 10

NODE = "node09"


def header(name: str, res: str, minutes: int) -> str:
    return (f"#!/bin/bash\n#SBATCH --job-name=e3b-{name}\n#SBATCH --account=priyesh.shukla\n#SBATCH --partition=u22\n"
            f"#SBATCH --qos=high\n#SBATCH --nodelist={NODE}\n{RES[res]}#SBATCH --time={minutes}\n"
            f"#SBATCH --output={LOGS}/%x-%j.out\n#SBATCH --error={LOGS}/%x-%j.err\n"
            f"set -euo pipefail\ncd {NODE_ROOT}\nmkdir -p {LOGS}\n"
            f"flock {NODE_ROOT}/.rebuttal-extract.lock tar -xf {BUNDLE} -C {NODE_ROOT}\n"
            "# verify every pinned file under the extraction lock (other jobs re-extract concurrently); retry briefly\n"
            f'ok=""; for i in 1 2 3 4 5 6; do if flock {NODE_ROOT}/.rebuttal-extract.lock sha256sum --quiet -c {PKG}/required_files.sha256; '
            'then ok=1; break; fi; sleep 20; done; [ -n "$ok" ]\n'
            f"test -f {NODE_ROOT}/model_staging/rebuttal_stage_receipt.json\n"
            f'echo "E3B bundle $(sha256sum {BUNDLE} | cut -d" " -f1) node $(hostname) free $(df -BG --output=avail {NODE_ROOT} | tail -1)"\n'
            + ENV)


def py(args: list[str], minutes: int | None, exec_: bool = True) -> str:
    cmd = shlex.join([PY, *args])
    pre = "exec " if exec_ else ""
    return f"{pre}timeout --signal=TERM {int(minutes * 60 - 60)} {cmd}\n" if minutes else f"{pre}{cmd}\n"


def plan(tiers: list[str]) -> list[dict]:
    out = []
    for cell in c.CELLS:
        if cell["tier"] not in tiers:
            continue
        for method, passes in cell["arms"].items():
            out.append(dict(cell=cell["cell"], kind=cell["kind"], tier=cell["tier"], task=cell["task"], arm=method,
                            method=method, checkpoint=c.EXPORT_REL if method == "mapped" else None, passes=list(passes),
                            eval_files=cell["eval_files"], fresh_cohort=cell["fresh_cohort"],
                            est_min=EVAL_MIN[(cell["cell"], method)]))
    return out


def eval_args(p: dict, timing_pass: int, preflight: bool, shard: int | None) -> list[str]:
    a = [f"{PKG}/e3b_eval.py", "--cohort", p["cell"], *(["--shard", str(shard)] if shard is not None else []),
         "--pair", c.PAIR, "--task", p["task"], "--method", p["method"], "--temperature", "0", "--timing-pass", str(timing_pass)]
    a += ["--checkpoint", p["checkpoint"]] if p["checkpoint"] else []
    return a + (["--preflight"] if preflight else [])


def jobs(tiers: list[str]) -> dict[str, dict]:
    """tag -> {stage, res, minutes (limit), est, deps [(kind, tag)], text}; insertion order = scheduling order."""
    J = {}

    def add(tag, stage, res, minutes, est, body, deps=()):
        J[tag] = dict(stage=stage, res=res, minutes=int(minutes), est=est, deps=list(deps),
                      text=header(tag.replace("_", "-"), res, int(minutes)) + body)

    add("a0_node_check", "a1_preflight", "cpu", 30, 5, py([f"{PKG}/node_check.py"], None))
    for d in c.DOMAINS:
        add(f"a1_{d}_generate_pf", "a1_preflight", "gpu16", 30, 3,
            py([f"{PKG}/e3b_collect.py", "--domain", d, "--stage", "generate", "--preflight"], 30), [("afterok", "a0_node_check")])
    for d in c.DOMAINS:
        add(f"a1_{d}_capture_pf", "a1_preflight", "gpu16", 30, 2,
            py([f"{PKG}/e3b_collect.py", "--domain", d, "--stage", "capture", "--preflight"], 30), [("afterok", f"a1_{d}_generate_pf")])
    add("a1_audit_collection_pf", "a1_preflight", "cpu", 30, 3, py([f"{PKG}/audit_collection_preflight.py"], None),
        [("afterok", f"a1_{d}_capture_pf") for d in c.DOMAINS])
    for d in c.DOMAINS:
        add(f"a2_{d}_generate_w1", "a2_generate", "gpu16", GEN_LIMIT[d], GEN_MIN[d],
            py([f"{PKG}/e3b_collect.py", "--domain", d, "--stage", "generate"], GEN_LIMIT[d]))
    for d in c.DOMAINS:   # resumable second wave (paper T2/T4 package pattern): completes a wave cut by the wall limit
        add(f"a2_{d}_generate_w2", "a2_generate", "gpu16", 120, 2,
            py([f"{PKG}/e3b_collect.py", "--domain", d, "--stage", "generate"], 120), [("afterany", f"a2_{d}_generate_w1")])
    add("a2_audit_eligibility", "a2_generate", "cpu", 60, 5, py([f"{PKG}/audit_eligibility.py"], None),
        [("afterok", f"a2_{d}_generate_w2") for d in c.DOMAINS])
    for d in c.DOMAINS:
        add(f"a3_{d}_capture", "a3_capture", "gpu16", CAPTURE_LIMIT[d], CAPTURE_MIN[d],
            py([f"{PKG}/e3b_collect.py", "--domain", d, "--stage", "capture"], CAPTURE_LIMIT[d]))
    add("a3_audit_collection", "a3_capture", "cpu", 180, 30, py([f"{PKG}/audit_collection_full.py"], None),
        [("afterok", f"a3_{d}_capture") for d in c.DOMAINS])
    for pre, stage, tag, minutes, est in ((True, "b1_fit_preflight", "b1_fit_pf", 30, 1.5), (False, "b2_fit", "b2_fit", 120, 14)):
        body = (f"{PY} {PKG}/build_manifest.py\n"
                f"exec {PY} -m torch.distributed.run --standalone --nproc_per_node=2 {PKG}/e3b_fit.py "
                f"--manifest {c.MANIFEST_REL}{' --preflight' if pre else ''}\n")
        add(tag, stage, "fit", minutes, est, body)
        add(f"{tag}_audit", stage, "cpu", 30, 3, py([f"{PKG}/audit_fit.py", "--stage", "preflight" if pre else "full"], None),
            [("afterok", tag)])
    for p in plan(tiers):
        shard = c.SPECBENCH_PREFLIGHT_SHARD if p["kind"] == "specbench" else None
        add(f"c1_{p['cell']}_{p['arm']}_pf", "c1_eval_preflight", "gpu8", EVAL_PF_LIMIT, EVAL_PF_MIN,
            py(eval_args(p, 0, True, shard), EVAL_PF_LIMIT))
    for r in range(3):          # rounds by pass: every arm's pass r is scheduled before any pass r+1 (drift hits both sides)
        for p in sorted(plan(tiers), key=lambda x: -x["est_min"]):
            if r not in p["passes"]:
                continue
            if p["kind"] == "specbench":
                per = SHARD_LIMIT[p["method"]]
                body = "".join(py(eval_args(p, r, False, k), per, exec_=False) for k in range(len(p["eval_files"])))
                limit = 4 * per + 10
            else:
                body, limit = None, max(30, math.ceil(2.5 * p["est_min"]))
                body = py(eval_args(p, r, False, None), limit)
            add(f"c2_{p['cell']}_{p['arm']}_p{r}", "c2_eval_full", "gpu8", limit, p["est_min"], body)
    return J


def schedule_lanes(tags: list[str], J: dict, n: int) -> tuple[dict[str, list[str]], list[list[str]], list[float]]:
    """Greedy least-loaded lane assignment in scheduling order. Returns tag -> lane predecessors, lanes, loads."""
    lanes, load, preds = [[] for _ in range(n)], [0.0] * n, {}
    for tag in tags:
        g = GPUS[J[tag]["res"]]
        if g == 0:
            continue
        if g > n:
            raise SystemExit(f"{tag} needs {g} GPUs but the lane cap is {n}: render with --lanes >= {g}")
        chosen = sorted(range(n), key=lambda i: (load[i], i))[:g]
        preds[tag] = [lanes[i][-1] for i in chosen if lanes[i]]
        start = max(load[i] for i in chosen)
        for i in chosen:
            lanes[i].append(tag)
            load[i] = start + J[tag]["est"]
    return preds, lanes, load


SUBMIT_HEAD = """#!/bin/bash
# {doc}
# Run on the Turing login node from a directory holding this package's jobs/ and submit_*.sh, ONLY after the stage flag
# in execution_policy.json is true in the bundle copied to {bundle} and the previous gate's receipt is in validation/.
# Node {node}, lane cap {lanes} (our GPUs held at once by this stage). AFTER=<id[:id...]> makes the first job of every
# lane wait for those jobs (AFTER_KIND=afterany by default; pass the last job IDs of every other job of ours on {node}).
# Appends "<tag> <jobid>" to submitted_{stage}.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p {logs}
AFTER="${{AFTER:-{after}}}"; AFTER_KIND="${{AFTER_KIND:-afterany}}"
OUT=submitted_{stage}.txt; : >> "$OUT"
sub() {{ local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }}
dep() {{ local d="$1"; if [ -n "$2" ] && [ -n "$AFTER" ]; then d="$d${{d:+,}}$AFTER_KIND:$AFTER"; fi; echo "${{d:+--dependency=$d}}"; }}
"""


def submit(stage: str, doc: str, tags: list[str], J: dict, preds: dict, lanes: int, after: str) -> str:
    lines = [SUBMIT_HEAD.format(doc=doc, bundle=BUNDLE, node=NODE, lanes=lanes, after=after, logs=LOGS, stage=stage)]
    var = {t: "J_" + t for t in tags}
    for t in tags:
        parts = [f"{kind}:${{{var[d]}}}" for kind, d in J[t]["deps"] if d in var]
        parts += [f"afterany:${{{var[p]}}}" for p in preds.get(t, [])]
        first = GPUS[J[t]["res"]] > 0 and not preds.get(t)
        lines.append(f'{var[t]}=$(sub {t} $(dep "{",".join(parts)}" "{1 if first else ""}"))')
    return "\n".join(lines) + "\n"


DOCS = {
    "a1_preflight": "A1: node check (CPU), bounded generation + capture (6 rollouts/domain), machine audit. Flag: collection_preflight_authorized",
    "a2_generate": "A2: full generation (5,478/5,477/5,477 rollouts; wave 2 resumes) + eligibility audit (CPU). Flag: generation_authorized",
    "a3_capture": "A3: paired feature capture of the released final selections + full collection audit (CPU). Flag: capture_authorized",
    "b1_fit_preflight": "B1: manifest + 2-update fit preflight (2 GPUs) + audit. Flag: fit_preflight_authorized",
    "b2_fit": "B2: manifest + 6,144-update fit (2 GPUs) + audit. Flag: fit_authorized",
    "c1_eval_preflight": "C1: bounded 8-prompt evaluation preflights (Spec-Bench shard 0 + every fresh/original cell, mapped/native/AR). Flag: evaluation_preflight_authorized",
    "c2_eval_full": "C2: full evaluation, rounds by timing pass (mapped 3, native 3, Spec-Bench AR 1). Flag: evaluation_authorized",
}


def main() -> None:
    global NODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", required=True, choices=sorted(MAX_LANES))
    ap.add_argument("--lanes", type=int)
    ap.add_argument("--after", default="", help="job IDs (colon-separated) every lane's first job waits for")
    ap.add_argument("--tiers", default="core,code,original", help=f"subset of {c.TIERS}; must include core")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    NODE = a.node
    lanes = a.lanes or MAX_LANES[a.node]
    if not 1 <= lanes <= MAX_LANES[a.node]:
        raise SystemExit(f"--lanes must be 1..{MAX_LANES[a.node]} on {a.node}")
    if a.after and not all(x.isdigit() for x in a.after.split(":")):
        raise SystemExit("--after takes numeric job IDs separated by ':'")
    tiers = [t for t in a.tiers.split(",") if t]
    if "core" not in tiers or not set(tiers) <= set(c.TIERS):
        raise SystemExit(f"--tiers must include core and be a subset of {c.TIERS}")
    J = jobs(tiers)
    out = a.out
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    for old in (out / "jobs").glob("*.sbatch"):
        old.unlink()
    for old in out.glob("submit_*.sh"):
        old.unlink()
    for tag, j in J.items():
        (out / "jobs" / f"{tag}.sbatch").write_text(j["text"])
    by_stage = {}
    for tag, j in J.items():
        by_stage.setdefault(j["stage"], []).append(tag)
    sched, gpu_h, cap_h, wall = {}, {}, {}, {}
    for stage, tags in by_stage.items():
        n = max(lanes, 2) if stage.startswith("b") else lanes   # the fit always holds 2 GPUs (WORLD_SIZE == 2)
        if stage.startswith("b") and lanes < 2:
            print(f"NOTE: {stage} holds 2 GPUs although --lanes {lanes}; submit it only when 2 of our GPUs are free")
        preds, lane_tags, load = schedule_lanes(tags, J, n)
        text = submit(stage, DOCS[stage], tags, J, preds, n, a.after)
        p = out / f"submit_{stage}.sh"
        p.write_text(text)
        p.chmod(0o755)
        sched[stage] = lane_tags
        wall[stage] = round(max(load) / 60, 2)
        gpu_h[stage] = round(sum(GPUS[J[t]["res"]] * J[t]["est"] for t in tags) / 60, 2)
        cap_h[stage] = round(sum(GPUS[J[t]["res"]] * J[t]["minutes"] for t in tags) / 60, 2)
    c.write(out / "plan.json", plan(tiers))
    budget = dict(node=a.node, lanes=lanes, after=a.after, tiers=tiers, jobs=len(J),
                  jobs_by_stage={s: len(t) for s, t in by_stage.items()},
                  expected_gpu_hours_by_stage=gpu_h, walltime_cap_gpu_hours_by_stage=cap_h,
                  expected_gpu_hours_total=round(sum(gpu_h.values()), 2), walltime_cap_gpu_hours_total=round(sum(cap_h.values()), 2),
                  expected_wall_hours_by_stage=wall, lanes_by_stage=sched,
                  expected_eval_gpu_hours_by_tier={t: round(sum(p["est_min"] * len(p["passes"]) for p in plan([t])) / 60, 2)
                                                   for t in tiers})
    c.write(out / "schedule.json", budget)
    print(json.dumps({k: budget[k] for k in ("node", "lanes", "tiers", "jobs", "expected_gpu_hours_total",
                                             "walltime_cap_gpu_hours_total", "expected_gpu_hours_by_stage",
                                             "expected_wall_hours_by_stage", "expected_eval_gpu_hours_by_tier")}, indent=1))


if __name__ == "__main__":
    main()
