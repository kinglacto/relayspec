#!/usr/bin/env python3
"""E3 Spec-Bench stage (T4): render Slurm scripts, plan.json, lane schedules and submit scripts. Launches nothing.

Arms (target Llama-3.1-8B-Instruct; all through specbench_eval.py = unchanged canonical evaluator, eval file swapped):
  ar                                autoregressive target, 1 timing pass (as the T1 package's default)
  native                            Llama-3.1-8B native DFlash drafter, passes 0/1/2
  mapped_mixed                      Qwen3-4B DFlash drafter + E3's mixed fit export, passes 0/1/2; bound only after E3's
                                    export release exists: --bind-mixed (reads ../validation/export_release.json)
  mapped_numina_subset{43,44}       T4 NuminaMath five-map fits (paper Tables 3/4), 1 pass each
  mapped_chat_s2026092{2,3,4}       T4 matched UltraFeedback-Chat fits (paper Table 3), 1 pass each
Every arm: one bounded 8-prompt preflight on shard 0 (canonical --preflight, caps 1/16/64x5/2048, all six Spec-Bench
category groups); each full job runs the four 128-row shards sequentially (4 evaluator processes, each under its own
`timeout`; a resubmitted job resumes). Plus one CPU-only node tokenization check (2 CPUs, 8G, no GPU).

Resources: 1 GPU, 8 CPUs, 64G per GPU job = the T1 Spec-Bench package's jobs and the canonical-evaluator jobs of E2a/E3
(u22 enforces >= 1 CPU per 8 GB: Slurm raises 64G jobs to 9 CPUs, allocated 10, as for those packages; four such jobs
use <= 40 of node08's 64 CPUs). Every job extracts ~/spec_decode/rebuttal/code_bundle.tar under the exclusive
extraction lock, then runs node_check.py under the SHARED lock with retries before the evaluator.

  python3 make_jobs.py [--lanes 2] [--node node08] [--bind-mixed [--mixed-sha256 SHA]] [--submit-arms a,b]
Schedules for 1..4 lanes are always written (schedules/{preflight,full}_lanes{N}.txt); the submit scripts take the lane
count as their first argument. --submit-arms restricts the submit scripts (e.g. only mapped_mixed after binding);
plan.json always lists every bound arm.
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_sb as sb  # noqa: E402

PKG = sb.REL
BUNDLE = "/home/yashas.kotre/spec_decode/rebuttal/code_bundle.tar"   # E3's bundle (built with --package <E3>)
LOGS = "/home/yashas.kotre/spec_decode/rebuttal/logs/e3_specbench"
NODE_ROOT = "/tmp/yashas.kotre/spec_decode"
LOCK = f"{NODE_ROOT}/.rebuttal-extract.lock"
PY = "/home/yashas.kotre/.venv/bin/python"
DEPLOY = "/home/yashas.kotre/spec_decode/rebuttal/e3_specbench"

# ---- runtime model (minutes); README "Budget" ----
# Recorded generation minutes per 4-shard pass of the paper's T1 Spec-Bench runs (sum of synchronized request seconds,
# experiments/specbench_t1_20260925/ev_raw; jobs 37781-37854): AR 56.5, native 25.4, chat fits 25.3, math fits 27.2,
# mixed 25.5. T4 estimate = 1.3 x (T4 tokenizer bridge) + 10 min load/hash/warmup/node check per 4-shard job.
T1_GEN_MIN = {"ar": 56.5, "native": 25.4, "chat_fits": 25.3, "numina_fits": 27.2, "mixed": 25.5}
SCALE, OVERHEAD = 1.3, 10.0
SHARD_LIMIT = {"dflash": 30, "ar": 55}   # per-shard `timeout` (minutes); job limit = 4 x shard + 10 (~2.7-3.0x expected)
PF_EST, PF_LIMIT = 8, 30
TOK_EST, TOK_LIMIT = 3, 20
# Full-stage rounds: pass r of every 3-pass arm in round r; single-pass arms spread over the rounds so that the
# native denominators are measured across the same period as the mapped arms.
SLOT = {"ar": 1, "mapped_numina_subset43": 0, "mapped_numina_subset44": 1, "mapped_chat_s20260922": 0,
        "mapped_chat_s20260923": 1, "mapped_chat_s20260924": 2}


def kind(arm):
    return arm["family"] if arm["family"] in T1_GEN_MIN else arm["arm"]


def est_minutes(arm):
    return round(OVERHEAD + SCALE * T1_GEN_MIN[kind(arm)], 1)


def command(arm, r, shard, pre=False):
    args = [f"{PKG}/specbench_eval.py", "--shard", str(shard), "--pair", sb.PAIR, "--task", sb.TASK_PLACEHOLDER,
            "--method", arm["method"], "--temperature", "0", "--timing-pass", str(r)]
    if arm["method"] == "mapped":
        args += ["--checkpoint", arm["checkpoint"]]
    return args + (["--preflight"] if pre else [])


def header(name, minutes, node, gpu=True):
    res = "#SBATCH --gres=gpu:1\n#SBATCH --cpus-per-task=8\n#SBATCH --mem=64G\n" if gpu else \
          "#SBATCH --cpus-per-task=2\n#SBATCH --mem=8G\n"
    return (f"#!/bin/bash\n#SBATCH --job-name=e3sb-{name}\n#SBATCH --account=priyesh.shukla\n#SBATCH --partition=u22\n"
            f"#SBATCH --qos=high\n#SBATCH --nodelist={node}\n{res}#SBATCH --time={int(minutes)}\n"
            f"#SBATCH --output={LOGS}/%x-%j.out\n#SBATCH --error={LOGS}/%x-%j.err\n"
            f"set -euo pipefail\nmkdir -p {LOGS} {NODE_ROOT}\ncd {NODE_ROOT}\n"
            f"flock {LOCK} tar -xf {BUNDLE} -C {NODE_ROOT}\n"
            f"test -f {NODE_ROOT}/model_staging/rebuttal_stage_receipt.json\n"
            "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1\n"
            f'echo "e3-specbench $SLURM_JOB_ID host $(hostname) bundle $(sha256sum {BUNDLE} | cut -c1-64)"\n')


def retry_locked(cmd, what):
    return (f"for i in 1 2 3 4 5; do   # {what} under the shared extraction lock, with retries\n"
            f"  if flock -s {LOCK} {cmd}; then break; fi\n"
            f'  [ "$i" = 5 ] && {{ echo "E3-SB: {what} failed" >&2; exit 4; }}; sleep $((10 * i))\n'
            "done\n")


def gpu_script(name, arm, stage, runs, shard_limit, job_limit, node):
    text = header(name, job_limit, node)
    text += retry_locked(f"{PY} {PKG}/node_check.py --arm {arm['arm']} --stage {stage}", "node check")
    for i, args in enumerate(runs):
        prefix = "exec " if stage == "preflight" and i == len(runs) - 1 else ""
        text += f"{prefix}timeout --signal=TERM {shard_limit * 60} {PY} {shlex.join(args)}\n"
    return text


def tokcheck_script(node):
    return header("tokcheck-cpu", TOK_LIMIT, node, gpu=False) + retry_locked(
        f"timeout --signal=TERM {(TOK_LIMIT - 5) * 60} {PY} {PKG}/check_tokenization.py", "tokenization check")


def lanes_simple(items, n):
    out, load = [[] for _ in range(n)], [0.0] * n
    for tag, m in sorted(items, key=lambda x: (-x[1], x[0])):
        i = load.index(min(load))
        out[i].append(tag)
        load[i] += m
    return out, [round(x, 1) for x in load]


def lanes_rounds(items, n):
    """items: (tag, minutes, slot). Rounds by slot; longest first inside a round; least-loaded lane."""
    out, load = [[] for _ in range(n)], [0.0] * n
    for slot in sorted({s for _, _, s in items}):
        for tag, m, _ in sorted((x for x in items if x[2] == slot), key=lambda x: (-x[1], x[0])):
            i = min(range(n), key=lambda k: (load[k], k))
            out[i].append(tag)
            load[i] += m
    return out, [round(x, 1) for x in load]


def submit_script(stage, default_lanes, flag, mixed, min_releases, tokcheck):
    lines = ["#!/bin/bash",
             f"# E3 Spec-Bench (T4): submit the {stage} stage in dependency lanes from {DEPLOY} on the Turing login node.",
             f"# Usage: bash submit_{stage}.sh [LANES]   (LANES = 1..4, default {default_lanes}); reads schedules/{stage}_lanes<LANES>.txt",
             "# AFTER=<jobid> makes the first job of every lane wait for that job (afterany). Check `squeue -u yashas.kotre`",
             "# first: at most 4 GPUs in total for all rebuttal work (E3's own stages included).",
             "set -euo pipefail", 'cd "$(dirname "$0")"', f'LANES="${{1:-{default_lanes}}}"',
             f'SCHED="schedules/{stage}_lanes${{LANES}}.txt"',
             '[ -f "$SCHED" ] || { echo "no schedule $SCHED (LANES must be 1..4)" >&2; exit 1; }',
             f'BUNDLE={BUNDLE}', '[ -f "$BUNDLE" ] || { echo "missing $BUNDLE" >&2; exit 1; }',
             f'tar -xOf "$BUNDLE" {PKG}/execution_policy.json | grep -q \'"{flag}": true\' '
             f'|| {{ echo "{flag} is not true in the bundled {PKG}/execution_policy.json" >&2; exit 1; }}']
    if mixed:
        lines.append(f'tar -xOf "$BUNDLE" {PKG}/execution_policy.json | grep -q \'"mixed_arm_authorized": true\' '
                     '|| { echo "mixed_arm_authorized is not true in the bundled policy" >&2; exit 1; }')
    if min_releases:
        lines.append(f'n=$(tar -tf "$BUNDLE" | grep -c "^{PKG}/validation/eval_.*_release.json$" || true); '
                     f'[ "$n" -ge {min_releases} ] || {{ echo "bundle holds $n staged releases, expected >= {min_releases}" >&2; exit 1; }}')
    lines += [f"mkdir -p {LOGS}", f'OUT=submitted_{stage}_lanes${{LANES}}.txt; : >> "$OUT"', "declare -A prev",
              'for ((i=0; i<LANES; i++)); do prev[$i]="${AFTER:-}"; done']
    if tokcheck:
        lines.append('id=$(sbatch --parsable jobs/tokcheck_cpu.sbatch); echo "tokcheck_cpu $id cpu" | tee -a "$OUT"')
    lines += ["while read -r lane tag; do", '  [ -z "$lane" ] && continue',
              '  dep=""; [ -n "${prev[$lane]}" ] && dep="--dependency=afterany:${prev[$lane]}"',
              '  id=$(sbatch --parsable $dep "jobs/${tag}.sbatch"); prev[$lane]=$id',
              '  echo "$tag $id lane$lane" | tee -a "$OUT"', 'done < "$SCHED"']
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--node", default="node08")
    ap.add_argument("--bind-mixed", action="store_true", help="bind mapped_mixed from E3's validation/export_release.json")
    ap.add_argument("--mixed-sha256", help="optional cross-check: sha256 of the export read on node08 (read-only)")
    ap.add_argument("--submit-arms", help="comma-separated subset of arms for the submit scripts (default: all)")
    a = ap.parse_args()
    assert 1 <= a.lanes <= 4
    assert a.node == "node08", "assets/bundle layout verified for node08 only"
    sel = sb.read(HERE / "cohort_selection.json")
    for p in sel["shards"]:
        assert len(sb.read(sb.ROOT / p)) == 128
    arms = sb.base_arms()
    if a.bind_mixed:
        release = sb.e3_export_release()
        if a.mixed_sha256:
            assert a.mixed_sha256 == release["export_sha256"], "--mixed-sha256 differs from E3's export release"
        arms.append(sb.mixed_arm(release["export_sha256"]))
    else:
        assert not a.mixed_sha256, "--mixed-sha256 needs --bind-mixed"
    names = [x["arm"] for x in arms]
    submit = names if not a.submit_arms else a.submit_arms.split(",")
    unknown = set(submit) - set(names)
    assert not unknown, f"unknown / unbound arms: {unknown} (mapped_mixed needs --bind-mixed)"
    jobs = HERE / "jobs"
    jobs.mkdir(exist_ok=True)
    for old in jobs.glob("*.sbatch"):
        old.unlink()
    plan, pf_items, full_items = [], [], []
    shards = range(len(sel["shards"]))
    for arm in arms:
        limit = SHARD_LIMIT["ar" if arm["method"] == "ar" else "dflash"]
        job_limit = 4 * limit + 10
        pf = command(arm, 0, sel["preflight_shard"], True)
        (jobs / f"{arm['arm']}_pf.sbatch").write_text(
            gpu_script(f"{arm['arm']}-pf", arm, "preflight", [pf], PF_LIMIT - 1, PF_LIMIT, a.node))
        est = est_minutes(arm)
        slots = {r: (r if len(arm["passes"]) > 1 else SLOT[arm["arm"]]) for r in arm["passes"]}
        for r in arm["passes"]:
            runs = [command(arm, r, k) for k in shards]
            (jobs / f"{arm['arm']}_p{r}.sbatch").write_text(
                gpu_script(f"{arm['arm']}-p{r}", arm, "full", runs, limit, job_limit, a.node))
        if arm["arm"] in submit:
            pf_items.append((f"{arm['arm']}_pf", PF_EST))
            full_items += [(f"{arm['arm']}_p{r}", est, slots[r]) for r in arm["passes"]]
        plan.append(dict(arm, shards=list(sel["shards"]), preflight_shard=sel["preflight_shard"],
                         est_minutes_per_pass_job=est, shard_timeout_minutes=limit, job_limit_minutes=job_limit,
                         slots={str(r): s for r, s in slots.items()}, preflight=pf,
                         commands={str(r): [command(arm, r, k) for k in shards] for r in arm["passes"]}))
    tok = not a.submit_arms
    (jobs / "tokcheck_cpu.sbatch").write_text(tokcheck_script(a.node))
    sdir = HERE / "schedules"
    sdir.mkdir(exist_ok=True)
    for old in sdir.glob("*.txt"):
        old.unlink()
    by_lanes = {}
    for n in range(1, 5):
        pf_l, pf_load = lanes_simple(pf_items, n)
        full_l, full_load = lanes_rounds(full_items, n)
        for stage, sched in (("preflight", pf_l), ("full", full_l)):
            (sdir / f"{stage}_lanes{n}.txt").write_text("".join(f"{i} {t}\n" for i, lane in enumerate(sched) for t in lane))
        by_lanes[n] = dict(preflight_lane_minutes=pf_load, full_lane_minutes=full_load,
                           wall_hours_preflight=round(max(pf_load) / 60, 2), wall_hours_full=round(max(full_load) / 60, 2),
                           full=full_l, preflight=pf_l)
    gpu_min_pf = sum(m for _, m in pf_items)
    gpu_min_full = sum(m for _, m, _ in full_items)
    cap_pf = PF_LIMIT * len(pf_items)
    cap_full = sum(p["job_limit_minutes"] * len(p["passes"]) for p in plan if p["arm"] in submit)
    schedule = dict(node=a.node, default_lanes=a.lanes, submit_arms=submit, mixed_bound=a.bind_mixed, tokcheck_cpu_job=tok,
                    preflight_jobs=len(pf_items), full_jobs=len(full_items), full_evaluator_runs=4 * len(full_items),
                    t1_recorded_generation_minutes_per_pass=T1_GEN_MIN, t4_scale=SCALE, overhead_minutes_per_job=OVERHEAD,
                    est_minutes_per_pass_job={p["arm"]: p["est_minutes_per_pass_job"] for p in plan},
                    estimated_gpu_hours_preflight=round(gpu_min_pf / 60, 2), estimated_gpu_hours_full=round(gpu_min_full / 60, 2),
                    estimated_gpu_hours_total=round((gpu_min_pf + gpu_min_full) / 60, 2),
                    slurm_limit_gpu_hours_preflight=round(cap_pf / 60, 2), slurm_limit_gpu_hours_full=round(cap_full / 60, 2),
                    slurm_limit_gpu_hours_total=round((cap_pf + cap_full) / 60, 2), by_lanes=by_lanes)
    sb.write(HERE / "plan.json", plan)
    sb.write(HERE / "schedule.json", schedule)
    mixed = "mapped_mixed" in submit
    releases = sum(4 * len(p["passes"]) for p in plan if p["arm"] in submit)
    for stage, flag in (("preflight", "evaluation_preflight_authorized"), ("full", "evaluation_authorized")):
        p = HERE / f"submit_{stage}.sh"
        p.write_text(submit_script(stage, a.lanes, flag, mixed, releases if stage == "full" else 0, tok and stage == "preflight"))
        p.chmod(0o755)
    print(len(plan), "arms;", len(pf_items), "preflights;", len(full_items), "full jobs (x4 shards);",
          "GPU-h", schedule["estimated_gpu_hours_total"], f"(pf {schedule['estimated_gpu_hours_preflight']}, "
          f"full {schedule['estimated_gpu_hours_full']}); Slurm-limit GPU-h {schedule['slurm_limit_gpu_hours_total']};",
          "wall h full by lanes", {n: v["wall_hours_full"] for n, v in by_lanes.items()})


if __name__ == "__main__":
    main()
