#!/usr/bin/env python3
"""Render W2D's sbatch files into jobs/ (E3b header: bundle extraction under the shared flock, pinned-file check under the
same lock, staged-model receipt). Submission is manual (sbatch --dependency chains so that ALL our jobs together never
hold more than 3 GPUs); see README section 5. Node: node08 (E3b's node09 is fully occupied by other users)."""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = "rebuttal/runs/w2d_t2_single_fits_20261109"
NODE = "node08"
BUNDLE = "/home/yashas.kotre/spec_decode/rebuttal/w2d/code_bundle.tar"
LOGS = "/home/yashas.kotre/spec_decode/rebuttal/logs/w2d"
PY = "/home/yashas.kotre/.venv/bin/python"
WORK = "/tmp/yashas.kotre/spec_decode"


def header(name: str, gpus: int, minutes: int, cpus: int = 12, mem: str = "120G") -> str:
    gres = f"#SBATCH --gres=gpu:{gpus}\n" if gpus else ""
    return f"""#!/bin/bash
#SBATCH --job-name=w2d-{name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={NODE}
{gres}#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={minutes}
#SBATCH --output={LOGS}/%x-%j.out
#SBATCH --error={LOGS}/%x-%j.err
set -euo pipefail
cd {WORK}
mkdir -p {LOGS}
flock {WORK}/.rebuttal-extract.lock tar -xf {BUNDLE} -C {WORK}
ok=""; for i in 1 2 3 4 5 6; do if flock {WORK}/.rebuttal-extract.lock sha256sum --quiet -c {REL}/required_files.sha256; then ok=1; break; fi; sleep 20; done; [ -n "$ok" ]
test -f {WORK}/model_staging/rebuttal_stage_receipt.json
echo "W2D bundle $(sha256sum {BUNDLE} | cut -d" " -f1) node $(hostname) free $(df -BG --output=avail {WORK} | tail -1) start $(date -Is)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
"""


def job(name: str, gpus: int, minutes: int, body: str, **kw) -> None:
    path = HERE / "jobs" / f"{name}.sbatch"
    path.parent.mkdir(exist_ok=True)
    path.write_text(header(name, gpus, minutes, **kw) + body.rstrip() + "\necho \"W2D_JOB_END $(date -Is)\"\n")


def collect(domain, stage, extra="", limit_s=None):
    t = f"timeout --signal=TERM {limit_s} " if limit_s else ""
    return f"{t}{PY} {REL}/w2d_collect.py --domain {domain} --stage {stage} {extra}".rstrip() + "\n"


def main() -> None:
    # A1: bounded collection preflight (the collector's own 6 length-stratified prompts, caps 1..4096) + NFS check
    job("a1-preflight", 1, 40, "nvidia-smi -L\n"
        "(ls /scratch/node09/yashas.kotre/spec_decode/rebuttal/runs/e3b_t2_mixed_20261107/pair_collection/T2/math/*/features | wc -l) || echo NFS_NODE09_UNAVAILABLE\n"
        + collect("math", "generate", "--preflight") + collect("chat", "generate", "--preflight")
        + collect("math", "capture", "--preflight") + collect("chat", "capture", "--preflight"))
    # A2: full generation, 3 disjoint shards per domain (resumable; limit = 2x expected)
    for d, minutes in [("math", 100), ("chat", 80)]:
        for k in range(3):
            job(f"a2-{d}-gen-s{k}", 1, minutes, collect(d, "generate", f"--shard {k} --shards 3"))
    # 16:53 (GPU cap raised to 4 on node08): chat generation/capture in 4 aligned shards (i % 4)
    for k in range(4):
        job(f"a2-chat-gen-s{k}of4", 1, 70, collect("chat", "generate", f"--shard {k} --shards 4"))
        job(f"a3-chat-cap-s{k}of4", 1, 40, collect("chat", "capture", f"--shard {k} --shards 4"))
    # A3: full capture; shards aligned with generation shards (same i % K rule) or 2 shards for math
    for d, shards, minutes in [("math", 2, 60), ("chat", 3, 40)]:
        for k in range(shards):
            job(f"a3-{d}-cap-s{k}of{shards}", 1, minutes, collect(d, "capture", f"--shard {k} --shards {shards}"))
    # A4: CPU copy of E3b's released features (node09 scratch, read over NFS) into this package on node08
    for d in ("math", "chat"):
        job(f"a4-copy-e3b-{d}", 0, 120, f"{PY} {REL}/copy_e3b_features.py --domain {d} --streams 2\n", cpus=2, mem="8G")
    # B: manifest + fit preflight (2 updates) / full fit (6,144 updates), 2 GPUs (fit_cross asserts WORLD_SIZE == 2)
    for d in ("math", "chat"):
        man = f"{REL}/manifests/T2_{d}_w2d_20261109.json"
        job(f"b1-{d}-fit-pf", 2, 20, f"{PY} {REL}/build_manifest_w2d.py --domain {d}\n"
            f"{PY} -m torch.distributed.run --standalone --nproc_per_node=2 {REL}/w2d_fit.py --manifest {man} --preflight\n")
        job(f"b2-{d}-fit", 2, 60, f"{PY} {REL}/build_manifest_w2d.py --domain {d} --check-only\n"
            f"{PY} -m torch.distributed.run --standalone --nproc_per_node=2 {REL}/w2d_fit.py --manifest {man}\n")
    # C: Spec-Bench (Table 5 shards in place), canonical evaluator; preflight = shard 0, 8 rows, pass 0
    arms = {"native": "--method native", "math": f"--method mapped --checkpoint {REL}/fits/T2_subsetw2dmath_20261109_fivew/export/overrides.safetensors",
            "chat": f"--method mapped --checkpoint {REL}/fits/T2_subsetw2dchat_20261109_fivew/export/overrides.safetensors"}
    for arm, flags in arms.items():
        base = f"{PY} {REL}/w2d_eval.py --cohort specbench --pair T2 --task chat {flags} --temperature 0"
        job(f"c1-{arm}-pf", 1, 20, f"{base} --shard 0 --timing-pass 0 --preflight\n", cpus=10, mem="64G")
        for r in range(3):
            for s in range(4):
                job(f"c2-{arm}-p{r}-s{s}", 1, 30, f"{base} --shard {s} --timing-pass {r}\n", cpus=10, mem="64G")
    print("rendered", len(list((HERE / "jobs").glob("*.sbatch"))), "jobs")


if __name__ == "__main__":
    main()
