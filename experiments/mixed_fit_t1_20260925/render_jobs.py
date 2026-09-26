#!/usr/bin/env python3
"""Render every Slurm script of this package into jobs/ (CPU, local). Submits nothing."""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
REL = "experiments/mixed_fit_t1_20260925"
ROOT = "/tmp/yashas.kotre/spec_decode"          # node08: -> /scratch/node08/yashas.kotre/spec_decode
PYTHON = "/home/yashas.kotre/opsd/.venv/bin/python"
ARCHIVE = "/home/yashas.kotre/spec_decode/mixed_fit_t1_20260925.tar"
LOGS = "/home/yashas.kotre/spec_decode/mixed_fit_logs"
EXPORT = f"{REL}/fits/T1_subsetmixed_20260925_fivew/export/overrides.safetensors"


def header(name: str, gpus: int, minutes: int) -> str:
    # CPU-only jobs: exactly 2 cores and no --gres line (otherwise a GPU is auto-added).
    resources = (f"#SBATCH --gres=gpu:{gpus}\n#SBATCH --cpus-per-task={16 if gpus == 2 else 8}\n"
                 f"#SBATCH --mem={128 if gpus == 2 else 96}G\n") if gpus else "#SBATCH --cpus-per-task=2\n#SBATCH --mem=32G\n"
    return f"""#!/bin/bash
#SBATCH --job-name=mx-{name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
{resources}#SBATCH --time={minutes}
#SBATCH --output={LOGS}/%x-%j.out
#SBATCH --error={LOGS}/%x-%j.err
set -euo pipefail
cd {ROOT}
flock {ROOT}/.mixed-fit-t1-extract.lock tar -xf {ARCHIVE} -C {ROOT}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
"""


def torchrun(preflight: bool) -> str:
    return (f"{PYTHON} {REL}/build_manifest.py\n"
            f"exec {PYTHON} -m torch.distributed.run --standalone --nproc_per_node=2 {REL}/fit_mixed.py "
            f"--manifest {REL}/manifests/T1_mixed_20260925.json{' --preflight' if preflight else ''}\n")


JOBS = {
    # stage (a): math feature capture (1 GPU)
    "a1_capture_preflight": (1, 30, f"exec timeout --signal=TERM 1680 {PYTHON} {REL}/capture_math.py --preflight\n"),
    "a2_audit_capture_preflight": (0, 30, f"exec {PYTHON} {REL}/audit_capture.py\n"),
    "a3_capture_full": (1, 180, f"exec timeout --signal=TERM 10560 {PYTHON} {REL}/capture_math.py\n"),
    "a4_audit_capture_full": (0, 120, f"exec {PYTHON} {REL}/audit_capture.py --full\n"),
    # stage (b): fit on 2 GPUs
    "b1_fit_preflight": (2, 30, torchrun(True)),
    "b2_audit_fit_preflight": (0, 30, f"exec {PYTHON} {REL}/audit_fit.py\n"),
    "b3_fit_full": (2, 90, torchrun(False)),
    "b4_audit_fit_full": (0, 30, f"exec {PYTHON} {REL}/audit_fit.py --full\n"),
    # stage (c): export validation + bounded loadability decode (1 GPU), then CPU audit
    "c1_export_validate": (1, 60, "".join([
        f"{PYTHON} {REL}/export_validate.py\n",
        *[f"{PYTHON} {REL}/eval_smoke.py --pair T1 --task {t} --method {m}"
          f"{' --checkpoint ' + EXPORT if m == 'mapped' else ''} --preflight --timing-smoke\n"
          for t in ("math", "chat") for m in ("mapped", "ar")],
    ])),
    "c2_audit_export": (0, 20, f"exec {PYTHON} {REL}/audit_export.py\n"),
}


def main() -> None:
    jobs = HERE / "jobs"
    jobs.mkdir(exist_ok=True)
    for name, (gpus, minutes, body) in JOBS.items():
        (jobs / f"{name}.sbatch").write_text(header(name.split("_", 1)[1].replace("_", "-"), gpus, minutes) + body)
    print(jobs, len(JOBS))


if __name__ == "__main__":
    main()
