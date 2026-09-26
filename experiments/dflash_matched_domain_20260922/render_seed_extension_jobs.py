#!/usr/bin/env python3
"""Render validation-gated collection jobs for repeat-seed-only rows."""

from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = "/tmp/yashas.kotre/spec_decode"
PYTHON = "/home/yashas.kotre/opsd/.venv/bin/python"
ARCHIVE = "/home/yashas.kotre/spec_decode/dflash_matched_domain_20260922.tar.gz"


def script(domain: str, stage: str, preflight: bool) -> str:
    suffix = "_preflight" if preflight else ""
    minutes = 30 if preflight else 240
    command = (
        f"{PYTHON} experiments/dflash_matched_domain_20260922/run_seed_extension.py "
        f"--domain {domain} --stage {stage}{' --preflight' if preflight else ''}"
    )
    return f"""#!/bin/bash
#SBATCH --job-name=matched-ext-{domain}-{stage}{suffix}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time={minutes}
#SBATCH --output=/home/yashas.kotre/spec_decode/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/logs/%x-%j.err
set -euo pipefail
cd {ROOT}
tar -xzf {ARCHIVE} -C {ROOT}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM {max(60, minutes * 60 - 60)} {command}
"""


def main() -> None:
    jobs = HERE / "jobs"
    for domain in ("codealpaca", "chat"):
        for preflight in (True, False):
            for stage in ("generate", "capture"):
                name = f"seed_extension_{domain}_{stage}{'_preflight' if preflight else ''}.sbatch"
                (jobs / name).write_text(script(domain, stage, preflight))


if __name__ == "__main__":
    main()
