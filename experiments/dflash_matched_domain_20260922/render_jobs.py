#!/usr/bin/env python3
"""Render preflight and full Slurm scripts; does not submit them."""

from __future__ import annotations

from pathlib import Path


HERE = Path(__file__).resolve().parent
REMOTE_ROOT = "/tmp/yashas.kotre/spec_decode"
PYTHON = "/home/yashas.kotre/opsd/.venv/bin/python"
ARCHIVE = "/home/yashas.kotre/spec_decode/dflash_matched_domain_20260922.tar.gz"


def script(domain: str, stage: str, preflight: bool) -> str:
    suffix = "_preflight" if preflight else ""
    # u22 has a four-hour wall-time ceiling. Full capture is resumable because
    # the upstream collector persists each completed example independently.
    minutes = 30 if preflight else 240
    command = (
        f"{PYTHON} experiments/dflash_matched_domain_20260922/run_collection.py "
        f"--domain {domain} --stage {stage}{' --preflight' if preflight else ''}"
    )
    return f"""#!/bin/bash
#SBATCH --job-name=matched-{domain}-{stage}{suffix}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time={minutes}
#SBATCH --output={REMOTE_ROOT}/experiments/dflash_matched_domain_20260922/logs/%x-%j.out
#SBATCH --error={REMOTE_ROOT}/experiments/dflash_matched_domain_20260922/logs/%x-%j.err
set -euo pipefail
cd {REMOTE_ROOT}
mkdir -p experiments/dflash_matched_domain_20260922/logs
tar -xzf {ARCHIVE} -C {REMOTE_ROOT}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM {max(60, minutes * 60 - 60)} {command}
"""


def main() -> None:
    output = HERE / "jobs"
    output.mkdir(exist_ok=True)
    for domain in ["codealpaca", "chat"]:
        for preflight in [True, False]:
            for stage in ["generate", "capture"]:
                path = output / f"{domain}_{stage}{'_preflight' if preflight else ''}.sbatch"
                path.write_text(script(domain, stage, preflight))
    print(output)


if __name__ == "__main__":
    main()
