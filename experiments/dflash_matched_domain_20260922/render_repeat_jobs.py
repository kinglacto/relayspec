#!/usr/bin/env python3
"""Render mapped-only timing repetitions for the released seed-20260922 fits."""

from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = "/tmp/yashas.kotre/spec_decode"
PYTHON = "/home/yashas.kotre/opsd/.venv/bin/python"
ARCHIVE = "/home/yashas.kotre/spec_decode/dflash_matched_domain_20260922.tar.gz"


def main() -> None:
    jobs = HERE / "jobs"
    jobs.mkdir(exist_ok=True)
    for domain in ("codealpaca", "chat"):
        for timing_pass in (1, 2):
            text = f"""#!/bin/bash
#SBATCH --job-name=matched-{domain}-mapped-p{timing_pass}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=240
#SBATCH --output=/home/yashas.kotre/spec_decode/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/logs/%x-%j.err
set -euo pipefail
cd {ROOT}
tar -xzf {ARCHIVE} -C {ROOT}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec {PYTHON} experiments/dflash_matched_domain_20260922/evaluate_matched.py \
  --domain {domain} --method mapped --timing-pass {timing_pass}
"""
            (jobs / f"{domain}_mapped_eval_pass{timing_pass}.sbatch").write_text(text)
    print(jobs)


if __name__ == "__main__":
    main()
