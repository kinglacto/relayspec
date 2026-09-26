#!/usr/bin/env python3
"""Render three mapped-only evaluation passes for each repeat checkpoint."""

from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = "/tmp/yashas.kotre/spec_decode"
PYTHON = "/home/yashas.kotre/opsd/.venv/bin/python"
ARCHIVE = "/home/yashas.kotre/spec_decode/dflash_matched_domain_20260922.tar.gz"


def main() -> None:
    jobs = HERE / "jobs"
    for domain in ("codealpaca", "chat"):
        for seed in (20260923, 20260924):
            for preflight in (True, False):
                passes = (0,) if preflight else (0, 1, 2)
                for timing_pass in passes:
                    suffix = "_preflight" if preflight else f"_pass{timing_pass}"
                    args = f"--domain {domain} --method mapped --checkpoint-seed {seed}"
                    if preflight:
                        args += " --preflight"
                    elif timing_pass:
                        args += f" --timing-pass {timing_pass}"
                    text = f"""#!/bin/bash
#SBATCH --job-name=matched-{domain}-s{seed}-eval{suffix}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time={30 if preflight else 60}
#SBATCH --output=/home/yashas.kotre/spec_decode/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/logs/%x-%j.err
set -euo pipefail
cd {ROOT}
test -s {ROOT}/experiments/paper_expansion_20260919/fits/T1_subsetmatched_{domain}_{seed}_fivew/export/overrides.safetensors
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec {PYTHON} experiments/dflash_matched_domain_20260922/evaluate_matched.py {args}
"""
                    name = f"repeat_eval_{domain}_{seed}{suffix}.sbatch"
                    (jobs / name).write_text(text)


if __name__ == "__main__":
    main()
