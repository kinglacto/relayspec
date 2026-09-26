#!/usr/bin/env python3
"""Render held-out matched-domain evaluation jobs; does not submit them."""

from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = "/tmp/yashas.kotre/spec_decode"
PYTHON = "/home/yashas.kotre/opsd/.venv/bin/python"
ARCHIVE = "/home/yashas.kotre/spec_decode/dflash_matched_domain_20260922.tar.gz"


def main() -> None:
    jobs = HERE / "jobs"
    jobs.mkdir(exist_ok=True)
    for domain, methods in [("codealpaca", ["ar", "native", "mapped"]), ("chat", ["mapped"])]:
        for method in methods:
            for preflight in [True, False]:
                suffix = "_preflight" if preflight else ""
                minutes = 30 if preflight else 240
                text = f"""#!/bin/bash
#SBATCH --job-name=matched-{domain}-{method}-eval{suffix}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time={minutes}
#SBATCH --output={ROOT}/experiments/dflash_matched_domain_20260922/logs/%x-%j.out
#SBATCH --error={ROOT}/experiments/dflash_matched_domain_20260922/logs/%x-%j.err
set -euo pipefail
cd {ROOT}
tar -xzf {ARCHIVE} -C {ROOT}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec {PYTHON} experiments/dflash_matched_domain_20260922/evaluate_matched.py \
  --domain {domain} --method {method}{' --preflight' if preflight else ''}
"""
                (jobs / f"{domain}_{method}_eval{suffix}.sbatch").write_text(text)
    print(jobs)


if __name__ == "__main__":
    main()
