#!/usr/bin/env python3
"""Render canonical two-GPU fit preflight jobs; does not submit them."""

from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = "/tmp/yashas.kotre/spec_decode"
PYTHON = "/home/yashas.kotre/opsd/.venv/bin/python"
ARCHIVE = "/home/yashas.kotre/spec_decode/dflash_matched_domain_20260922.tar.gz"


def main() -> None:
    jobs = HERE / "jobs"
    jobs.mkdir(exist_ok=True)
    for domain in ["codealpaca", "chat"]:
        for preflight in [True, False]:
            suffix = "-preflight" if preflight else ""
            minutes = 30 if preflight else 90
            text = f"""#!/bin/bash
#SBATCH --job-name=matched-{domain}-fit{suffix}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time={minutes}
#SBATCH --output={ROOT}/experiments/dflash_matched_domain_20260922/logs/%x-%j.out
#SBATCH --error={ROOT}/experiments/dflash_matched_domain_20260922/logs/%x-%j.err
set -euo pipefail
cd {ROOT}
tar -xzf {ARCHIVE} -C {ROOT}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
{PYTHON} experiments/dflash_matched_domain_20260922/build_fit_manifest.py --domain {domain}
exec {PYTHON} -m torch.distributed.run --standalone --nproc_per_node=2 \
  experiments/paper_expansion_20260919/fit_cross.py \
  --manifest experiments/dflash_matched_domain_20260922/manifests/T1_matched_{domain}.json{' --preflight' if preflight else ''}
"""
            name = f"{domain}_fit{'_preflight' if preflight else ''}.sbatch"
            (jobs / name).write_text(text)
    print(jobs)


if __name__ == "__main__":
    main()
