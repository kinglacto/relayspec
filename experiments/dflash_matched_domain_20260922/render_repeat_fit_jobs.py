#!/usr/bin/env python3
"""Render four repeat-subset fit preflights and full canonical fits."""

from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = "/tmp/yashas.kotre/spec_decode"
PYTHON = "/home/yashas.kotre/opsd/.venv/bin/python"
ARCHIVE = "/home/yashas.kotre/spec_decode/dflash_matched_domain_20260922.tar.gz"
RELEASES = "/home/yashas.kotre/spec_decode/repeat_fit_releases"


def main() -> None:
    jobs = HERE / "jobs"
    for domain in ("codealpaca", "chat"):
        for seed in (20260923, 20260924):
            for preflight in (True, False):
                suffix = "_preflight" if preflight else ""
                minutes = 30 if preflight else 90
                text = f"""#!/bin/bash
#SBATCH --job-name=matched-{domain}-s{seed}-fit{suffix}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time={minutes}
#SBATCH --output=/home/yashas.kotre/spec_decode/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/logs/%x-%j.err
set -euo pipefail
cd {ROOT}
tar -xzf {ARCHIVE} -C {ROOT}
mkdir -p {ROOT}/experiments/paper_expansion_20260919/validation
cp {RELEASES}/T1_subsetmatched_{domain}_{seed}_fivew_release.json \
  {ROOT}/experiments/paper_expansion_20260919/validation/
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
{PYTHON} experiments/dflash_matched_domain_20260922/build_repeat_fit_manifests.py --domain {domain} --selection-seed {seed}
exec {PYTHON} -m torch.distributed.run --standalone --nproc_per_node=2 \
  experiments/paper_expansion_20260919/fit_cross.py \
  --manifest experiments/dflash_matched_domain_20260922/manifests/T1_matched_{domain}_{seed}.json{' --preflight' if preflight else ''}
"""
                name = f"repeat_fit_{domain}_{seed}{suffix}.sbatch"
                (jobs / name).write_text(text)


if __name__ == "__main__":
    main()
