#!/usr/bin/env python3
"""Render preflight and resumable full collection jobs; never submit them."""

from __future__ import annotations

from pathlib import Path


HERE = Path(__file__).resolve().parent
REMOTE_ROOT = "/tmp/yashas.kotre/spec_decode"
PYTHON = "/home/yashas.kotre/opsd/.venv/bin/python"
ARCHIVE = "/home/yashas.kotre/spec_decode/dflash_matched_domain_t2_t4_20260923.tar.gz"
NODES = {"T2": "node08", "T4": "node09"}


def header(name: str, node: str, minutes: int, gpu: bool) -> str:
    gres = "#SBATCH --gres=gpu:1\n" if gpu else ""
    return f"""#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={node}
{gres}#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time={minutes}
#SBATCH --output={REMOTE_ROOT}/experiments/dflash_matched_domain_t2_t4_20260923/logs/%x-%j.out
#SBATCH --error={REMOTE_ROOT}/experiments/dflash_matched_domain_t2_t4_20260923/logs/%x-%j.err
set -euo pipefail
cd {REMOTE_ROOT}
mkdir -p experiments/dflash_matched_domain_t2_t4_20260923/logs
tar -xzf {ARCHIVE} -C {REMOTE_ROOT}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
"""


def collection(pair: str, domain: str, stage: str, preflight: bool, wave: int | None = None) -> str:
    suffix = "-preflight" if preflight else (f"-w{wave}" if wave else "")
    minutes = 30 if preflight else 240
    command = (
        f"{PYTHON} experiments/dflash_matched_domain_t2_t4_20260923/run_pair_collection.py "
        f"--pair {pair} --domain {domain} --stage {stage}{' --preflight' if preflight else ''}"
    )
    return header(f"md-{pair.lower()}-{domain}-{stage}{suffix}", NODES[pair], minutes, True) + (
        f"exec timeout --signal=TERM {max(60, minutes * 60 - 60)} {command}\n"
    )


def audit(pair: str) -> str:
    command = f"{PYTHON} experiments/dflash_matched_domain_t2_t4_20260923/audit_preflight.py --pair {pair}"
    return header(f"md-{pair.lower()}-audit", NODES[pair], 30, False) + f"exec {command}\n"


def main() -> None:
    output = HERE / "jobs"
    output.mkdir(exist_ok=True)
    for pair in ["T2", "T4"]:
        for domain in ["codealpaca", "chat"]:
            for stage in ["generate", "capture"]:
                (output / f"{pair}_{domain}_{stage}_preflight.sbatch").write_text(
                    collection(pair, domain, stage, True)
                )
            for wave in [1, 2]:
                (output / f"{pair}_{domain}_generate_wave{wave}.sbatch").write_text(
                    collection(pair, domain, "generate", False, wave)
                )
            (output / f"{pair}_{domain}_capture.sbatch").write_text(
                collection(pair, domain, "capture", False)
            )
        (output / f"{pair}_audit_preflight.sbatch").write_text(audit(pair))
    print(output)


if __name__ == "__main__":
    main()

