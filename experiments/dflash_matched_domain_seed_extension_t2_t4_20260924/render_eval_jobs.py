#!/usr/bin/env python3
"""Render evaluation jobs for the two new fitting-subset seeds; never submit."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = "/tmp/yashas.kotre/spec_decode"
PYTHON = "/home/yashas.kotre/opsd/.venv/bin/python"
ARCHIVE = "/home/yashas.kotre/spec_decode/dflash_matched_domain_seed_extension_t2_t4_20260924.tar.gz"
NODES = {"T2": "node08", "T4": "node09"}


def header(name: str, pair: str, minutes: int) -> str:
    return f"""#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={NODES[pair]}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time={minutes}
#SBATCH --output=/home/yashas.kotre/spec_decode/job_logs/seed_extension/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/job_logs/seed_extension/%x-%j.err
set -euo pipefail
cd {ROOT}
flock {ROOT}/.seed-extension-extract.lock tar -xzf {ARCHIVE} -C {ROOT}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
"""


def main() -> None:
    jobs = HERE / "eval_jobs"; jobs.mkdir(exist_ok=True)
    for path in jobs.glob("*.sbatch"):
        path.unlink()
    for pair in ["T2", "T4"]:
        for domain in ["codealpaca", "chat"]:
            for seed in [20260923, 20260924]:
                stem = f"{pair}_{domain}_{seed}"
                for preflight in [True, False]:
                    passes = [0] if preflight else [0, 1, 2]
                    for timing_pass in passes:
                        name = f"sx-{pair.lower()}-{domain}-{seed}-{'pf' if preflight else f'p{timing_pass}'}"
                        text = header(name, pair, 60 if preflight else 240)
                        text += (
                            f"exec {PYTHON} experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/evaluate_matched.py "
                            f"--pair {pair} --domain {domain} --method mapped --selection-seed {seed} "
                            f"--timing-pass {timing_pass}{' --preflight' if preflight else ''}\n"
                        )
                        suffix = "preflight" if preflight else f"pass{timing_pass}"
                        (jobs / f"{stem}_{suffix}.sbatch").write_text(text)
        audit = header(f"sx-{pair.lower()}-eval-pf-audit", pair, 20)
        audit = audit.replace("#SBATCH --gres=gpu:1\n", "")
        audit += f"exec {PYTHON} experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/audit_eval_preflights.py --pair {pair}\n"
        (jobs / f"{pair}_audit_eval_preflights.sbatch").write_text(audit)
    print(jobs)


if __name__ == "__main__":
    main()
