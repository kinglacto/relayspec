#!/usr/bin/env python3
"""Render, but never submit, T2/T4 matched-domain fit/evaluation jobs."""

from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = "/tmp/yashas.kotre/spec_decode"
PYTHON = "/home/yashas.kotre/opsd/.venv/bin/python"
ARCHIVE = "/home/yashas.kotre/spec_decode/dflash_matched_domain_t2_t4_fit_eval_20260923.tar.gz"
NODES = {"T2": "node08", "T4": "node09"}
CONTROL_METHODS = {
    ("T2", "codealpaca"): ["ar", "native"],
    ("T2", "chat"): [],
    ("T4", "codealpaca"): ["ar", "native"],
    ("T4", "chat"): ["ar", "native"],
}


def header(name: str, pair: str, gpus: int, minutes: int) -> str:
    return f"""#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={NODES[pair]}
#SBATCH --gres=gpu:{gpus}
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time={minutes}
#SBATCH --output={ROOT}/experiments/dflash_matched_domain_t2_t4_20260923/logs/%x-%j.out
#SBATCH --error={ROOT}/experiments/dflash_matched_domain_t2_t4_20260923/logs/%x-%j.err
set -euo pipefail
cd {ROOT}
tar -xzf {ARCHIVE} -C {ROOT}
mkdir -p experiments/dflash_matched_domain_t2_t4_20260923/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
"""


def main() -> None:
    jobs = HERE / "fit_eval_jobs"
    jobs.mkdir(exist_ok=True)
    for stale in jobs.glob("*.sbatch"):
        stale.unlink()
    for pair in ["T2", "T4"]:
        for domain in ["codealpaca", "chat"]:
            manifest = f"experiments/dflash_matched_domain_t2_t4_20260923/manifests/{pair}_matched_{domain}.json"
            build = f"{PYTHON} experiments/dflash_matched_domain_t2_t4_20260923/build_fit_manifest.py --pair {pair} --domain {domain}"
            for preflight in [True, False]:
                suffix = "-pf" if preflight else ""
                text = header(f"md-{pair.lower()}-{domain}-fit{suffix}", pair, 2, 30 if preflight else 120)
                text += build + "\n"
                text += (
                    f"exec {PYTHON} -m torch.distributed.run --standalone --nproc_per_node=2 "
                    f"experiments/dflash_matched_domain_t2_t4_20260923/fit_matched.py "
                    f"--manifest {manifest}{' --preflight' if preflight else ''}\n"
                )
                (jobs / f"{pair}_{domain}_fit{'_preflight' if preflight else ''}.sbatch").write_text(text)
            methods = ["mapped"] + CONTROL_METHODS[(pair, domain)]
            for method in methods:
                for preflight in [True, False]:
                    passes = [0] if preflight or method != "mapped" else [0, 1, 2]
                    for timing_pass in passes:
                        suffix = "-pf" if preflight else f"-p{timing_pass}"
                        text = header(f"md-{pair.lower()}-{domain}-{method}{suffix}", pair, 1, 45 if preflight else 240)
                        text += (
                            f"exec {PYTHON} experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py "
                            f"--pair {pair} --domain {domain} --method {method} --timing-pass {timing_pass}"
                            f"{' --preflight' if preflight else ''}\n"
                        )
                        name = f"{pair}_{domain}_{method}{'_preflight' if preflight else f'_pass{timing_pass}'}.sbatch"
                        (jobs / name).write_text(text)
    print(jobs)


if __name__ == "__main__":
    main()
