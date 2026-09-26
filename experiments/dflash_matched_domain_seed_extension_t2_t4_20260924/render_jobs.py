#!/usr/bin/env python3
"""Render collection and fitting jobs; submission is a separate explicit step."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = "/tmp/yashas.kotre/spec_decode"
PYTHON = "/home/yashas.kotre/opsd/.venv/bin/python"
ARCHIVE = "/home/yashas.kotre/spec_decode/dflash_matched_domain_seed_extension_t2_t4_20260924.tar.gz"
NODES = {"T2": "node08", "T4": "node09"}


def header(name, pair, gpus, minutes, cpus=16, memory="128G"):
    return f"""#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={NODES[pair]}
{f'#SBATCH --gres=gpu:{gpus}' if gpus else ''}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={memory}
#SBATCH --time={minutes}
#SBATCH --output={ROOT}/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/logs/%x-%j.out
#SBATCH --error={ROOT}/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/logs/%x-%j.err
set -euo pipefail
cd {ROOT}
flock {ROOT}/.seed-extension-extract.lock tar -xzf {ARCHIVE} -C {ROOT}
mkdir -p experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
"""


def main():
    jobs = HERE / "jobs"; jobs.mkdir(exist_ok=True)
    exp = "experiments/dflash_matched_domain_seed_extension_t2_t4_20260924"
    for pair in ["T2", "T4"]:
        for domain in ["codealpaca", "chat"]:
            for preflight in [True, False]:
                suffix = "-pf" if preflight else ""
                for stage in ["generate", "capture"]:
                    minutes = 30 if preflight else 240
                    text = header(f"sx-{pair.lower()}-{domain}-{stage}{suffix}", pair, 1, minutes)
                    text += f"exec timeout --signal=TERM {minutes*60-60} {PYTHON} {exp}/run_seed_extension.py --pair {pair} --domain {domain} --stage {stage}{' --preflight' if preflight else ''}\n"
                    (jobs / f"{pair}_{domain}_{stage}{'_preflight' if preflight else ''}.sbatch").write_text(text)
            for seed in [20260923, 20260924]:
                manifest = f"{exp}/manifests/{pair}_matched_{domain}_{seed}.json"
                build = f"{PYTHON} {exp}/build_manifests.py --pair {pair} --domain {domain} --selection-seed {seed}"
                for preflight in [True, False]:
                    minutes = 30 if preflight else 120
                    text = header(f"sx-{pair.lower()}-{domain}-{seed}-fit{'-pf' if preflight else ''}", pair, 2, minutes)
                    text += build + "\n"
                    text += f"exec {PYTHON} -m torch.distributed.run --standalone --nproc_per_node=2 {exp}/fit_matched.py --manifest {manifest}{' --preflight' if preflight else ''}\n"
                    (jobs / f"{pair}_{domain}_{seed}_fit{'_preflight' if preflight else ''}.sbatch").write_text(text)
        text = header(f"sx-{pair.lower()}-audit-pf", pair, 0, 15, cpus=2, memory="16G")
        text += f"exec {PYTHON} {exp}/audit_collection_preflight.py --pair {pair}\n"
        (jobs / f"{pair}_audit_collection_preflight.sbatch").write_text(text)
    print(jobs)


if __name__ == "__main__": main()
