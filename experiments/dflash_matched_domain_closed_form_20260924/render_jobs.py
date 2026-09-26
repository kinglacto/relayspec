#!/usr/bin/env python3
"""Render bounded/full jobs. This script never submits them."""

from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = "/tmp/yashas.kotre/spec_decode"
PYTHON = "/home/yashas.kotre/opsd/.venv/bin/python"
ARCHIVE = "/home/yashas.kotre/spec_decode/dflash_matched_domain_closed_form_20260924.tar.gz"
NODES = {"T1": "node08", "T2": "node08", "T4": "node09"}


def header(name, pair, gpus, minutes):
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
#SBATCH --output={ROOT}/experiments/dflash_matched_domain_closed_form_20260924/logs/%x-%j.out
#SBATCH --error={ROOT}/experiments/dflash_matched_domain_closed_form_20260924/logs/%x-%j.err
set -euo pipefail
cd {ROOT}
flock {ROOT}/.closed_form_extract.lock tar -xzf {ARCHIVE} -C {ROOT}
mkdir -p experiments/dflash_matched_domain_closed_form_20260924/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
"""


def main():
    jobs = HERE / "jobs"
    jobs.mkdir(exist_ok=True)
    for path in jobs.glob("*.sbatch"):
        path.unlink()
    for domain in ["codealpaca", "chat"]:
        recapture = header(f"cf-t1-{domain}-recapture", "T1", 1, 360)
        recapture += f"exec {PYTHON} experiments/dflash_matched_domain_closed_form_20260924/recapture_t1.py --domain {domain}\n"
        (jobs / f"T1_{domain}_recapture_features.sbatch").write_text(recapture)
    for pair in ["T1", "T2", "T4"]:
        for domain in ["codealpaca", "chat"]:
            stem = f"{pair}_{domain}"
            for preflight in [True, False]:
                suffix = "_preflight" if preflight else ""
                manifest = f"experiments/dflash_matched_domain_closed_form_20260924/manifests/{stem}{suffix}.json"
                solve = header(f"cf-{pair.lower()}-{domain}-{'pf' if preflight else 'full'}", pair, 1, 45 if preflight else 360)
                if not preflight:
                    if pair == "T1":
                        solve += f"{PYTHON} experiments/dflash_matched_domain_20260922/build_fit_manifest.py --domain {domain}\n"
                    else:
                        solve += f"{PYTHON} experiments/dflash_matched_domain_t2_t4_20260923/build_fit_manifest.py --pair {pair} --domain {domain}\n"
                solve += f"{PYTHON} experiments/dflash_matched_domain_closed_form_20260924/build_manifest.py --pair {pair} --domain {domain}{' --preflight' if preflight else ''}\n"
                solve += f"exec {PYTHON} experiments/dflash_matched_domain_closed_form_20260924/regression.py --manifest {manifest}{' --preflight' if preflight else ''}\n"
                (jobs / f"{stem}_solve{suffix}.sbatch").write_text(solve)
                passes = [0] if preflight else [0, 1, 2]
                for timing_pass in passes:
                    evaluate = header(f"cf-{pair.lower()}-{domain}-eval-{'pf' if preflight else timing_pass}", pair, 1, 90 if preflight else 240)
                    evaluate += f"exec {PYTHON} experiments/dflash_matched_domain_closed_form_20260924/evaluate.py --pair {pair} --domain {domain} --timing-pass {timing_pass}{' --preflight' if preflight else ''}\n"
                    name = f"{stem}_eval{'_preflight' if preflight else f'_pass{timing_pass}'}.sbatch"
                    (jobs / name).write_text(evaluate)
            solver_audit = header(f"cf-{pair.lower()}-{domain}-solve-audit", pair, 1, 45)
            solver_audit += f"exec {PYTHON} experiments/dflash_matched_domain_closed_form_20260924/audit_preflight.py --stage solver --pair {pair} --domain {domain}\n"
            (jobs / f"{stem}_solver_audit.sbatch").write_text(solver_audit)
            for preflight in [True, False]:
                suffix = "_preflight" if preflight else ""
                manifest = f"experiments/dflash_matched_domain_closed_form_20260924/manifests/{stem}{suffix}.json"
                diagnostic = header(f"cf-{pair.lower()}-{domain}-diag-{'pf' if preflight else 'full'}", pair, 1, 45 if preflight else 240)
                diagnostic += f"exec {PYTHON} experiments/dflash_matched_domain_closed_form_20260924/diagnose.py --manifest {manifest}{' --preflight' if preflight else ''}\n"
                (jobs / f"{stem}_diagnostic{suffix}.sbatch").write_text(diagnostic)
            diagnostic_audit = header(f"cf-{pair.lower()}-{domain}-diag-audit", pair, 1, 30)
            diagnostic_audit += f"exec {PYTHON} experiments/dflash_matched_domain_closed_form_20260924/audit_preflight.py --stage diagnostic --pair {pair} --domain {domain}\n"
            (jobs / f"{stem}_diagnostic_audit.sbatch").write_text(diagnostic_audit)
            eval_audit = header(f"cf-{pair.lower()}-{domain}-eval-audit", pair, 1, 30)
            eval_audit += f"exec {PYTHON} experiments/dflash_matched_domain_closed_form_20260924/audit_preflight.py --stage evaluation --pair {pair} --domain {domain}\n"
            (jobs / f"{stem}_evaluation_audit.sbatch").write_text(eval_audit)
    print(jobs)


if __name__ == "__main__":
    main()
