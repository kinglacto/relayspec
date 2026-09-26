#!/usr/bin/env python3
"""Render exact-full-checkpoint evaluation gates. Never submits jobs."""

from pathlib import Path

from common import HERE, run_id
from render_jobs import PYTHON, header


def main():
    jobs = HERE / "jobs"
    for pair in ["T1", "T2", "T4"]:
        for domain in ["codealpaca", "chat"]:
            checkpoint = (
                f"experiments/dflash_matched_domain_closed_form_20260924/fits/"
                f"{run_id(pair, domain)}/export/overrides.safetensors"
            )
            body = header(f"cf-{pair.lower()}-{domain}-fullckpt-pf", pair, 1, 120)
            body += (
                f"exec {PYTHON} experiments/dflash_matched_domain_closed_form_20260924/"
                f"evaluate.py --pair {pair} --domain {domain} --timing-pass 0 "
                f"--preflight --checkpoint {checkpoint}\n"
            )
            (jobs / f"{pair}_{domain}_full_checkpoint_eval_preflight.sbatch").write_text(body)
    print(jobs)


if __name__ == "__main__":
    main()
