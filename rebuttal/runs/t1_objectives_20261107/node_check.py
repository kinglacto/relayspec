#!/usr/bin/env python3
"""A0 (CPU, 2 cores, no GPU): node08 readiness for the T1 objectives package. Read-only except its report.

Checks: (1) every pinned reused file (common_t1o.PINS) has its sha256 (the job already ran sha256sum -c under the
extraction lock); (2) the staged Qwen3-8B/4B target and DFlash draft files named in configs/T1.json required_pin_files
match both the config pins and model_staging/rebuttal_stage_receipt.json; (3) the T1 cohort manifest and all 16,384
saved token files on shared home equal the pins in data/t1_tokens.sha256 (verified read-only from the login node on
2026-11-07, identical to the 2026-09-25 mixed-fit pins); (4) library versions = the paper's (torch 2.13.0+cu129,
transformers 5.16.1, peft 0.20.0); (5) free space on the node root >= 2.2 TB (S2 writes ~1.6 TB).
Writes <pkg>/node_reports/node_check_<job>.json and a copy in the log directory; exit 1 on any failure.
"""
import importlib.metadata
import os
import shutil
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402

VERSIONS = {'torch': '2.13.0+cu129', 'transformers': '5.16.1', 'peft': '0.20.0'}
MIN_FREE_TB = 2.2


def main():
    T.guard('s2_preflight_authorized')
    report, problems = {}, []
    try:
        T.verify_pins()
        report['pins'] = len(T.PINS)
    except RuntimeError as error:
        problems.append(str(error))
    config = T.read(T.CONFIG)
    receipt = T.read(T.ROOT / 'model_staging/rebuttal_stage_receipt.json')
    staged = {}
    for path, want in config['required_pin_files'].items():
        rel = path.replace(T.NODE_ROOT + '/', '')
        local = T.ROOT / rel
        got = T.sha(local) if local.is_file() else None
        parts = Path(rel).parts           # model_staging/<pair>/<role>/<file>
        recorded = receipt.get(f'{parts[1]}/{parts[2]}', {}).get('files', {}).get(parts[3])
        staged[rel] = dict(config=want, file=got, receipt=recorded)
        if not (got == want == recorded):
            problems.append(f'staged model file mismatch {rel}')
    report['staged_models'] = staged
    if T.sha(T.COHORT) != T.COHORT_SHA256:
        problems.append('cohort manifest changed')
    pins = {}
    for line in (PKG / 'data/t1_tokens.sha256').read_text().splitlines():
        digest_, path = line.split(maxsplit=1)
        pins[path.strip()] = digest_
    rows = T.read(T.COHORT)['rows']
    bad = [r['id'] for r in rows if T.sha(r['tokens_file']) != pins.get(r['tokens_file'])]
    report['token_files'] = dict(rows=len(rows), pinned=len(pins), mismatched=len(bad), first=bad[:5])
    if len(rows) != T.N_ALL or bad:
        problems.append(f'{len(bad)} saved token files differ from their pins')
    versions = {k: importlib.metadata.version(k) for k in VERSIONS}
    report['versions'] = versions
    if versions != VERSIONS:
        problems.append(f'library versions {versions} != {VERSIONS}')
    free = shutil.disk_usage(T.NODE_ROOT if Path(T.NODE_ROOT).is_dir() else T.ROOT).free / 1e12
    report['free_tb'] = round(free, 2)
    if free < MIN_FREE_TB:
        problems.append(f'only {free:.2f} TB free')
    report.update(passed=not problems, problems=problems, job=os.environ.get('SLURM_JOB_ID'))
    out = PKG / 'node_reports' / f"node_check_{os.environ.get('SLURM_JOB_ID')}.json"
    T.write(out, report)
    T.write(Path(T.LOGS) / out.name, report)
    print('NODE_CHECK_PASSED' if not problems else f'NODE_CHECK_FAILED {problems}', flush=True)
    sys.exit(0 if not problems else 1)


if __name__ == '__main__':
    main()
