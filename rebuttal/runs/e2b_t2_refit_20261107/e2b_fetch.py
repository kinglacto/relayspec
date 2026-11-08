#!/usr/bin/env python3
"""E2b: copy small stage outputs from the node package (node scratch /tmp) to Turing home, so they can be pulled to the
laptop for review/audit and so the refit checkpoint survives a scratch purge (the paper's T2 checkpoints were lost that
way). CPU only (<= 2 CPUs). Never copies feature tensors or rollouts of the full collection. Read-only on the source.

Destination layout mirrors the repository: <dest>/rebuttal/runs/e2b_t2_refit_20261107/<same relative paths>, plus
<dest>/rebuttal/runs/e2b_t2_refit_20261107/fetch_<stage>_<job>.json listing every copied file with sha256.
Usage: e2b_fetch.py --stage {collection_pf,fit_pf,fit_full,eval_pf,eval_full} --dest /home/yashas.kotre/spec_decode/rebuttal/e2b/fetch
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import PKG, PKG_REL, RUN_ID, sha, write  # noqa: E402

COMMON = ['validation/*.json', 'provenance/*.json']
PATTERNS = {
    'collection_pf': ['preflight_pair_collection/T2/codealpaca/*/contract.json', 'preflight_pair_collection/T2/codealpaca/*/*_summary.json',
                      'preflight_pair_collection/T2/codealpaca/*/rollouts/*.json'],
    'fit_pf': ['manifests/T2_matched_codealpaca.json', f'preflight/{RUN_ID}/summary.json', f'preflight/{RUN_ID}/progress.json',
               f'preflight/{RUN_ID}/export/export.json', 'pair_collection/T2/codealpaca/*/contract.json',
               'pair_collection/T2/codealpaca/*/*_summary.json'],
    'fit_full': [f'fits/{RUN_ID}/summary.json', f'fits/{RUN_ID}/progress.json', f'fits/{RUN_ID}/export/export.json',
                 f'fits/{RUN_ID}/export/overrides.safetensors', f'fits/{RUN_ID}/interface.pt'],
    'eval_pf': ['preflight_evaluations/*/pass0.json', 'preflight_eval/*/part0.json'],
    'eval_full': ['evaluations/*/pass*.json', 'evaluations/*/part0.json'],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=sorted(PATTERNS)); ap.add_argument('--dest', required=True)
    a = ap.parse_args()
    dest = Path(a.dest) / PKG_REL
    copied = {}
    for pattern in PATTERNS[a.stage] + COMMON:
        for f in sorted(PKG.glob(pattern)):
            if not f.is_file() or '/features/' in str(f) or f.suffix == '.tmp':
                continue
            rel = f.relative_to(PKG); out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out)
            copied[str(rel)] = sha(out)
            if sha(f) != copied[str(rel)]:
                raise SystemExit(f'copy mismatch {rel}')
    write(dest / f"fetch_{a.stage}_{os.environ.get('SLURM_JOB_ID', 'nojob')}.json", dict(stage=a.stage, files=copied))
    print(a.stage, len(copied), 'files ->', dest)


if __name__ == '__main__':
    main()
