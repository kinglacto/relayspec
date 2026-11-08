#!/usr/bin/env python3
"""E2b: record the completed full fit (CPU only, <= 2 CPUs). Runs after the full fit, before any evaluation.

Checks: fits/<run_id>/summary.json complete, not preflight, 6,144 updates, contract == the released fit contract
(validation/<run_id>_release.json); export has exactly fc.weight (4096 x 12800).
Records (informational, pre-registered in README): checkpoint sha256 vs the paper's seed-20260922 checkpoint
b315bae2... (bit-identity is possible but not expected: vLLM/NCCL/cuBLAS determinism is not guaranteed); first/final
logged minibatch loss vs the paper's 5.28823 / 0.27001; training seconds and GPU-hours.
Output: <src>/validation/T2_codealpaca_fit_receipt.json
Usage: e2b_fit_receipt.py [--src <package dir>]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import PAPER_CHECKPOINT_SHA, PKG, RUN_ID, read, sha, write  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--src', default=str(PKG)); a = ap.parse_args()
    src = Path(a.src).resolve()
    from safetensors import safe_open
    root = src / 'fits' / RUN_ID
    summary = read(root / 'summary.json')
    release = read(src / f'validation/{RUN_ID}_release.json')
    problems = []
    if not (summary.get('complete') and not summary.get('preflight') and summary.get('updates') == 6144):
        problems.append('summary incomplete / preflight / wrong update count')
    if summary.get('contract') != release.get('contract'):
        problems.append('fit contract differs from the released contract')
    export = root / 'export/overrides.safetensors'
    with safe_open(export, framework='pt', device='cpu') as handle:
        keys = set(handle.keys()); shape = tuple(handle.get_slice('fc.weight').get_shape())
    if keys != {'fc.weight'} or shape != (4096, 12800):
        problems.append(f'export keys/shape {keys} {shape}')
    paper = read(PKG / 'reference/paper_results.json')['fit']
    hist = summary.get('history', [])
    checkpoint_sha = sha(export)
    value = dict(passed=not problems, problems=problems, run_id=RUN_ID, contract=summary.get('contract'),
                 checkpoint=str(export.relative_to(src)), checkpoint_sha256=checkpoint_sha,
                 export_json=read(root / 'export/export.json'),
                 informational=dict(paper_checkpoint_sha256=PAPER_CHECKPOINT_SHA,
                                    checkpoint_bit_identical_to_paper=checkpoint_sha == PAPER_CHECKPOINT_SHA,
                                    first_logged_loss=hist[0]['loss'] if hist else None, final_logged_loss=hist[-1]['loss'] if hist else None,
                                    paper_first_logged_loss=paper['initial_logged_minibatch_loss'],
                                    paper_final_logged_loss=paper['final_logged_minibatch_loss'],
                                    training_seconds=summary.get('training_seconds'), training_gpu_hours=summary.get('training_gpu_hours'),
                                    paper_training_seconds=paper['training_seconds']))
    write(src / 'validation/T2_codealpaca_fit_receipt.json', value)
    print(value)
    if problems:
        raise SystemExit('FIT RECEIPT FAILED')
    print('FIT_RECEIPT_OK')


if __name__ == '__main__':
    main()
