#!/usr/bin/env python3
"""Node-side prerequisite check, run by every job right after bundle extraction and UNDER the extraction lock
(flock .rebuttal-extract.lock); the sbatch retries up to 5 times, releasing the lock between attempts (a concurrent
re-extraction briefly removes files). CPU only; reads files, writes nothing.

  python rebuttal/runs/l1b_lowrank_maps_20261107/l1b_node_check.py --role {pca,fit1,fit2,export,eval} [--checkpoint <path>]

pca:    L1 code pins; L1's subset-43 manifests carry the audited S1 contracts; L1's PCA files carry their audited hashes.
fit1:   L1 code pins; L1's S1 manifests (subsets 43/44) carry the audited contracts; L1's PCA record equals the S1
        receipt; this package's widened PCA files equal validation/pca_sha256.json (gate G1).
fit2:   fit1 + L45 code and prefix-manifest pins (stage 2 imports L45's l4_fit.py, which re-checks the prefix rule).
export: L1 code pins (export_index.py provides the A2 comparison rule).
eval:   L1 code and dev-split pins; L1's adapter staging receipt; the checkpoint (if any) exists. (evaluate.py hashes
        the checkpoint itself and the audited release binds that hash.)
"""
import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1b import (ROOT, L1, DOMAINS, L1_MANIFEST, L1_PCA, digest, read, sha, verify_pins, l1b_pca_hashes)  # noqa: E402


def manifests(subsets):
    for d in DOMAINS:
        for s in subsets:
            m = read(L1 / f'manifests/4b_{d}_subset{s}.json')
            assert m['contract'] == L1_MANIFEST[(d, s)] == digest({k: v for k, v in m.items() if k != 'contract'}), (d, s)


def check(role, checkpoint):
    if role == 'pca':
        verify_pins(('l1_node',)); manifests([43])
        for d in DOMAINS:
            assert sha(L1 / f's1/pca_root/setup/{d}_pca.pt') == L1_PCA[f'l1/pca/{d}_pca.pt'], d
    elif role in ('fit1', 'fit2'):
        verify_pins(('l1_node', 'l45_node') if role == 'fit2' else ('l1_node',)); manifests([43, 44])
        assert read(L1 / 'validation/pca_sha256.json') == L1_PCA
        l1b_pca_hashes()
    elif role == 'export':
        verify_pins(('l1_node',))
    elif role == 'eval':
        verify_pins(('l1_node',))
        assert (ROOT / 'model_staging/l1_stage_receipt.json').is_file()
        if checkpoint:
            assert (ROOT / checkpoint).is_file(), checkpoint


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--role', choices=['pca', 'fit1', 'fit2', 'export', 'eval'], required=True)
    ap.add_argument('--checkpoint')
    a = ap.parse_args()
    try:   # one attempt per lock acquisition; the sbatch retries (lock released between attempts so a running
        check(a.role, a.checkpoint)   # re-extraction can finish)
    except (AssertionError, FileNotFoundError, RuntimeError, SystemExit) as e:
        raise SystemExit(f'node check failed: {e!r}')
    print('NODE_CHECK_OK', a.role)


if __name__ == '__main__':
    main()
