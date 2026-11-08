#!/usr/bin/env python3
"""Gate G1 (CPU, local): audit the widened PCA job and stage validation/pca_sha256.json (read by every L1b fit).

  python3 -B l1b_audit_pca.py <node package copy> [--accept-divergence "<written reason>"]

Reads <copy>/s1/pca_compare.json (written on node08 by l1b_pca.py after the unchanged pca.py ran with top-k 768).
Required (all must hold): basis shape (5, 2560, 768) FP32 per target; pca.py's own validation record (12,288 samples,
first/midpoint/last positions, uncentered); orthogonality error < 1e-4 (pca.py asserts it too); pca.py hash = pinned.
Reproducibility vs L1's audited 128-column bases (expected bit-identical: same code, same features, same order):
eigenvalues identical and the first 128 columns identical. If not identical, the gate stops unless the reviewer
accepts in writing (--accept-divergence), recorded in the release; the deviations are reported either way.
Optional cross-check from the login node (read-only), equal to the recorded hashes:
  ssh turing sha256sum /scratch/node08/yashas.kotre/spec_decode/rebuttal/runs/l1b_lowrank_maps_20261107/s1/pca_root/setup/*.pt
"""
import argparse
import datetime
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1b import ROOT, DOMAINS, PCA_TOPK, read, sha, write  # noqa: E402

PCA_PY_SHA = 'f558f26df2100e2fa378c9d4fbb29bb1efa04c8a7d3f6d43fa5c4032f17d424c'   # L1 pinned.py (= the paper's pca.py)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('--accept-divergence')
    a = ap.parse_args()
    c = read(Path(a.src) / 's1/pca_compare.json')
    assert sha(ROOT / 'experiments/dflash_five_ba32_20260912/pca.py') == PCA_PY_SHA
    report, ok, identical = {}, True, True
    for d in DOMAINS:
        v = c['domains'][d]; val = v['validation']
        checks = dict(shape=v['basis_shape'] == [5, 2560, PCA_TOPK] and v['basis_dtype'] == 'torch.float32',
                      l1_shape=v['l1_basis_shape'] == [5, 2560, 128],
                      samples=val['samples'] == 12288 and val['uncentered'] is True and val['positions'] == 'response first/midpoint/last',
                      orthogonality=v['orthogonality_error'] < 1e-4 and val['orthogonality_error'] < 1e-4,
                      pca_py=c['pca_py_sha256'] == PCA_PY_SHA and c['topk'] == PCA_TOPK)
        same = v['eigenvalues_identical'] and v['first128_identical']
        identical &= same
        report[d] = dict(checks=checks, reproduces_l1_bitwise=same, eigenvalues_max_rel_diff=v['eigenvalues_max_rel_diff'],
                         first128_max_abs_diff=v['first128_max_abs_diff'], first128_min_abs_cosine=v['first128_min_abs_cosine'])
        ok &= all(checks.values())
        print(d, 'PASS' if all(checks.values()) else 'FAIL', checks, 'bitwise-L1' if same else
              f"DIVERGES eig {v['eigenvalues_max_rel_diff']:.2e} cols {v['first128_max_abs_diff']:.2e} mincos {v['first128_min_abs_cosine']:.8f}")
    accepted = identical or bool(a.accept_divergence)
    write(PKG / 'audit/pca_audit.json', dict(passed=ok and accepted, report=report, reproduces_l1=identical,
                                            accepted_divergence=a.accept_divergence,
                                            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    if not (ok and accepted):
        print('NOT RELEASED' + ('' if ok else ' (required checks failed)') + ('' if accepted else ' (divergence from L1 needs --accept-divergence)'))
        return
    write(PKG / 'validation/pca_sha256.json', {f'l1b/pca/{d}_pca.pt': c['domains'][d]['sha256'] for d in DOMAINS})
    print('PCA RELEASED: validation/pca_sha256.json')


if __name__ == '__main__':
    main()
