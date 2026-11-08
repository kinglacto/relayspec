#!/usr/bin/env python3
"""Node-side prerequisite check, run by every job right after bundle extraction and UNDER the extraction lock
(flock .rebuttal-extract.lock), with retries (a concurrent re-extraction briefly removes files):

  python rebuttal/runs/l45_maps_vs_lora_20261107/node_check.py --role {fit,export,eval} [--checkpoint <path>]

fit:    L1 code files imported by l4_fit.py have their pinned SHA-256; L1's S1 subset-43 manifests on the node carry
        the audited contracts; L1's PCA record equals the audited S1 receipt (l1_fit's implementation map uses it).
export: L1 code files imported by l4_export_index.py have their pinned SHA-256.
eval:   L1's adapter staging receipt exists; the checkpoint (if any) exists. (evaluate.py hashes the checkpoint itself
        and the audited release binds that hash.)
CPU only; reads files, writes nothing.
"""
import argparse
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l45 import ROOT, L1, DOMAINS, SUBSET, L1_MANIFEST, digest, read, verify_l1  # noqa: E402

L1_PCA = {'l1/pca/math_pca.pt': '09795d5fa35669516c458d19bb2df6d675d6d168b0f59b982376edc6a6ff37c2',
          'l1/pca/kicad_pca.pt': '480d77cde99da10f70fcba1e5bca05a548dee75ebc0d5c95fbefbd0bb83731a9',
          'l1/pca/nanocoder_pca.pt': 'e3ebd0fa5d5012bd10e3d52851f94c1abcc491808465304e7ce379216cd5220b'}


def check(role, checkpoint):
    if role in ('fit', 'export'):
        verify_l1(local=False)
    if role == 'fit':
        for d in DOMAINS:
            m = read(L1 / f'manifests/4b_{d}_subset{SUBSET}.json')
            assert m['contract'] == L1_MANIFEST[d] == digest({k: v for k, v in m.items() if k != 'contract'}), d
        assert read(L1 / 'validation/pca_sha256.json') == L1_PCA
        assert read(L1 / 'validation/s1_receipt.json')['pca'] == L1_PCA
    if role == 'eval':
        assert (ROOT / 'model_staging/l1_stage_receipt.json').is_file()
        if checkpoint:
            assert (ROOT / checkpoint).is_file(), checkpoint


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--role', choices=['fit', 'export', 'eval'], required=True)
    ap.add_argument('--checkpoint')
    a = ap.parse_args()
    for attempt in range(4):
        try:
            check(a.role, a.checkpoint); print('NODE_CHECK_OK', a.role); return
        except (AssertionError, FileNotFoundError, RuntimeError) as e:
            if attempt == 3:
                raise SystemExit(f'node check failed: {e!r}')
            time.sleep(10)


if __name__ == '__main__':
    main()
