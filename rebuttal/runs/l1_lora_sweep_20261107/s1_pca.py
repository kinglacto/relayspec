#!/usr/bin/env python3
"""S1 PCA bases for the maps_r128 arm: the UNCHANGED experiments/dflash_five_ba32_20260912/pca.py (SHA-256 pinned
f558f26d, the script that produced the paper's bases) run on the S1 subset-43 features of each target.

  python rebuttal/runs/l1_lora_sweep_20261107/s1_pca.py            (1 GPU; pca.py moves the moments to CUDA)

Why a recomputation (README deviation D2): maps_r128 initializes B_i A_i from per-stream PCA bases that pca.py
computed on the original seed-42 cohort features (five_ba32/setup/<d>_pca.pt). Those files and the cohort's
features are gone; the math and KiCad cohorts' token sequences are only partly recoverable (3,267/4,096 and
1,848/4,096). The same algorithm (three response positions per example: first/midpoint/last; uncentered FP64
second moment over 4,096 examples = 12,288 positions; top-128 eigenvectors per stream) is applied to the subset-43
training features of the same target. One basis per target, shared by every maps_r128 fit (both subsets, all LRs).
pca.py's own globals are used unchanged; only the module attribute common.R (five_ba32/common.py) is pointed at
s1/pca_root, which holds features/<d>/<NNNNN>.pt symlinks (subset-43 manifest order) to the S1 feature files.
Outputs: s1/pca_root/setup/<d>_pca.pt and s1/pca_root/validation/<d>_pca.json (pca.py's own writes).
"""
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1 import ROOT, DOMAINS, SWEEP_SUBSET, read  # noqa: E402
import common_l1  # noqa: E402
import pinned  # noqa: E402

FIVE = ROOT / 'experiments/dflash_five_ba32_20260912'
PCA_ROOT = PKG / 's1/pca_root'


def main():
    common_l1.guard('s1_authorized')
    pinned.verify('pca')
    for d in DOMAINS:
        m = read(PKG / f'manifests/4b_{d}_subset{SWEEP_SUBSET}.json')
        out = PCA_ROOT / 'features' / d
        out.mkdir(parents=True, exist_ok=True)
        assert len(m['items']) == 4096
        for k, it in enumerate(m['items']):
            link = out / f'{k:05d}.pt'
            if link.is_symlink() or link.exists():
                assert os.readlink(link) == it['path'], link
            else:
                link.symlink_to(it['path'])
    (PCA_ROOT / 'setup').mkdir(parents=True, exist_ok=True)
    (PCA_ROOT / 'validation').mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('SD_DOMAIN', 'math')        # five_ba32/common.py default; pca.py loops all three domains
    sys.path.insert(0, str(FIVE))
    import common as five_common
    assert Path(five_common.__file__).resolve() == (FIVE / 'common.py').resolve()
    five_common.R = PCA_ROOT
    source = (FIVE / 'pca.py').read_text()
    namespace = dict(__name__='__main__', __file__=str(FIVE / 'pca.py'))
    exec(compile(source, str(FIVE / 'pca.py'), 'exec'), namespace)
    for d in DOMAINS:
        assert (PCA_ROOT / 'setup' / f'{d}_pca.pt').is_file()
    print('PCA_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
