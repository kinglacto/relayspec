#!/usr/bin/env python3
"""Widened PCA bases for the factorized maps maps_r384 / maps_r768 (stage 1, README deviation D1). 1 GPU (pca.py
accumulates the moments on CUDA), ~1 minute (L1's identical job 58664 took 51 s).

  python rebuttal/runs/l1b_lowrank_maps_20261107/l1b_pca.py

Why: the paper's maps_r<r> kind initializes B_i = Q_i[:, :r], A_i = Q_i[:, :r]^T from the per-stream PCA basis file,
which the paper's experiments/dflash_five_ba32_20260912/pca.py writes with only the top-128 eigenvectors
(`basis=Q[:,:,-128:].flip(-1)`; L1's S1 files are 6,657,9xx bytes = 5 x 2560 x 128 FP32 + eigenvalues, checked
read-only on node08). MapProjection slices bases['basis'][i][:, :rank], so ranks 384/768 need more columns.

Minimal faithful fix: run the UNCHANGED pca.py (SHA-256 pinned by L1's pinned.py, group 'pca') with ONE AST
substitution: its two int literals 128 (line 11: the top-k slice `-128:` and the orthogonality check `eye(128)`)
become the name PCA_TOPK = 768 (the largest pre-registered rank). Back-substituting 128 gives the original AST
(l1b_tests.py T5). Everything else is pca.py's own code: the same S1 subset-43 features of each target (symlinks in
L1's manifest order, exactly as L1's s1_pca.py makes them), the same three response positions, the same uncentered
FP64 second moment, torch.linalg.eigh, descending order, FP32 cast, its own orthogonality assertion and validation
record. Only five_ba32's common.R is pointed at this package's s1/pca_root (as L1 did).

Reproducibility check written to s1/pca_compare.json (gate G1, l1b_audit_pca.py): the eigenvalues and the first 128
columns of every new basis are compared with L1's audited 128-column files (expected: bit-identical, because the
same code sums the same features in the same order on the same GPU type).
"""
import ast
import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1b import (ROOT, L1, DOMAINS, SWEEP_SUBSET, PCA_ROOT, PCA_TOPK, L1_MANIFEST, L1_PCA, digest, read, sha, write,  # noqa: E402
                        guard, verify_pins, load_l1)

FIVE = ROOT / 'experiments/dflash_five_ba32_20260912'
PCA_PY = FIVE / 'pca.py'
TOPK_LINES = [11, 11]
L1_PCA_ROOT = L1 / 's1/pca_root'


class _TopK(ast.NodeTransformer):
    def __init__(self):
        self.lines = []

    def visit_Constant(self, node):
        if type(node.value) is int and node.value == 128:
            self.lines.append(node.lineno)
            return ast.copy_location(ast.Name(id='PCA_TOPK', ctx=ast.Load()), node)
        return node


def transformed_tree(source=None):
    source = PCA_PY.read_text() if source is None else source
    original = ast.parse(source)
    t = _TopK()
    new = ast.fix_missing_locations(t.visit(ast.parse(source)))
    assert sorted(t.lines) == TOPK_LINES, f'unexpected 128 literals at {t.lines}'
    return original, new


def link_features():
    """features/<d>/<NNNNN>.pt -> the S1 feature file of item k of L1's subset-43 manifest (L1 s1_pca.py, unchanged rule)."""
    for d in DOMAINS:
        m = read(L1 / f'manifests/4b_{d}_subset{SWEEP_SUBSET}.json')
        assert m['contract'] == L1_MANIFEST[(d, SWEEP_SUBSET)] == digest({k: v for k, v in m.items() if k != 'contract'})
        assert len(m['items']) == 4096
        out = PCA_ROOT / 'features' / d
        out.mkdir(parents=True, exist_ok=True)
        for k, it in enumerate(m['items']):
            link = out / f'{k:05d}.pt'
            if link.is_symlink() or link.exists():
                assert os.readlink(link) == it['path'], link
            else:
                link.symlink_to(it['path'])
            # identical target to L1's own symlink (L1 s1/pca_root/features)
            assert os.readlink(L1_PCA_ROOT / 'features' / d / f'{k:05d}.pt') == it['path']


def compare():
    import torch
    out = {}
    for d in DOMAINS:
        new_f, old_f = PCA_ROOT / 'setup' / f'{d}_pca.pt', L1_PCA_ROOT / 'setup' / f'{d}_pca.pt'
        assert sha(old_f) == L1_PCA[f'l1/pca/{d}_pca.pt'], 'L1 PCA file differs from its audited hash'
        new, old = torch.load(new_f, weights_only=True), torch.load(old_f, weights_only=True)
        nb, ob = new['basis'], old['basis']
        head = nb[:, :, :ob.shape[2]]
        cos = (head * ob).sum(1).abs()        # per-column |cosine| (unit columns)
        out[d] = dict(sha256=sha(new_f), basis_shape=list(nb.shape), basis_dtype=str(nb.dtype), l1_basis_shape=list(ob.shape),
                      eigenvalues_identical=bool(torch.equal(new['eigenvalues'], old['eigenvalues'])),
                      eigenvalues_max_rel_diff=float(((new['eigenvalues'] - old['eigenvalues']).abs()
                                                      / old['eigenvalues'].abs().clamp_min(1e-300)).max()),
                      first128_identical=bool(torch.equal(head, ob)), first128_max_abs_diff=float((head - ob).abs().max()),
                      first128_min_abs_cosine=float(cos.min()),
                      orthogonality_error=float((nb.transpose(1, 2) @ nb - torch.eye(nb.shape[2])).abs().max()),
                      validation=read(PCA_ROOT / 'validation' / f'{d}_pca.json') | {'files': None})
    return out


def main():
    guard('pca_authorized')
    verify_pins(('l1_node',))
    l1_pinned = load_l1('pinned', 'l1_pinned')
    l1_pinned.verify('pca')                       # pca.py + five_ba32 common.py = the paper's (L1 pins)
    link_features()
    (PCA_ROOT / 'setup').mkdir(parents=True, exist_ok=True)
    (PCA_ROOT / 'validation').mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('SD_DOMAIN', 'math')    # five_ba32/common.py default; pca.py loops all three domains
    sys.path.insert(0, str(FIVE))
    sys.modules.pop('common', None)
    import common as five_common
    assert Path(five_common.__file__).resolve() == (FIVE / 'common.py').resolve()
    five_common.R = PCA_ROOT
    _, tree = transformed_tree()
    namespace = dict(__name__='__main__', __file__=str(PCA_PY), PCA_TOPK=PCA_TOPK)
    exec(compile(tree, str(PCA_PY), 'exec'), namespace)
    result = dict(topk=PCA_TOPK, pca_py_sha256=sha(PCA_PY), slurm_job=os.environ.get('SLURM_JOB_ID'), domains=compare())
    write(PKG / 's1/pca_compare.json', result)
    print({d: (v['basis_shape'], v['eigenvalues_identical'], v['first128_identical']) for d, v in result['domains'].items()})
    print('PCA_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
