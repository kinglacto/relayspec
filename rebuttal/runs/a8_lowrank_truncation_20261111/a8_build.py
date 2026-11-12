#!/usr/bin/env python3
"""A8 build (README section 2): rank-k truncations of the learned fc update, written as new drafter exports.

  python a8_build.py [--selftest DIR]     (cluster: node08 CPU job; guard flag build_authorized)

For each fit: F = base fc.weight, M = exported fc.weight (BF16), dM = M - F in FP64, thin SVD, and for every k in RANKS
new fc = BF16(F + U_k S_k V_k^T). The new export = the original with only fc.weight replaced (all other tensors,
dtypes, shapes and the file metadata preserved, verified by re-reading). Never overwrites: an existing output is
verified, not rewritten. Writes exports/manifest.json in the node package and a copy under HOME_PKG.
"""
import argparse
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_a8 as C  # noqa: E402


def load_all(path):
    with safe_open(str(path), 'pt') as f:
        return {k: f.get_tensor(k) for k in f.keys()}, f.metadata()


def bits(t):
    return t.contiguous().view(torch.int16) if t.dtype in (torch.bfloat16, torch.float16) else t


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(bits(a), bits(b))


def verify_written(path, original, meta, fc_new):
    got, got_meta = load_all(path)
    assert set(got) == set(original), 'key set differs'
    assert (got_meta or {}) == (meta or {}), 'metadata differs'
    for k, t in original.items():
        if k == 'fc.weight':
            assert same(got[k], fc_new), 'fc.weight is not the intended tensor'
        else:
            assert same(got[k], t), f'{k} not bit-identical'
    return True


def process(run, original_path, base_fc, out_path_fn, ranks, original_sha=None):
    rec = dict(run=run, original=str(original_path))
    rec['original_sha256'] = C.sha(original_path)
    if original_sha is not None:
        assert rec['original_sha256'] == original_sha, f'{run}: original export sha mismatch'
    tensors, meta = load_all(original_path)
    M16 = tensors['fc.weight']
    assert M16.dtype == torch.bfloat16 and M16.shape == base_fc.shape, (M16.dtype, M16.shape)
    F = base_fc.double()
    M = M16.double()
    dM = M - F
    U, S, Vh = torch.linalg.svd(dM, full_matrices=False)
    e = S ** 2
    tot = float(e.sum())
    rec['update_fro'] = float(dM.norm())
    rec['update_rel_to_F'] = float(dM.norm() / F.norm())
    rec['singular_values'] = [float(x) for x in S]
    full = (F + (U * S) @ Vh).to(torch.bfloat16)
    rec['fullrank_reconstruction_bitexact'] = bool(same(full, M16))
    mis = bits(full) != bits(M16)
    rec['fullrank_reconstruction_mismatches'] = int(mis.sum())
    # Amendment B1 (README): a mismatch is accepted only where it is FP64 SVD round-off, i.e. |BF16 recon - M| <=
    # 1e-12 * max|dM| (seen: one element with M = 0 exactly, where the reconstruction gives 5e-17).
    rec['fullrank_reconstruction_mismatch_absmax'] = float((full.double() - M)[mis].abs().max()) if mis.any() else 0.0
    rec['fullrank_reconstruction_ok'] = rec['fullrank_reconstruction_mismatch_absmax'] <= 1e-12 * float(dM.abs().max())
    assert rec['fullrank_reconstruction_ok'], f'{run}: full-rank reconstruction differs from M beyond round-off'
    rec['ranks'] = {}
    for k in ranks:
        dMk = (U[:, :k] * S[:k]) @ Vh[:k]
        fc_new = (F + dMk).to(torch.bfloat16)
        r = dict(k=k, params=k * (base_fc.shape[0] + base_fc.shape[1]), full_params=base_fc.numel(),
                 rel_fro_err=float((max(tot - float(e[:k].sum()), 0.0) / tot) ** 0.5),
                 rel_fro_err_direct=float((dM - dMk).norm() / dM.norm()),
                 rel_fro_err_after_bf16=float(((fc_new.double() - F) - dM).norm() / dM.norm()),
                 energy_kept=float(e[:k].sum() / tot))
        out = Path(out_path_fn(run, k))
        if out.exists():
            r['preexisting'] = True
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            new = dict(tensors)
            new['fc.weight'] = fc_new.contiguous()
            tmp = out.with_name(out.name + '.partial')
            assert not tmp.exists(), f'{tmp} exists'
            save_file(new, str(tmp), metadata=meta)
            os.rename(tmp, out)
        r['verified'] = verify_written(out, tensors, meta, fc_new)
        r['path'] = str(out)
        r['sha256'] = C.sha(out)
        rec['ranks'][str(k)] = r
        print(run, k, 'rel_err', round(r['rel_fro_err'], 4), 'bf16', round(r['rel_fro_err_after_bf16'], 4), flush=True)
    return rec, tensors


def selftest(d):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=False)
    g = torch.Generator().manual_seed(0)
    base_fc = (torch.randn(64, 320, generator=g) * 0.05).to(torch.bfloat16)
    low = torch.randn(64, 6, generator=g, dtype=torch.float64) @ torch.randn(6, 320, generator=g, dtype=torch.float64)
    m = (base_fc.double() + 0.01 * low + 1e-4 * torch.randn(64, 320, generator=g, dtype=torch.float64)).to(torch.bfloat16)
    other = dict(**{'layers.0.w': torch.randn(8, 8, generator=g).to(torch.bfloat16), 'norm.weight': torch.ones(8),
                    'idx': torch.arange(5)})
    save_file(dict(other, **{'fc.weight': base_fc}), str(d / 'base.safetensors'), metadata={'format': 'pt'})
    save_file(dict(other, **{'fc.weight': m}), str(d / 'orig.safetensors'), metadata={'format': 'pt'})
    rec, _ = process('selftest', d / 'orig.safetensors', base_fc, lambda run, k: d / f'k{k}' / 'model.safetensors', [2, 6, 32])
    assert rec['ranks']['6']['rel_fro_err'] < 0.05 < rec['ranks']['2']['rel_fro_err']
    assert abs(rec['ranks']['2']['rel_fro_err'] - rec['ranks']['2']['rel_fro_err_direct']) < 1e-9
    # rerun: existing outputs are verified, not rewritten
    rec2, _ = process('selftest', d / 'orig.safetensors', base_fc, lambda run, k: d / f'k{k}' / 'model.safetensors', [2, 6, 32])
    assert all(rec2['ranks'][k]['preexisting'] and rec2['ranks'][k]['sha256'] == rec['ranks'][k]['sha256'] for k in rec['ranks'])
    # corruption is caught
    t, meta = load_all(d / 'k6' / 'model.safetensors')
    t['layers.0.w'] = t['layers.0.w'].clone()
    t['layers.0.w'][0, 0] += 1
    save_file(t, str(d / 'bad.safetensors'), metadata=meta)
    orig, ometa = load_all(d / 'orig.safetensors')
    try:
        verify_written(d / 'bad.safetensors', orig, ometa, t['fc.weight'])
        raise SystemExit('SELFTEST FAILED: corruption not caught')
    except AssertionError:
        pass
    print('SELFTEST_OK', {k: round(v['rel_fro_err'], 4) for k, v in rec['ranks'].items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--selftest')
    a = p.parse_args()
    if a.selftest:
        return selftest(a.selftest)
    C.guard('build_authorized')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '2')))
    base_path = C.NODE_ROOT / C.BASE_DRAFT
    base, _ = load_all(base_path)
    base_fc = base['fc.weight']
    assert base_fc.shape == (C.D_OUT, C.D_IN)
    manifest = dict(base=str(base_path), base_sha256=C.sha(base_path), ranks=C.RANKS, fits={},
                    slurm_job=os.environ.get('SLURM_JOB_ID'))
    for (arm, dom), run in C.RUNS.items():
        rec, tensors = process(run, C.original_export(run), base_fc, C.truncated_export, C.RANKS, C.ORIGINAL_SHA[run])
        rec.update(arm=arm, domain=dom)
        rec['nonfc_equal_to_base'] = {k: bool(same(tensors[k], base[k])) if k in base else None
                                      for k in tensors if k != 'fc.weight'}
        rec['nonfc_all_equal_to_base'] = all(v is True for v in rec['nonfc_equal_to_base'].values())
        rec['keys_equal_to_base'] = set(tensors) == set(base)
        manifest['fits'][run] = rec
        print('DONE', run, 'nonfc==base', rec['nonfc_all_equal_to_base'], flush=True)
    C.write_new(C.NODE_PKG / 'exports' / 'manifest.json', manifest)
    C.write_new(C.HOME_PKG / 'build_manifest.json', manifest)
    print('A8_BUILD_OK', flush=True)


if __name__ == '__main__':
    main()
