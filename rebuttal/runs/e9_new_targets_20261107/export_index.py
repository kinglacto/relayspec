#!/usr/bin/env python3
"""Independent export audit + index of the fitted E9/L8 checkpoints (CPU only, 2 threads; no GPU).

  python rebuttal/runs/e9_new_targets_20261107/export_index.py [--runs r1,r2,...]

The L1 export audit (rebuttal/runs/l1_lora_sweep_20261107/export_index.py, including its Amendment A2 tolerance)
applied to this package's fits/ (run IDs without an LR suffix; kinds maps_full, body_r128 and the optional
fusion_delta / mapsfull_body_r128). FP64 recomputation on CPU:
  maps_full            fc' = [F_1 A_1, ..., F_5 A_5]        fusion_delta  fc' = F + delta
  body_r128            W' = W + (alpha/r) B A, alpha/r = 2   mapsfull_body_r128  both
Checks: summary complete (512 updates, finite gradients), resume.pt contract == summary contract, trainable parameter
count == the pre-registered count, export keys == base draft keys, export config == draft config, every frozen tensor
bit-identical, every trained tensor within the deterministic FP32 forward-error bound
|export - x64| <= g*S*(1 + 2^-8) + 2^-8*|x64| (L1 Amendment A2) with at most 1% of elements differing from the BF16
cast of x64. Writes fits_index/<run>.json with the export SHA-256 that audit_evals.py binds into each release.
"""
import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_e9 import ROOT, JOINT, KIND_PARAMS, read, sha, write  # noqa: E402
import common_e9  # noqa: E402

DRAFT = ROOT / 'model_staging/dflash_qwen3_4b/draft'


def gamma(n):
    u = 2.0 ** -24
    return n * u / (1 - n * u)


def compare(got, expected64, bound64):
    import torch
    exp = expected64.to(torch.bfloat16)
    assert got.shape == exp.shape == bound64.shape and got.dtype == torch.bfloat16 and torch.isfinite(got).all()
    diff = got != exp
    frac = float(diff.float().mean())
    err = (got.double() - expected64).abs()
    tol = bound64 * (1 + 2 ** -8) + 2 ** -8 * expected64.abs()
    within = bool((err <= tol).all())
    return frac <= 0.01 and within, dict(mismatch_fraction=frac, within_fp32_bound=within,
                                         max_err_over_tol=float((err / tol.clamp_min(1e-300)).max()))


def kind_of(run):
    return run.split('_subset', 1)[1].split('_', 1)[1]


def audit(run):
    import torch
    from safetensors.torch import load_file
    folder = PKG / 'fits' / run
    s = read(folder / 'summary.json')
    assert s['complete'] and not s['preflight'] and s['updates'] == 512 and s['finite_gradients']
    assert s['recipe']['lr'] == common_e9.PAPER_LR
    state = torch.load(folder / 'resume.pt', weights_only=False, map_location='cpu', mmap=True)
    assert state['contract'] == s['contract'] and state['step'] == 512
    params = {k: v.double() for k, v in state['parameters'].items()}
    kind = kind_of(run)
    assert sum(v.numel() for v in params.values()) == s['trainable_parameters'] == KIND_PARAMS[kind]
    base = load_file(str(DRAFT / 'model.safetensors')); export = load_file(str(folder / 'export/model.safetensors'))
    assert base.keys() == export.keys()
    assert read(DRAFT / 'config.json') == read(folder / 'export/config.json')
    changed, checks, ok = set(), {}, True
    if kind in ('maps_full', JOINT):
        f = base['fc.weight'].double()
        pieces, bounds = [], []
        for i, fi in enumerate(f.chunk(5, 1)):
            w = params[f'fc.A.{i}']
            pieces.append(fi @ w); bounds.append(gamma(fi.shape[1]) * (fi.abs() @ w.abs()))
        good, checks['fc.weight'] = compare(export['fc.weight'], torch.cat(pieces, 1), torch.cat(bounds, 1)); ok &= good
        changed.add('fc.weight')
    if kind == 'fusion_delta':
        x = base['fc.weight'].double() + params['fc.delta']
        good, checks['fc.weight'] = compare(export['fc.weight'], x, gamma(1) * (base['fc.weight'].double().abs() + params['fc.delta'].abs()))
        ok &= good; changed.add('fc.weight')
    if kind in ('body_r128', JOINT):
        for key, a in params.items():
            if '.lora_A.default.weight' not in key:
                continue
            mod = key.split('.lora_A.default.weight')[0]; b = params[mod + '.lora_B.default.weight']; target = mod + '.weight'
            assert a.shape[0] == b.shape[1] == 128
            good, checks[target] = compare(export[target], base[target].double() + 2.0 * (b @ a),
                                           gamma(128 + 2) * (base[target].double().abs() + 2.0 * (b.abs() @ a.abs())))
            ok &= good; changed.add(target)
        assert len([k for k in changed if k != 'fc.weight']) == 35
    frozen = [k for k in base if k not in changed]
    assert all(torch.equal(base[k], export[k]) for k in frozen), 'frozen export tensor changed'
    assert all(torch.isfinite(v).all() for v in params.values())
    return dict(passed=bool(ok), run=run, kind=kind, contract=s['contract'], export_sha256=sha(folder / 'export/model.safetensors'),
                export_keys=len(export), trainable_parameters=s['trainable_parameters'], training_seconds=s['training_seconds'],
                final_loss=s['history'][-1]['loss'] if s['history'] else None, frozen_tensors_exact=len(frozen),
                trained_tensors=len(changed), worst=max((c['mismatch_fraction'] for c in checks.values()), default=0.0),
                worst_err_over_tol=max((c['max_err_over_tol'] for c in checks.values()), default=0.0),
                audit_rule='L1 A2 fp32 forward-error bound')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runs'); a = ap.parse_args()
    common_e9.guard('fit_authorized')
    import torch
    torch.set_num_threads(2)
    runs = a.runs.split(',') if a.runs else sorted(p.name for p in (PKG / 'fits').glob('4b_*'))
    for run in runs:
        dest = PKG / 'fits_index' / f'{run}.json'
        if dest.exists():
            continue
        if not (PKG / 'fits' / run / 'summary.json').exists():
            write(dest.with_suffix('.missing.json'), dict(run=run, passed=False, reason='no completed summary (diverged or failed fit)'))
            continue
        row = audit(run)
        write(dest, row)
        print(run, 'PASS' if row['passed'] else 'FAIL', row['worst'], row['worst_err_over_tol'], flush=True)


if __name__ == '__main__':
    main()
