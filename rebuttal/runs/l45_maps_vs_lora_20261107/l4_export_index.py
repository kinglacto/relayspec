#!/usr/bin/env python3
"""Independent export audit + index of the L4 fits (CPU only, 2 threads; no GPU). Run on node08 by a 2-CPU job.

  python rebuttal/runs/l45_maps_vs_lora_20261107/l4_export_index.py [--domain d] [--runs r1,r2,...]

Same equations and tolerance as L1's export_index.py (its compare() is imported unchanged; the paper's full-fit export
audit generalized to the L1 kinds), computed in FP64 on CPU:
  maps_full fc' = [F_1 A_1, ..., F_5 A_5]   maps_r128 fc' = [F_i (B_i A_i)]   body_rN  W' = W + (alpha/r) B A, alpha/r = 2
Only the update count differs from L1's audit: a fit on N examples has N/8 updates (summary, resume.pt step).
Checks: summary complete, updates = N/8, finite gradients, recipe.examples = N, resume.pt contract == summary contract,
trainable parameter count, export keys and config equal to the base draft, frozen tensors bit-identical, trained
tensors equal to the BF16 cast of the FP64 recomputation up to BF16 rounding (<= 1 % of elements) and, for every
element, within L1's FP32 forward-error bound (L1 README Amendment A2, adopted here as Amendment A2).
Writes fits_index/<run>.json with the export SHA-256 that audit_evals.py binds into each L4 evaluation release.
"""
import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l45 import ROOT, KIND_PARAMS, read, sha, write, verify_l1, guard, load_l1  # noqa: E402

DRAFT = ROOT / 'model_staging/dflash_qwen3_4b/draft'


def parse(run):
    """4b_<d>_subset43_<kind>_lr<tag>_n<N> -> (domain, kind, lr tag, N)."""
    d = run.split('_')[1]
    rest = run.split('_subset', 1)[1].split('_', 1)[1]
    kind, tail = rest.rsplit('_lr', 1)
    tag, n = tail.rsplit('_n', 1)
    return d, kind, tag, int(n)


def audit(run, compare, gamma):
    import torch
    from safetensors.torch import load_file
    folder = PKG / 'fits' / run
    d, kind, tag, n = parse(run)
    s = read(folder / 'summary.json')
    assert s['complete'] and not s['preflight'] and s['updates'] == n // 8 and s['finite_gradients']
    assert s['recipe']['examples'] == n and s['recipe']['epochs'] == 1 and s['recipe']['global_batch'] == 8
    state = torch.load(folder / 'resume.pt', weights_only=False, map_location='cpu', mmap=True)
    assert state['contract'] == s['contract'] and state['step'] == n // 8
    assert state['subset_manifest']['presentations'] == n
    params = {k: v.double() for k, v in state['parameters'].items()}
    assert sum(v.numel() for v in params.values()) == s['trainable_parameters'] == KIND_PARAMS[kind]
    base = load_file(str(DRAFT / 'model.safetensors')); export = load_file(str(folder / 'export/model.safetensors'))
    assert base.keys() == export.keys()
    assert read(DRAFT / 'config.json') == read(folder / 'export/config.json')
    changed, checks, ok = set(), {}, True
    if kind.startswith('maps_'):
        f = base['fc.weight'].double()
        pieces, bounds = [], []
        for i, fi in enumerate(f.chunk(5, 1)):
            if kind != 'maps_r128':
                w = params[f'fc.A.{i}']; wabs = w.abs(); n_in = fi.shape[1]
            else:
                b, a_ = params[f'fc.B.{i}'], params[f'fc.A.{i}']; w = b @ a_; wabs = b.abs() @ a_.abs(); n_in = fi.shape[1] + b.shape[1]
            pieces.append(fi @ w); bounds.append(gamma(n_in) * (fi.abs() @ wabs))
        good, checks['fc.weight'] = compare(export['fc.weight'], torch.cat(pieces, 1), torch.cat(bounds, 1)); ok &= good
        changed.add('fc.weight')
    if kind.startswith('body_r'):
        rank = int(kind.rsplit('_r', 1)[1])
        for key, a in params.items():
            if '.lora_A.default.weight' not in key:
                continue
            mod = key.split('.lora_A.default.weight')[0]; b = params[mod + '.lora_B.default.weight']; target = mod + '.weight'
            assert a.shape[0] == b.shape[1] == rank
            good, checks[target] = compare(export[target], base[target].double() + 2.0 * (b @ a),
                                           gamma(rank + 2) * (base[target].double().abs() + 2.0 * (b.abs() @ a.abs())))
            ok &= good; changed.add(target)
        assert len(changed) == 35
    frozen = [k for k in base if k not in changed]
    assert all(torch.equal(base[k], export[k]) for k in frozen), 'frozen export tensor changed'
    assert all(torch.isfinite(v).all() for v in params.values())
    return dict(passed=bool(ok), run=run, domain=d, kind=kind, lr=tag, n=n, contract=s['contract'],
                export_sha256=sha(folder / 'export/model.safetensors'), export_keys=len(export),
                trainable_parameters=s['trainable_parameters'], training_seconds=s['training_seconds'],
                updates=s['updates'], final_loss=s['history'][-1]['loss'] if s['history'] else None,
                frozen_tensors_exact=len(frozen), trained_tensors=len(changed),
                worst=max((c['mismatch_fraction'] for c in checks.values()), default=0.0),
                worst_err_over_tol=max((c['max_err_over_tol'] for c in checks.values()), default=0.0),
                v1_one_ulp_rule=all(c['v1_one_ulp_rule'] for c in checks.values()), audit_rule='A2 fp32 forward-error bound')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--domain'); ap.add_argument('--runs')
    a = ap.parse_args()
    guard('fit_authorized')
    verify_l1(local=False)
    l1x = load_l1('export_index', 'l1_export_index'); compare, gamma = l1x.compare, l1x.gamma   # L1's comparison (unchanged)
    import torch
    torch.set_num_threads(2)
    runs = a.runs.split(',') if a.runs else sorted(p.name for p in (PKG / 'fits').glob(f'4b_{a.domain or "*"}_subset43_*_n*'))
    for run in runs:
        dest = PKG / 'fits_index' / f'{run}.json'
        if dest.exists():
            continue
        if not (PKG / 'fits' / run / 'summary.json').exists():
            write(dest.with_suffix('.missing.json'), dict(run=run, passed=False, reason='no completed summary (diverged or failed fit)'))
            continue
        row = audit(run, compare, gamma); write(dest, row)
        print(run, 'PASS' if row['passed'] else 'FAIL', row['worst'], flush=True)


if __name__ == '__main__':
    main()
