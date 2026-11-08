#!/usr/bin/env python3
"""Independent export audit + index of fitted checkpoints (CPU only, 2 threads; no GPU).

  python rebuttal/runs/l1_lora_sweep_20261107/export_index.py --subset {43,44} [--domain d] [--runs r1,r2,...]

Same equations as the paper's full-fit export audit (experiments/paper_expansion_20260919/validation/ops/
audit_full_exports.py), generalized to the L1-L3 kinds and computed in FP64 on CPU:
  maps_full            fc' = [F_1 A_1, ..., F_5 A_5]            maps_r128 fc' = [F_i (B_i A_i)]
  fusion_delta         fc' = F + delta                           body_rN   W' = W + (alpha/r) B A, alpha/r = 2
  mapsfull_body_r128   both of the above
Checks: summary complete (512 updates, finite gradients), resume.pt contract == summary contract, export keys ==
base draft keys, export config == draft config, every frozen tensor bit-identical to the base draft, every
trained tensor equal to the BF16 cast of the FP64 recomputation except BF16 rounding-boundary elements (the export
composes in FP32 on GPU): mismatches must be <= 1% of elements and <= 1 BF16 ulp. Writes fits_index/<run>.json
with the export SHA-256 that audit_evals.py binds into each evaluation release.

Amendment A2 (2026-11-07, README): the 1-ulp rule is wrong for elements whose value nearly cancels (an FP32 sum of
2,560 terms has an absolute error of order 2^-24 * sum|terms|, which is many BF16 ulps of a near-zero result). The
mismatch rule is now the deterministic FP32 forward-error bound (Higham, Thm 3.5; holds for any summation order and
FMA, fails under TF32): every element satisfies |export - x64| <= g*S*(1 + 2^-8) + 2^-8*|x64|, where x64 is the FP64
recomputation, S the same composition on absolute values and g = gamma_n of the FP32 inner dimensions. The mismatch
fraction must still be <= 1%. --recheck re-audits runs that already have an index entry and keeps the earlier
entry under 'v1_strict'.

Amendment A3 (2026-11-08, README): if any audited run has LR 3e-3, the a3_fit_sweep/a3_fit_final policy flag is
required instead of fit_sweep/fit_final (A3 jobs pass --runs). The audit itself is unchanged.
"""
import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1 import ROOT, DOMAINS, JOINT, KIND_PARAMS, A3_LRS, read, sha, write  # noqa: E402
import common_l1  # noqa: E402

DRAFT = ROOT / 'model_staging/dflash_qwen3_4b/draft'


def gamma(n):
    u = 2.0 ** -24
    return n * u / (1 - n * u)


def compare(got, expected64, bound64):
    """bound64: g * S (FP32 forward-error bound of the composition, FP64, same shape)."""
    import torch
    exp = expected64.to(torch.bfloat16)
    assert got.shape == exp.shape == bound64.shape and got.dtype == torch.bfloat16 and torch.isfinite(got).all()
    diff = got != exp
    frac = float(diff.float().mean())
    err = (got.double() - expected64).abs()
    tol = bound64 * (1 + 2 ** -8) + 2 ** -8 * expected64.abs()
    within = bool((err <= tol).all())
    if diff.any():
        g, e = got[diff].double(), exp[diff].double()
        rel = ((g - e).abs() / torch.maximum(g.abs(), e.abs()).clamp_min(1e-30)).max().item()
    else:
        rel = 0.0
    ok = frac <= 0.01 and within
    return ok, dict(mismatch_fraction=frac, within_fp32_bound=within, max_err_over_tol=float((err / tol.clamp_min(1e-300)).max()),
                    max_rel_error_of_mismatches=rel, v1_one_ulp_rule=bool(frac <= 0.01 and rel <= 2 ** -7 + 1e-12))


def audit(run):
    import torch
    from safetensors.torch import load_file
    folder = PKG / 'fits' / run
    s = read(folder / 'summary.json')
    assert s['complete'] and not s['preflight'] and s['updates'] == 512 and s['finite_gradients']
    state = torch.load(folder / 'resume.pt', weights_only=False, map_location='cpu', mmap=True)
    assert state['contract'] == s['contract'] and state['step'] == 512
    params = {k: v.double() for k, v in state['parameters'].items()}
    kind = run.split('_subset', 1)[1].split('_', 1)[1].rsplit('_lr', 1)[0]
    assert sum(v.numel() for v in params.values()) == s['trainable_parameters'] == KIND_PARAMS[kind]
    base = load_file(str(DRAFT / 'model.safetensors')); export = load_file(str(folder / 'export/model.safetensors'))
    assert base.keys() == export.keys()
    assert read(DRAFT / 'config.json') == read(folder / 'export/config.json')
    changed, checks, ok = set(), {}, True
    if kind.startswith('maps_') or kind == JOINT:
        f = base['fc.weight'].double()
        pieces = []
        bounds = []
        for i, fi in enumerate(f.chunk(5, 1)):
            if kind != 'maps_r128':
                w = params[f'fc.A.{i}']; wabs = w.abs(); n = fi.shape[1]
            else:   # merged(): F_i @ (B_i @ A_i), two FP32 products
                b, a_ = params[f'fc.B.{i}'], params[f'fc.A.{i}']; w = b @ a_; wabs = b.abs() @ a_.abs(); n = fi.shape[1] + b.shape[1]
            pieces.append(fi @ w); bounds.append(gamma(n) * (fi.abs() @ wabs))
        good, checks['fc.weight'] = compare(export['fc.weight'], torch.cat(pieces, 1), torch.cat(bounds, 1)); ok &= good
        changed.add('fc.weight')
    if kind == 'fusion_delta':
        x = base['fc.weight'].double() + params['fc.delta']
        good, checks['fc.weight'] = compare(export['fc.weight'], x, gamma(1) * (base['fc.weight'].double().abs() + params['fc.delta'].abs()))
        ok &= good
        changed.add('fc.weight')
    if kind.startswith('body_r') or kind == JOINT:
        rank = int(kind.rsplit('_r', 1)[1])
        for key, a in params.items():
            if '.lora_A.default.weight' not in key:
                continue
            mod = key.split('.lora_A.default.weight')[0]; b = params[mod + '.lora_B.default.weight']; target = mod + '.weight'
            assert a.shape[0] == b.shape[1] == rank
            # PEFT: W.float() + (B @ A) * scaling in FP32 -> rank products + one multiply + one add
            good, checks[target] = compare(export[target], base[target].double() + 2.0 * (b @ a),
                                           gamma(rank + 2) * (base[target].double().abs() + 2.0 * (b.abs() @ a.abs())))
            ok &= good; changed.add(target)
        assert len([k for k in changed if k != 'fc.weight']) == 35
    frozen = [k for k in base if k not in changed]
    assert all(torch.equal(base[k], export[k]) for k in frozen), 'frozen export tensor changed'
    assert all(torch.isfinite(v).all() for v in params.values())
    lr = run.rsplit('_lr', 1)[1]
    return dict(passed=bool(ok), run=run, kind=kind, lr=lr, contract=s['contract'],
                export_sha256=sha(folder / 'export/model.safetensors'), export_keys=len(export),
                trainable_parameters=s['trainable_parameters'], training_seconds=s['training_seconds'],
                final_loss=s['history'][-1]['loss'] if s['history'] else None,
                frozen_tensors_exact=len(frozen), trained_tensors=len(changed),
                worst=max((c['mismatch_fraction'] for c in checks.values()), default=0.0),
                worst_err_over_tol=max((c['max_err_over_tol'] for c in checks.values()), default=0.0),
                v1_one_ulp_rule=all(c['v1_one_ulp_rule'] for c in checks.values()), audit_rule='A2 fp32 forward-error bound')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--subset', type=int, required=True)
    ap.add_argument('--domain', choices=DOMAINS); ap.add_argument('--runs'); ap.add_argument('--recheck', action='store_true')
    a = ap.parse_args()
    runs = a.runs.split(',') if a.runs else sorted(p.name for p in (PKG / 'fits').glob(f'4b_{a.domain or "*"}_subset{a.subset}_*'))
    a3 = any(r.rsplit('_lr', 1)[1] in A3_LRS for r in runs)
    common_l1.guard(('a3_' if a3 else '') + ('fit_sweep_authorized' if a.subset == 43 else 'fit_final_authorized'))
    import torch
    torch.set_num_threads(2)
    for run in runs:
        dest = PKG / 'fits_index' / f'{run}.json'
        prior = read(dest) if dest.exists() else None
        if prior is not None and (not a.recheck or prior.get('audit_rule')):
            continue
        if not (PKG / 'fits' / run / 'summary.json').exists():
            write(dest.with_suffix('.missing.json'), dict(run=run, passed=False, reason='no completed summary (diverged or failed fit)'))
            continue
        row = audit(run)
        if prior is not None:
            row['v1_strict'] = prior
        write(dest, row)
        print(run, 'PASS' if row['passed'] else 'FAIL', row['worst'], row['worst_err_over_tol'], flush=True)


if __name__ == '__main__':
    main()
