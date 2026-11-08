#!/usr/bin/env python3
"""Independent export audit + index of the L1b fits (CPU only, 2 threads; no GPU).

  python rebuttal/runs/l1b_lowrank_maps_20261107/l1b_export_index.py --stage {s1,s2} --subset {43,44} --domain d

Same equations and the same acceptance rule as L1's export_index.py after Amendment A2 (its compare() and gamma()
are imported unchanged): every trained tensor is recomputed in FP64 on CPU from the FP32 parameters in resume.pt,
x64; S is the same composition on absolute values; g = gamma_n of the FP32 inner dimensions; every element must
satisfy |export - x64| <= g*S*(1 + 2^-8) + 2^-8*|x64| and at most 1% of elements may differ from bf16(x64).

  mapsdelta_r<r>  fc' = [F_i (I + 2 B_i A_i)]   S = |F_i| (I + 2 |B_i||A_i|)   n = 2560 + r
  maps_r<r>       fc' = [F_i (B_i A_i)]          S = |F_i| (|B_i||A_i|)          n = 2560 + r   (= L1's maps_r128 rule)
  body_r<r>       W'  = W + 2 B A                S = |W| + 2 |B||A|              n = r + 2      (= L1's body rule)

The pre-registered rule for mapsdelta uses gamma_{2560+r} (as specified). Note: merged() computes
fl(F_i fl(I + fl(2 fl(B_i A_i)))); the add of the identity rounds the diagonal once more, so the strictly rigorous
bound is gamma_{2561+r} |F|(I + 2|B||A|) (the BF16 unit roundoff is 2^-8, so A2's tolerance has no spare factor). The
two differ by one unit roundoff on S (relative 1/(2561+r) < 0.04 %); the actual FP32 error is orders of magnitude
below either. The index records the verdict and worst error/tolerance ratio under BOTH (`rigorous_gamma_2561_plus_r`);
the decision uses the pre-registered gamma_{2560+r}. An export failing only the pre-registered bound but passing the
rigorous one is reported for the reviewer's written decision (README section 6, G3).
Checks: summary complete (512 updates or N/8 for stage 2, finite gradients), resume.pt contract == summary contract,
trainable tensors exactly the kind's (names, shapes, count), export keys == base draft keys, export config == draft
config, every frozen tensor bit-identical to the base draft. Writes fits_index/<run>.json with the export SHA-256 that
l1b_audit_evals.py binds into each evaluation release.
"""
import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1b import (ROOT, KIND_PARAMS, DELTA_KINDS, PCA_KINDS, read, sha, write, guard, verify_pins, load_l1,  # noqa: E402
                        parse_run)

DRAFT = ROOT / 'model_staging/dflash_qwen3_4b/draft'
BODY_MODULES = 35   # 5 layers x q/k/v/o/gate/up/down


def l1_rule():
    verify_pins(('l1_node',))
    return load_l1('export_index', 'l1_export_index')   # compare(), gamma(): L1 Amendment A2, unchanged


def fc_check(kind, base, params, rule):
    """FP64 recomputation x64 of the merged fc.weight of a maps kind and its FP32 error bound g*S (same shape)."""
    import torch
    f = base['fc.weight'].double()
    pieces, bounds = [], []
    for i, fi in enumerate(f.chunk(5, 1)):
        b, a = params[f'fc.B.{i}'], params[f'fc.A.{i}']
        r = a.shape[0]
        assert a.shape == (r, 2560) and b.shape == (2560, r)
        fb, fab = fi @ b, fi.abs() @ b.abs()
        if kind in DELTA_KINDS:
            pieces.append(fi + 2.0 * (fb @ a)); bounds.append(rule.gamma(2560 + r) * (fi.abs() + 2.0 * (fab @ a.abs())))
        else:
            pieces.append(fb @ a); bounds.append(rule.gamma(2560 + r) * (fab @ a.abs()))
    return torch.cat(pieces, 1), torch.cat(bounds, 1)


def audit(run, rule):
    import torch
    from safetensors.torch import load_file
    folder = PKG / 'fits' / run
    d, subset, kind, lr, n = parse_run(run)
    s = read(folder / 'summary.json')
    updates = 512 if n is None else n // 8
    assert s['complete'] and not s['preflight'] and s['updates'] == updates and s['finite_gradients']
    state = torch.load(folder / 'resume.pt', weights_only=False, map_location='cpu', mmap=True)
    assert state['contract'] == s['contract'] and state['step'] == updates
    params = {k: v.double() for k, v in state['parameters'].items()}
    assert sum(v.numel() for v in params.values()) == s['trainable_parameters'] == KIND_PARAMS[kind]
    base = load_file(str(DRAFT / 'model.safetensors')); export = load_file(str(folder / 'export/model.safetensors'))
    assert base.keys() == export.keys()
    assert read(DRAFT / 'config.json') == read(folder / 'export/config.json')
    changed, checks, ok, info = set(), {}, True, {}
    if kind in DELTA_KINDS or kind in PCA_KINDS:
        assert set(params) == {f'fc.{m}.{i}' for m in 'AB' for i in range(5)}, sorted(params)
        x64, bound = fc_check(kind, base, params, rule)
        good, checks['fc.weight'] = rule.compare(export['fc.weight'], x64, bound); ok &= good
        changed.add('fc.weight')
        if kind in DELTA_KINDS:   # informational: the strictly rigorous bound (one more rounding: the identity add)
            r = params['fc.A.0'].shape[0]
            info['rigorous_gamma_2561_plus_r'] = rule.compare(export['fc.weight'], x64, bound * (rule.gamma(2561 + r) / rule.gamma(2560 + r)))[1]
        info['max_abs_B'] = max(float(params[f'fc.B.{i}'].abs().max()) for i in range(5))
    elif kind.startswith('body_r'):
        rank = int(kind.rsplit('_r', 1)[1])
        for key, a in params.items():
            if '.lora_A.default.weight' not in key:
                continue
            mod = key.split('.lora_A.default.weight')[0]; b = params[mod + '.lora_B.default.weight']; target = mod + '.weight'
            assert a.shape[0] == b.shape[1] == rank
            good, checks[target] = rule.compare(export[target], base[target].double() + 2.0 * (b @ a),
                                                rule.gamma(rank + 2) * (base[target].double().abs() + 2.0 * (b.abs() @ a.abs())))
            ok &= good; changed.add(target)
        assert len(changed) == BODY_MODULES
    else:
        raise SystemExit(f'kind {kind} is not an L1b fit kind')
    frozen = [k for k in base if k not in changed]
    assert all(torch.equal(base[k], export[k]) for k in frozen), 'frozen export tensor changed'
    assert all(torch.isfinite(v).all() for v in params.values())
    return dict(passed=bool(ok), run=run, kind=kind, lr=lr, n=n, subset=subset, domain=d, contract=s['contract'],
                export_sha256=sha(folder / 'export/model.safetensors'), export_keys=len(export),
                trainable_parameters=s['trainable_parameters'], training_seconds=s['training_seconds'],
                training_gpu_hours=s['training_gpu_hours'], final_loss=s['history'][-1]['loss'] if s['history'] else None,
                frozen_tensors_exact=len(frozen), trained_tensors=len(changed),
                worst=max((c['mismatch_fraction'] for c in checks.values()), default=0.0),
                worst_err_over_tol=max((c['max_err_over_tol'] for c in checks.values()), default=0.0),
                audit_rule='L1 A2 fp32 forward-error bound', **info)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['s1', 's2'], required=True)
    ap.add_argument('--subset', type=int, choices=[43, 44], required=True); ap.add_argument('--domain', required=True)
    a = ap.parse_args()
    guard('fit_sweep_authorized' if (a.stage, a.subset) == ('s1', 43) else 'fit_final_authorized' if a.stage == 's1' else 's2_fit_authorized')
    import torch
    torch.set_num_threads(2)
    rule = l1_rule()
    pattern = f'4b_{a.domain}_subset{a.subset}_*'
    runs = sorted(p.name for p in (PKG / 'fits').glob(pattern) if (parse_run(p.name)[4] is None) == (a.stage == 's1'))
    for run in runs:
        dest = PKG / 'fits_index' / f'{run}.json'
        if dest.exists():
            continue
        if not (PKG / 'fits' / run / 'summary.json').exists():
            write(dest.with_suffix('.missing.json'), dict(run=run, passed=False, reason='no completed summary (diverged or failed fit)'))
            continue
        row = audit(run, rule)
        write(dest, row)
        print(run, 'PASS' if row['passed'] else 'FAIL', row['worst'], row['worst_err_over_tol'], flush=True)


if __name__ == '__main__':
    main()
