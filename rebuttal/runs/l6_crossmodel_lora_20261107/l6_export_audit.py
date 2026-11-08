#!/usr/bin/env python3
"""Independent CPU audit (2 threads, FP64; no GPU) of the least-squares solve and of every L6 fit export.

  python rebuttal/runs/l6_crossmodel_lora_20261107/l6_export_audit.py --target solve [--preflight]
  python rebuttal/runs/l6_crossmodel_lora_20261107/l6_export_audit.py --target fit --arm <arm> [--preflight]

solve: summary complete; contract.json = the paper closed-form contract structure (scope, weight, solver, rtol, tf32,
       streams, widths, code map = pinned paper hashes; only pair/domain/manifest/records differ); five finite maps; the
       folded export equals BF16(F_i W_i) recomputed in FP64 within the FP32 forward-error bound; writes
       solve/.../l6_hashes.json = the lsq binding (interface/export sha256, solve contract) that l6_fit.py recomputes.
fit:   summary complete (3,072 updates, 8,192 examples; preflight: 3 updates), cell = template + rebuttal block of this
       arm, trainable parameters = 36,700,160 LoRA entries only; interface.pt: maps == initial (xavier, bit-exact) or
       maps == float32(closed-form maps) (lsq, bit-exact), fusion == released fc.weight; export/model.safetensors: same
       keys as the released drafter file, every tensor except the 35 LoRA targets and fc.weight bit-identical; each merged
       weight equals base + 2 * B A (alpha/r = 2) in FP64 within the FP32 bound; fc.weight == the loop's own
       export/overrides.safetensors bit-exact and == F_i W_i in FP64 within the bound.
Comparison rule: L1's export_index.compare() (Amendment A2: |export - x64| <= g*S*(1+2^-8) + 2^-8*|x64|, mismatch
fraction <= 1%), imported read-only from L1 (SHA-256 pinned).
Writes audit/{solve,solve_preflight}.json or audit/export_<arm>[_preflight].json.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402

PAPER_CF_CONTRACT = PKG / 'data/reference/paper_closed_form_contract_T4_chat.json'
CF_SAME_FIELDS = ('scope', 'fraction', 'segment', 'target_width', 'source_width', 'streams', 'weight', 'solver', 'rtol',
                  'tf32', 'code')


def l1_compare():
    C.verify_pins('export')
    path = C.ROOT / 'rebuttal/runs/l1_lora_sweep_20261107/export_index.py'
    spec = importlib.util.spec_from_file_location('l1_export_index_for_l6', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    while str(PKG) in sys.path:
        sys.path.remove(str(PKG))
    sys.path.insert(0, str(PKG))
    return mod.compare, mod.gamma


def fold_check(compare, gamma, fc_bf16, fusion, maps):
    import torch
    f = fusion.double(); pieces, bounds = [], []
    for fi, w in zip(f.chunk(5, 1), maps.double()):
        pieces.append(fi @ w); bounds.append(gamma(fi.shape[1]) * (fi.abs() @ w.abs()))
    return compare(fc_bf16, torch.cat(pieces, 1), torch.cat(bounds, 1))


def audit_solve(preflight, compare, gamma):
    import torch
    from safetensors.torch import load_file
    d = C.solve_dir(preflight)
    s, contract = C.read(d / 'summary.json'), C.read(d / 'contract.json')
    m = C.read(C.ROOT / (C.SOLVE_PF_MANIFEST if preflight else C.SOLVE_MANIFEST))
    paper = C.read(PAPER_CF_CONTRACT)
    checks = dict(complete=bool(s['complete']) and s['preflight'] == preflight,
                  contract_key=s['contract'] == C.digest(contract),
                  records=contract['records'] == s['records'] == len(m['items']),
                  manifest=contract['manifest_sha256'] == C.digest(m),
                  pair_domain=(contract['pair'], contract['domain']) == ('T1', C.SOLVE_DOMAIN),
                  paper_structure={k: contract[k] == paper[k] for k in CF_SAME_FIELDS},
                  code_is_paper=contract['code'] == {n: C.PINS[f'experiments/dflash_matched_domain_closed_form_20260924/{n}']
                                                     for n in ('regression.py', 'common.py', 'build_manifest.py')})
    iface = torch.load(d / 'interface.pt', weights_only=True, map_location='cpu')
    maps, fusion = iface['maps'], iface['fusion']
    base = load_file(str(C.ROOT / C.read(C.CONFIG)['source_draft'] / 'model.safetensors'))
    checks['maps_shape_finite'] = tuple(maps.shape) == (5, 2560, 4096) and bool(torch.isfinite(maps).all())
    checks['fusion_is_released_fc'] = bool(torch.equal(fusion, base['fc.weight'].double()))
    fc = load_file(str(d / 'export/overrides.safetensors'))
    checks['export_keys'] = set(fc) == {'fc.weight'}
    ok, fold = fold_check(compare, gamma, fc['fc.weight'], base['fc.weight'], maps)
    checks['fold'] = ok
    diag = s['diagnostics']
    checks['normal_equation_residual_lt_1e-6'] = all(x['normal_equation_relative_residual'] < 1e-6 for x in diag)
    binding = dict(path=str((d / 'interface.pt').relative_to(C.ROOT)), interface_sha256=C.sha(d / 'interface.pt'),
                   solve_contract=s['contract'], export_sha256=C.sha(d / 'export/overrides.safetensors'), preflight=preflight)
    C.write(d / 'l6_hashes.json', binding)
    passed = all(v if not isinstance(v, dict) else all(v.values()) for v in checks.values())
    return dict(passed=passed, target='solve', preflight=preflight, checks=checks, fold=fold, binding=binding,
                lsq_key=C.digest(binding), ranks=[x['rank'] for x in diag], mean_feature_loss=s['mean_feature_loss'],
                selected_positions=s['selected_positions'], timing=s['timing'])


def audit_fit(arm, preflight, compare, gamma):
    import torch
    from safetensors.torch import load_file
    a = C.ARMS[arm]; folder = C.run_dir(arm, preflight)
    s = C.read(folder / 'summary.json')
    cell = s['cell']
    want_updates = 3 if preflight else C.UPDATES
    checks = dict(complete=bool(s['complete']) and bool(s['preflight_only']) == preflight,
                  updates=s['updates'] == want_updates, examples=s['examples'] == (8 if preflight else C.N_TRAIN),
                  trainable=s['trainable_parameters'] == C.BODY_PARAMS, contract=s['contract_sha256'] == C.CONFIG_REVISION,
                  cell_id=cell['id'] == a['cell'], cell_kind=(cell['kind'], cell['loss']) == ('fivew', 'auf'),
                  recipe=(cell['recipe']['lr'], cell['recipe']['epochs'], cell['recipe']['examples'], cell['recipe']['anchors'])
                  == (a['lr'], C.EPOCHS, C.N_TRAIN, C.ANCHORS),
                  rebuttal=cell.get('rebuttal', {}).get('arm') == arm and cell['rebuttal']['interface'] == a['interface'],
                  finite_history=all(abs(h['loss']) < float('inf') for h in s['history']))
    params = torch.load(folder / 'parameters.pt', weights_only=True, map_location='cpu')
    checks['parameters_lora_only'] = all('.lora_' in k for k in params) and sum(v.numel() for v in params.values()) == C.BODY_PARAMS
    checks['parameters_fp32_finite'] = all(v.dtype == torch.float32 and bool(torch.isfinite(v).all()) for v in params.values())
    iface = torch.load(folder / 'interface.pt', weights_only=True, map_location='cpu')
    base_file = C.ROOT / C.read(C.CONFIG)['source_draft'] / 'model.safetensors'
    base = load_file(str(base_file))
    checks['fusion_is_released_fc'] = bool(torch.equal(iface['fusion'], base['fc.weight'].float()))
    if a['interface'] == 'xavier':
        checks['projection_frozen_at_paper_init'] = bool(torch.equal(iface['maps'], iface['initial']))
    else:
        lsq = cell['rebuttal']['lsq']
        assert C.sha(C.ROOT / lsq['path']) == lsq['interface_sha256']
        ref = torch.load(C.ROOT / lsq['path'], weights_only=True, map_location='cpu')['maps'].float()
        checks['projection_frozen_at_lsq'] = bool(torch.equal(iface['maps'], ref))
    export = load_file(str(folder / 'export/model.safetensors'))
    loop = load_file(str(folder / 'export/overrides.safetensors'))
    checks['keys'] = set(export) == set(base)
    checks['fc_equals_loop_export'] = set(loop) == {'fc.weight'} and bool(torch.equal(export['fc.weight'], loop['fc.weight']))
    ok, fold = fold_check(compare, gamma, export['fc.weight'], base['fc.weight'], iface['maps'])
    checks['fc_fold'] = ok
    merged, rows = set(), {}
    for key, A in params.items():
        if '.lora_A.default.weight' not in key:
            continue
        mod = key.split('.lora_A.default.weight')[0]; B = params[mod + '.lora_B.default.weight']
        target = mod.split('draft_model.', 1)[-1] + '.weight'
        assert target in base and A.shape[0] == B.shape[1] == C.LORA['r'], target
        good, info = compare(export[target], base[target].double() + 2.0 * (B.double() @ A.double()),
                             gamma(C.LORA['r'] + 2) * (base[target].double().abs() + 2.0 * (B.double().abs() @ A.double().abs())))
        rows[target] = info; merged.add(target); checks[f'merge:{target}'] = good
    checks['merged_count'] = len(merged) == 35
    frozen = [k for k in base if k not in merged and k != 'fc.weight']
    checks['frozen_bit_identical'] = all(torch.equal(base[k], export[k]) for k in frozen)
    passed = all(checks.values())
    return dict(passed=passed, target='fit', arm=arm, preflight=preflight, checks=checks, fold=fold,
                worst_merge=max((r['max_err_over_tol'] for r in rows.values()), default=0.0),
                export_sha256=C.sha(folder / 'export/model.safetensors'), training_seconds=s['training_seconds'],
                first_loss=s['history'][0]['loss'] if s['history'] else None,
                last_loss=s['history'][-1]['loss'] if s['history'] else None, frozen_tensors=len(frozen))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--target', choices=['solve', 'fit'], required=True)
    ap.add_argument('--arm', choices=sorted(C.ARMS)); ap.add_argument('--preflight', action='store_true')
    a = ap.parse_args()
    C.guard('solve_preflight_authorized' if (a.target == 'solve' and a.preflight) else 'solve_authorized' if a.target == 'solve'
            else 'fit_preflight_authorized' if a.preflight else 'fit_authorized')
    import torch
    torch.set_num_threads(2)
    compare, gamma = l1_compare()
    if a.target == 'solve':
        row = audit_solve(a.preflight, compare, gamma); name = 'solve_preflight' if a.preflight else 'solve'
    else:
        assert a.arm, '--arm required'
        row = audit_fit(a.arm, a.preflight, compare, gamma); name = f"export_{a.arm}{'_preflight' if a.preflight else ''}"
    C.write(PKG / 'audit' / f'{name}.json', row)
    print(name, 'PASS' if row['passed'] else 'FAIL', flush=True)
    if not row['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
